"""
Expression Wizard: turn a peptide into a ready-to-order synthetic gene construct.

A peptide that a user wants to PRODUCE, rather than just score, has to become DNA -- and a naive
reverse translation (pick any codon per residue) expresses badly. This module does the four things
that actually decide whether a small peptide expresses in a bacterial or yeast host:

1. **Codon optimization** toward the host's preferred codons, because a peptide gene built from
   rare codons stalls the ribosome and is the usual reason a construct gives no protein.
2. **A fusion scaffold** -- an N-terminal His-tag for purification, an optional SUMO tag or larger
   carrier protein (MBP/GST/Trx) -- because a bare peptide of 10-40 residues is degraded by host
   proteases and often insoluble; the carrier is what makes it survive and fold, and SUMO in
   particular is cleaved to leave the native N-terminus.
3. **A 5' check.** Translation initiation needs the ribosome-binding site and start codon to be
   single-stranded; a hairpin over the first codons is a classic silent expression killer. The
   minimum free energy of the 5' window is computed with ViennaRNA when it is installed, and a
   transparent GC/self-complementarity heuristic otherwise.
4. **A yield read** from the Codon Adaptation Index (Sharp & Li 1987), the single best-established
   sequence correlate of expression level, banded into a qualitative expectation per host.

It also removes requested restriction sites by silent codon swaps, so the ordered gene drops
cleanly into its cloning vector.

Codon usage tables are the relative synonymous codon frequencies of each host (Kazusa Codon Usage
Database / HIVE-CUTs), encoded as fraction-within-amino-acid so the same numbers drive both the
optimization (pick the argmax) and the CAI (relative adaptiveness w = f / f_max).

**A note on yield prediction.** The CAI band (``yield_estimate``) is a transparent,
dependency-free heuristic -- the best sequence-only correlate, but only a correlate. **MPEPE**
(:func:`mpepe_yield_estimate`) is now wired as a learned upgrade: a 10-model ensemble scoring the
construct's own coding sequence, verified (2026-08-14) to reproduce its published example exactly
and cleanly separate high- from low-expression examples. It is deliberately NOT part of
:func:`build_construct`'s fast path -- ~4 minutes per call on a Python 2.7/TensorFlow 1.15/Theano
stack that is end-of-life software this project does not control the security posture of (see
`environments/sample-mpepe.yml`) -- so it is an explicit, on-demand action, like
:func:`fold_construct`. RP3Net (deep model over large pharma + public expression outcomes) is real
and installable but needs its 2.4 GB checkpoint downloaded, a decision outside this module's
scope; TLCP-EPE (codon usage + a protein language model via transfer learning) has no public code
to vet at all. See `TODO.md`/`DECISIONS.md` for the full account of all three.
"""
import logging
import math
import os
import re
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("sample.expression")

#: Tool environment holding ViennaRNA's ``RNAfold``, when it is not on ``PATH`` directly. Probed
#: the same way the ColabFold adapter reaches ``colabfold_batch``: the binary must be shown to
#: exist, not merely be plausible from the environment's presence.
#: Conda environment holding ViennaRNA (``RNAfold``) for the 5' mRNA structure check.
#: ``SAMPLE_EXPRESSION_ENV`` is still honoured so an existing sAMPle install keeps working.
EXPRESSION_ENV: str = (os.environ.get("EXPRESSION_WIZARD_ENV")
                       or os.environ.get("SAMPLE_EXPRESSION_ENV")
                       or "sample-expression")

#: The standard genetic code, amino acid -> its synonymous codons. ``*`` is the stop codon set.
CODON_TABLE: Dict[str, List[str]] = {
    "A": ["GCT", "GCC", "GCA", "GCG"],
    "R": ["CGT", "CGC", "CGA", "CGG", "AGA", "AGG"],
    "N": ["AAT", "AAC"],
    "D": ["GAT", "GAC"],
    "C": ["TGT", "TGC"],
    "Q": ["CAA", "CAG"],
    "E": ["GAA", "GAG"],
    "G": ["GGT", "GGC", "GGA", "GGG"],
    "H": ["CAT", "CAC"],
    "I": ["ATT", "ATC", "ATA"],
    "L": ["TTA", "TTG", "CTT", "CTC", "CTA", "CTG"],
    "K": ["AAA", "AAG"],
    "M": ["ATG"],
    "F": ["TTT", "TTC"],
    "P": ["CCT", "CCC", "CCA", "CCG"],
    "S": ["TCT", "TCC", "TCA", "TCG", "AGT", "AGC"],
    "T": ["ACT", "ACC", "ACA", "ACG"],
    "W": ["TGG"],
    "Y": ["TAT", "TAC"],
    "V": ["GTT", "GTC", "GTA", "GTG"],
    "*": ["TAA", "TAG", "TGA"],
}

#: Relative synonymous codon usage, per host, as fraction within the amino acid (each amino acid's
#: codons sum to ~1.0). Values from the Kazusa Codon Usage Database for the standard expression
#: strains. Encoded to three decimals; the argmax per amino acid is what codon optimization picks,
#: and ``f / f_max`` within each amino acid is the CAI relative adaptiveness.
CODON_USAGE: Dict[str, Dict[str, float]] = {
    # Escherichia coli K-12.
    "ecoli": {
        "GCT": 0.16, "GCC": 0.27, "GCA": 0.21, "GCG": 0.36,
        "CGT": 0.38, "CGC": 0.40, "CGA": 0.06, "CGG": 0.10, "AGA": 0.04, "AGG": 0.02,
        "AAT": 0.45, "AAC": 0.55, "GAT": 0.63, "GAC": 0.37,
        "TGT": 0.45, "TGC": 0.55, "CAA": 0.34, "CAG": 0.66,
        "GAA": 0.69, "GAG": 0.31,
        "GGT": 0.34, "GGC": 0.40, "GGA": 0.11, "GGG": 0.15,
        "CAT": 0.57, "CAC": 0.43, "ATT": 0.51, "ATC": 0.42, "ATA": 0.07,
        "TTA": 0.13, "TTG": 0.13, "CTT": 0.10, "CTC": 0.10, "CTA": 0.04, "CTG": 0.50,
        "AAA": 0.77, "AAG": 0.23, "ATG": 1.00, "TTT": 0.57, "TTC": 0.43,
        "CCT": 0.16, "CCC": 0.12, "CCA": 0.19, "CCG": 0.53,
        "TCT": 0.15, "TCC": 0.15, "TCA": 0.12, "TCG": 0.15, "AGT": 0.15, "AGC": 0.28,
        "ACT": 0.17, "ACC": 0.44, "ACA": 0.13, "ACG": 0.27, "TGG": 1.00,
        "TAT": 0.57, "TAC": 0.43, "GTT": 0.26, "GTC": 0.22, "GTA": 0.15, "GTG": 0.37,
        "TAA": 0.64, "TAG": 0.07, "TGA": 0.29,
    },
    # Saccharomyces cerevisiae (baker's yeast).
    "yeast": {
        "GCT": 0.38, "GCC": 0.22, "GCA": 0.29, "GCG": 0.11,
        "CGT": 0.14, "CGC": 0.06, "CGA": 0.07, "CGG": 0.04, "AGA": 0.48, "AGG": 0.21,
        "AAT": 0.59, "AAC": 0.41, "GAT": 0.65, "GAC": 0.35,
        "TGT": 0.63, "TGC": 0.37, "CAA": 0.69, "CAG": 0.31,
        "GAA": 0.70, "GAG": 0.30,
        "GGT": 0.47, "GGC": 0.19, "GGA": 0.22, "GGG": 0.12,
        "CAT": 0.64, "CAC": 0.36, "ATT": 0.46, "ATC": 0.26, "ATA": 0.27,
        "TTA": 0.28, "TTG": 0.29, "CTT": 0.13, "CTC": 0.06, "CTA": 0.14, "CTG": 0.11,
        "AAA": 0.58, "AAG": 0.42, "ATG": 1.00, "TTT": 0.59, "TTC": 0.41,
        "CCT": 0.31, "CCC": 0.15, "CCA": 0.42, "CCG": 0.12,
        "TCT": 0.26, "TCC": 0.16, "TCA": 0.21, "TCG": 0.10, "AGT": 0.16, "AGC": 0.11,
        "ACT": 0.35, "ACC": 0.22, "ACA": 0.30, "ACG": 0.14, "TGG": 1.00,
        "TAT": 0.56, "TAC": 0.44, "GTT": 0.39, "GTC": 0.21, "GTA": 0.21, "GTG": 0.19,
        "TAA": 0.47, "TAG": 0.23, "TGA": 0.30,
    },
    # Homo sapiens (for HEK/CHO mammalian expression).
    "human": {
        "GCT": 0.26, "GCC": 0.40, "GCA": 0.23, "GCG": 0.11,
        "CGT": 0.08, "CGC": 0.19, "CGA": 0.11, "CGG": 0.21, "AGA": 0.20, "AGG": 0.20,
        "AAT": 0.46, "AAC": 0.54, "GAT": 0.46, "GAC": 0.54,
        "TGT": 0.45, "TGC": 0.55, "CAA": 0.25, "CAG": 0.75,
        "GAA": 0.42, "GAG": 0.58,
        "GGT": 0.16, "GGC": 0.34, "GGA": 0.25, "GGG": 0.25,
        "CAT": 0.41, "CAC": 0.59, "ATT": 0.36, "ATC": 0.48, "ATA": 0.16,
        "TTA": 0.07, "TTG": 0.13, "CTT": 0.13, "CTC": 0.20, "CTA": 0.07, "CTG": 0.40,
        "AAA": 0.42, "AAG": 0.58, "ATG": 1.00, "TTT": 0.45, "TTC": 0.55,
        "CCT": 0.28, "CCC": 0.33, "CCA": 0.27, "CCG": 0.11,
        "TCT": 0.18, "TCC": 0.22, "TCA": 0.15, "TCG": 0.06, "AGT": 0.15, "AGC": 0.24,
        "ACT": 0.24, "ACC": 0.36, "ACA": 0.28, "ACG": 0.12, "TGG": 1.00,
        "TAT": 0.43, "TAC": 0.57, "GTT": 0.18, "GTC": 0.24, "GTA": 0.11, "GTG": 0.47,
        "TAA": 0.28, "TAG": 0.20, "TGA": 0.52,
    },
    # Pichia pastoris (Komagataella phaffii) -- Kazusa Codon Usage Database, 137 CDS / 81,301
    # codons (kazusa.or.jp/codon, species=4922). The methylotrophic yeast host of the
    # pPICZ/pPICZalpha vector series; its codon bias differs from S. cerevisiae's, most notably at
    # glutamic acid (see Synonymous codon usage in Pichia pastoris, Sreekrishna lab).
    "pichia": {
        "GCT": 0.45, "GCC": 0.26, "GCA": 0.23, "GCG": 0.06,
        "CGT": 0.16, "CGC": 0.05, "CGA": 0.10, "CGG": 0.05, "AGA": 0.48, "AGG": 0.16,
        "AAT": 0.48, "AAC": 0.52, "GAT": 0.58, "GAC": 0.42,
        "TGT": 0.64, "TGC": 0.36, "CAA": 0.61, "CAG": 0.39,
        "GAA": 0.56, "GAG": 0.44,
        "GGT": 0.44, "GGC": 0.14, "GGA": 0.33, "GGG": 0.10,
        "CAT": 0.56, "CAC": 0.44, "ATT": 0.50, "ATC": 0.31, "ATA": 0.18,
        "TTA": 0.16, "TTG": 0.33, "CTT": 0.17, "CTC": 0.08, "CTA": 0.11, "CTG": 0.15,
        "AAA": 0.47, "AAG": 0.53, "ATG": 1.00, "TTT": 0.54, "TTC": 0.46,
        "CCT": 0.35, "CCC": 0.15, "CCA": 0.42, "CCG": 0.09,
        "TCT": 0.29, "TCC": 0.20, "TCA": 0.18, "TCG": 0.09, "AGT": 0.15, "AGC": 0.09,
        "ACT": 0.40, "ACC": 0.26, "ACA": 0.24, "ACG": 0.11, "TGG": 1.00,
        "TAT": 0.47, "TAC": 0.53, "GTT": 0.42, "GTC": 0.23, "GTA": 0.15, "GTG": 0.19,
        "TAA": 0.50, "TAG": 0.31, "TGA": 0.19,
    },
}

#: Human-readable host names for the report.
HOST_NAMES: Dict[str, str] = {
    "ecoli": "E. coli (BL21)", "yeast": "S. cerevisiae", "human": "H. sapiens (HEK/CHO)",
    "pichia": "P. pastoris (K. phaffii)",
}

#: Purification / solubility fusion tags, as PROTEIN sequences (translated and codon-optimized with
#: the peptide). A His-tag is a handle for immobilized-metal affinity; SUMO and the carrier proteins
#: are solubility/stability partners. SUMO's sequence is the S. cerevisiae Smt3; the carriers are
#: the mature domains used in the standard pET/pMAL/pGEX vectors.
HIS_TAG: str = "HHHHHH"

#: SUMO (yeast Smt3) is used as the CLEAVABLE LINKER immediately before the peptide, not as one
#: carrier option among others: SUMO protease (Ulp1/SENP) cuts right after SUMO's C-terminal
#: Gly-Gly, releasing the peptide with its exact native N-terminus and no scar. This is the
#: canonical His-SUMO-peptide design (the Champion pET-SUMO vector). It is defined below as
#: :data:`SUMO_TAG` and always inserted between any carrier and the peptide.

#: Stop codons -> ``(common name, note)``. The three are not interchangeable: termination
#: efficiency differs and a leaky stop lets the ribosome read through into whatever follows.
STOP_CODONS: Dict[str, Tuple[str, str]] = {
    "TAA": ("Ochre", "Highest termination efficiency in most organisms and least prone to "
                     "readthrough -- the safe default."),
    "TAG": ("Amber", "Intermediate efficiency; historically the first stop codon characterized. "
                     "Suppressed in amber-suppressor strains, which is occasionally exploited."),
    "TGA": ("Opal", "Often the lowest base efficiency and the most prone to readthrough or "
                    "recoding (e.g. to selenocysteine), so avoid it when a clean stop matters."),
}

#: Default stop codon: ochre, for its termination efficiency.
DEFAULT_STOP_CODON: str = "TAA"

#: SUMO (yeast Smt3) -- cleaved by SUMO protease (Ulp1) to leave the peptide's native N-terminus,
#: which is why it is preferred when the exact N-terminal residue matters.
SUMO_TAG: str = (
    "MSDSEVNQEAKPEVKPEVKPETHINLKVSDGSSEIFFKIKKTTPLRRLMEAFAKRQGKEMDSLRFLYDGIRIQADQTPEDLDMEDNDIIEAHREQIGG")

#: TEV protease's recognition site, the alternative cleavable linker to SUMO: ENLYFQ(G/S), cleaving
#: between Q and the residue that follows -- here, the peptide's own first residue (the P1'
#: position), the same "release the peptide's own N-terminus" design SUMO uses. Unlike SUMO, this
#: is a genuinely short LINEAR motif (7 residues incl. P1'), not a folded-domain recognition: TEV
#: protease binds the six residues E-N-L-Y-F-Q directly, contact-mapped by crystal structure (P4
#: Leu and P2 Phe/Tyr are the most substitution-sensitive; P1' itself is permissive -- "many
#: different amino acids can be accommodated... with relatively little impact on processing
#: efficiency" -- except proline, the one P1' residue TEV cannot process, same restriction SUMO
#: has). Because it needs no folded domain, TEV -- unlike SUMO -- has no inherent solubility
#: benefit of its own, so it is meaningfully combined with a carrier; SUMO already provides that
#: benefit itself, which is why an additional carrier is rejected when SUMO is the linker (see
#: :func:`build_construct`).
TEV_SITE: str = "ENLYFQ"

#: N-terminal SECRETION SIGNALS, by short name -> (protein sequence, host it belongs to, note).
#: A signal peptide must be the very first thing the ribosome makes -- it is recognized
#: co-translationally and cleaved by signal peptidase during translocation -- so it precedes even
#: the start Met's usual position (each sequence here starts with its own Met) and everything else
#: in the construct follows it. Each is the real, published leader for its expression system,
#: not a generic guess:
#:
#: * ``pelb`` -- pectate lyase B of *Erwinia carotovora*, the 22-residue leader the pET-22b(+)
#:   series uses to direct product to the *E. coli* PERIPLASM (not the medium); signal peptidase I
#:   cleaves after the AMA. The periplasm's oxidizing environment is what makes this worth using:
#:   it is where disulfide bonds actually form, which matters for most AMPs.
#: * ``alpha_mf`` -- the *S. cerevisiae* alpha-mating-factor PREPRO leader (UniProt P01149,
#:   residues 1-85: the 19-residue pre/signal + the 66-residue pro region ending at its Kex2
#:   dibasic KR site). The standard pPICZ-alpha / pPIC9 secretion leader for *P. pastoris* and
#:   *S. cerevisiae*, and the single most-used secretion signal in yeast expression. Kex2 cleaves
#:   after the KR in the Golgi, releasing the mature product.
#: * ``igk`` -- the mouse Ig kappa light-chain V-III leader, the standard secretion signal in
#:   mammalian expression vectors (pSecTag, pFUSE) for HEK/CHO.
#: * ``il2`` -- human interleukin-2's own signal peptide (UniProt P60568, residues 1-20, the
#:   EXACT annotated Signal feature), an alternative mammalian leader.
#:
#: Each entry: ``id -> (sequence, host, note, reference_label, reference_url)``. Every sequence is
#: taken from its primary source (a paper or a UniProt record), never transcribed from a vendor
#: blurb, and the reference travels with it into the UI so a user can check the claim rather than
#: trust this table.
SECRETION_SIGNALS: Dict[str, Tuple[str, str, str, str, str]] = {
    "none": ("", "", "No secretion signal -- the product stays in the cytoplasm.", "", ""),
    "pelb": ("MKYLLPTAAAGLLLLAAQPAMA", "ecoli",
             "pelB (pET-22b): the default choice for E. coli. Directs to the PERIPLASM, whose "
             "oxidizing environment is where disulfide bonds actually form -- which matters for "
             "most AMPs -- and where far fewer host proteases act than in the cytoplasm. The "
             "22-residue leader is removed by signal peptidase I (the mature protein was found to "
             "start at residue 23).",
             "Lei et al. 1987, J Bacteriol 169:4379-4383",
             "https://doi.org/10.1128/jb.169.9.4379-4383.1987"),
    "alpha_mf": ("MRFPSIFTAVLFAASSALAAPVNTTTEDETAQIPAEAVIGYLDLEGDFDVAVLPFSNSTNNGLLFINTTIASIAAKEEGVSLDKR",
                 "pichia",
                 "alpha-factor prepro leader (pPICZ-alpha / pPIC9): the standard and by far the "
                 "most-used secretion signal for P. pastoris, and the reason the host is chosen "
                 "for secreted product -- it secretes into the medium, which P. pastoris keeps "
                 "nearly free of its own proteins, so the product is already largely purified. "
                 "The 19-residue pre plus 66-residue pro region; Kex2 cleaves after the "
                 "C-terminal KR in the Golgi, releasing the mature product. Sequence: UniProt "
                 "P01149 residues 1-85.",
                 "Brake et al. 1984, PNAS 81:4642-4646",
                 "https://doi.org/10.1073/pnas.81.15.4642"),
    "igk": ("METDTLLLWVLLLWVPGSTGD", "human",
            "Ig kappa light-chain leader (pSecTag, pFUSE): the standard secretion signal in "
            "mammalian expression vectors, and the usual default for HEK/CHO. Widely used "
            "precisely because it secretes efficiently without contributing residues to the "
            "mature product.",
            "Coloma et al. 1992, J Immunol Methods 152:89-104",
            "https://doi.org/10.1016/0022-1759(92)90092-8"),
    "il2": ("MYRMQLLSCIALSLALVTNS", "human",
            "Human IL-2 signal peptide: an alternative mammalian leader, useful when a fully "
            "human-derived sequence is preferred over the murine Ig kappa leader. Sequence: "
            "UniProt P60568, the exact annotated Signal feature (residues 1-20).",
            "UniProt P60568 (IL2_HUMAN)",
            "https://www.uniprot.org/uniprotkb/P60568/entry"),
}

#: Optional EXTRA solubility/affinity carrier proteins placed between the His-tag and SUMO, by
#: short name -> mature protein sequence. SUMO is deliberately NOT here -- it is the mandatory
#: cleavable linker before the peptide, not an interchangeable carrier (see :data:`SUMO_TAG`).
CARRIER_PROTEINS: Dict[str, str] = {
    "none": "",
    "trx": (  # Thioredoxin A (E. coli), the pET-32 TrxA fusion.
        "MSDKIIHLTDDSFDTDVLKADGAILVDFWAEWCGPCKMIAPILDEIADEYQGKLTVAKLNIDQNPGTAPKYGIRGIPTLLLFKNGEVAATKVGALSKGQLKEFLDANLA"),
    "mbp": (  # Maltose-binding protein (malE mature domain), the pMAL fusion (truncated marker).
        "KIEEGKLVIWINGDKGYNGLAEVGKKFEKDTGIKVTVEHPDKLEEKFPQVAATGDGPDIIFWAHDRFGGYAQSGLLAEITPDKAFQDKLYPFTWDAVRYNGKLIAYPIAVEALSLIYNKDLLPNPPKTWEEIPALDKELKAKGKSALMFNLQEPYFTWPLIAADGGYAFKYENGKYDIKDVGVDNAGAKAGLTFLVDLIKNKHMNADTDYSIAEAAFNKGETAMTINGPWAWSNIDTSKVNYGVTVLPTFKGQPSKPFVGVLSAGINAASPNKELAKEFLENYLLTDEGLEAVNKDKPLGAVALKSYEEELAKDPRIAATMENAQKGEIMPNIPQMSAFWYAVRTAVINAASGRQTVDEALKDAQTNSSSNNNNNNNNNNLGIEGR"),
    "gst": (  # Glutathione S-transferase (Sj26), the pGEX fusion.
        "MSPILGYWKIKGLVQPTRLLLEYLEEKYEEHLYERDEGDKWRNKKFELGLEFPNLPYYIDGDVKLTQSMAIIRYIADKHNMLGGCPKERAEISMLEGAVLDIRYGVSRIAYSKDFETLKVDFLSKLPEMLKMFEDRLCHKTYLNGDHVTHPDFMLYDALDVVLYMDPMCLDAFPKLVCFKKRIEAIPQIDKYLKSSKYIAWPLQGWQATFGGGDHPPK"),
}

#: What each carrier is/does, for the report.
CARRIER_NOTES: Dict[str, str] = {
    "none": "His-SUMO-peptide only -- SUMO alone is a strong solubility partner",
    "trx": "thioredoxin (TrxA): small, promotes disulfide folding in the cytoplasm",
    "mbp": "maltose-binding protein: large, strong solubility enhancer, amylose-affinity handle",
    "gst": "glutathione S-transferase: solubility partner and glutathione-affinity handle",
}

_AA = set(CODON_TABLE) - {"*"}

#: Common restriction-enzyme recognition sites, by enzyme name -> DNA sequence. These are the
#: enzymes whose sites a cloning gene most often has to AVOID: if the recognition site the vector's
#: multiple cloning site uses also appears inside the insert, the enzyme cuts the insert in two.
#: Non-palindromic sites are handled on both strands by :func:`_reverse_complement`.
RESTRICTION_SITES: Dict[str, str] = {
    "EcoRI": "GAATTC", "BamHI": "GGATCC", "HindIII": "AAGCTT", "NdeI": "CATATG",
    "XhoI": "CTCGAG", "NcoI": "CCATGG", "NotI": "GCGGCCGC", "SalI": "GTCGAC",
    "XbaI": "TCTAGA", "SpeI": "ACTAGT", "KpnI": "GGTACC", "SacI": "GAGCTC",
    "PstI": "CTGCAG", "BglII": "AGATCT", "NheI": "GCTAGC", "EcoRV": "GATATC",
    "SmaI": "CCCGGG", "ApaI": "GGGCCC", "BsaI": "GGTCTC", "BbsI": "GAAGAC",
}

_COMPLEMENT = {"A": "T", "T": "A", "G": "C", "C": "G"}


def _reverse_complement(dna: str) -> str:
    """:param dna: A DNA sequence. :returns: Its reverse complement."""
    return "".join(_COMPLEMENT.get(b, "N") for b in reversed(dna.upper()))


def _codons_by_usage(amino_acid: str, host: str) -> List[str]:
    """:returns: `amino_acid`'s codons for `host`, most-frequent first."""
    usage = CODON_USAGE[host]
    return sorted(CODON_TABLE[amino_acid], key=lambda c: usage.get(c, 0.0), reverse=True)


def remove_restriction_sites(dna: str, protein: str, host: str,
                             avoid: List[str]) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Edits a coding sequence to remove restriction sites without changing the protein.

    Each forbidden site (and its reverse complement, for a non-palindromic enzyme) is found and
    one of the codons it overlaps is swapped for the next-best synonymous codon that breaks the
    site -- the protein is unchanged, only the silent third-position (usually) choice moves. A site
    that cannot be removed at all (it falls entirely on single-codon residues like Met/Trp) is
    reported rather than left to silently cut the gene.

    :param dna: The coding DNA (length a multiple of 3, in frame with `protein`).
    :param protein: The protein `dna` encodes, one residue per codon.
    :param host: Expression host, for choosing the replacement codon by usage.
    :param avoid: Recognition sequences to remove (DNA, uppercase).
    :returns: ``(edited_dna, changes)`` where `changes` records each removal or, with
        ``"removed": False``, each site that could not be removed.
    """
    patterns = set()
    for site in avoid:
        site = site.upper()
        patterns.add(site)
        patterns.add(_reverse_complement(site))
    patterns = {p for p in patterns if p and set(p) <= set("ACGT")}

    changes: List[Dict[str, Any]] = []
    unremovable: set = set()  # (position, pattern) pairs already known to be stuck
    # Bounded: each successful edit removes one occurrence; the loop cannot exceed the number of
    # codons times the number of patterns before it either clears everything or gets stuck.
    for _ in range(len(protein) * max(1, len(patterns)) + 10):
        occurrence = None
        for pattern in patterns:
            index = dna.find(pattern)
            while index != -1:
                if (index, pattern) not in unremovable:
                    occurrence = (index, pattern)
                    break
                index = dna.find(pattern, index + 1)
            if occurrence:
                break
        if occurrence is None:
            break

        start, pattern = occurrence
        first_codon, last_codon = start // 3, (start + len(pattern) - 1) // 3
        fixed = False
        for ci in range(first_codon, last_codon + 1):
            if ci >= len(protein):
                break
            current = dna[ci * 3:ci * 3 + 3]
            for alt in _codons_by_usage(protein[ci], host):
                if alt == current:
                    continue
                candidate = dna[:ci * 3] + alt + dna[ci * 3 + 3:]
                # The edit must remove THIS occurrence at `start` (a different codon choice could
                # re-introduce it or leave it); re-checking the whole string next iteration catches
                # anything created elsewhere.
                if pattern not in candidate[start:start + len(pattern)]:
                    dna = candidate
                    changes.append({"site": pattern, "codon_index": ci, "from": current,
                                   "to": alt, "removed": True})
                    fixed = True
                    break
            if fixed:
                break
        if not fixed:
            unremovable.add((start, pattern))
            changes.append({"site": pattern, "position": start, "removed": False})

    return dna, changes


def _relative_adaptiveness(host: str) -> Dict[str, float]:
    """
    :param host: A key of :data:`CODON_USAGE`.
    :returns: ``codon -> w`` where ``w = f / f_max`` within the codon's amino acid -- the CAI
        weight (Sharp & Li 1987). The optimal codon of each amino acid has ``w = 1``.
    """
    usage = CODON_USAGE[host]
    weights: Dict[str, float] = {}
    for codons in CODON_TABLE.values():
        fmax = max(usage.get(c, 0.0) for c in codons) or 1.0
        for c in codons:
            weights[c] = (usage.get(c, 0.0) / fmax) if fmax else 0.0
    return weights


def optimal_codon(amino_acid: str, host: str) -> str:
    """
    :param amino_acid: One-letter residue (or ``*`` for stop).
    :param host: A key of :data:`CODON_USAGE`.
    :returns: The host's most-frequent codon for that amino acid.
    :raises KeyError: For an unknown residue or host.
    """
    usage = CODON_USAGE[host]
    return max(CODON_TABLE[amino_acid], key=lambda c: usage.get(c, 0.0))


def optimize_codons(protein: str, host: str = "ecoli") -> str:
    """
    Reverse-translates a protein into a codon-optimized DNA sequence for `host`.

    Each residue is assigned the host's single most-used codon (the "one amino acid, one codon"
    scheme that maximizes CAI). Codon-context and GC-window smoothing that a commercial optimizer
    layers on top are deliberately not attempted here -- they trade a small, contested expression
    gain for a much larger implementation, and the CAI/5' checks below already surface the failure
    modes that matter most for a short peptide.

    :param protein: One-letter protein sequence (no stop; add one via :func:`build_construct`).
    :param host: Expression host; a key of :data:`CODON_USAGE`.
    :returns: The DNA sequence (uppercase, A/C/G/T), three nucleotides per residue.
    :raises ValueError: For a residue outside the standard 20, or an unknown host.
    """
    if host not in CODON_USAGE:
        raise ValueError(f"Unknown host {host!r}; choose one of {sorted(CODON_USAGE)}.")
    seq = str(protein or "").strip().upper()
    bad = sorted(set(seq) - _AA)
    if bad:
        raise ValueError(f"Non-standard residue(s) cannot be reverse-translated: {', '.join(bad)}")
    return "".join(optimal_codon(aa, host) for aa in seq)


def codon_adaptation_index(dna: str, host: str = "ecoli") -> float:
    """
    The Codon Adaptation Index of a coding sequence for `host` (Sharp & Li 1987).

    CAI is the geometric mean of the relative adaptiveness of each codon; 1.0 is a gene built
    entirely from the host's optimal codons, and low values (< ~0.3 in E. coli) predict poor
    expression. Single-codon amino acids (Met, Trp) and stop codons are excluded, as they carry no
    codon-choice information.

    :param dna: A coding DNA sequence, length a multiple of 3.
    :param host: A key of :data:`CODON_USAGE`.
    :returns: CAI in ``(0, 1]``; ``0.0`` for a sequence with no scorable codons.
    """
    weights = _relative_adaptiveness(host)
    single = {codons[0] for codons in CODON_TABLE.values() if len(codons) == 1}
    stops = set(CODON_TABLE["*"])
    logs: List[float] = []
    for i in range(0, len(dna) - len(dna) % 3, 3):
        codon = dna[i:i + 3].upper()
        if codon in single or codon in stops:
            continue
        w = weights.get(codon, 0.0)
        if w > 0:
            logs.append(math.log(w))
    return float(math.exp(sum(logs) / len(logs))) if logs else 0.0


def _rnafold_command() -> Optional[List[str]]:
    """
    :returns: How to invoke ViennaRNA's ``RNAfold`` -- ``["RNAfold"]`` when on ``PATH``, a
        ``conda run`` into :data:`EXPRESSION_ENV` when that environment has it, or ``None``.
    """
    if shutil.which("RNAfold"):
        return ["RNAfold"]
    if shutil.which("conda") and EXPRESSION_ENV:
        probe = subprocess.run(["conda", "run", "-n", EXPRESSION_ENV, "which", "RNAfold"],
                              capture_output=True, text=True)
        if probe.returncode == 0 and probe.stdout.strip():
            return ["conda", "run", "--no-capture-output", "-n", EXPRESSION_ENV, "RNAfold"]
    return None


def _rnafold(rna: str) -> Optional[Tuple[str, float]]:
    """
    Runs ``RNAfold`` on one sequence and parses its structure and minimum free energy.

    :param rna: An RNA sequence (A/C/G/U).
    :returns: ``(dot_bracket_structure, mfe_kcal_mol)``, or ``None`` when RNAfold is unavailable or
        its output cannot be parsed -- the caller falls back to the heuristic rather than failing.
        The dot-bracket string drives the arc-diagram on the results page.
    """
    command = _rnafold_command()
    if command is None:
        return None
    try:
        result = subprocess.run(command + ["--noPS"], input=rna + "\n",
                               capture_output=True, text=True, timeout=30)
    except Exception as e:
        logger.warning(f"RNAfold call failed, using the heuristic instead: {e}")
        return None
    # Second line looks like "(((...))) ( -3.20)": dot-bracket then the trailing MFE.
    for line in result.stdout.splitlines():
        match = re.match(r"^([.()]+)\s+\(\s*(-?\d+\.\d+)\s*\)\s*$", line.strip())
        if match:
            return match.group(1), float(match.group(2))
    return None


#: Vector-context nucleotides folded ahead of the start codon when `upstream_utr` is supplied --
#: enough to cover a real Shine-Dalgarno/Kozak element and its immediate flank without folding an
#: entire plasmid backbone unnecessarily.
_UPSTREAM_CONTEXT_LEN: int = 30


def _five_prime_structure(dna: str, window: int = 45,
                          upstream_utr: Optional[str] = None) -> Dict[str, Any]:
    """
    Assesses whether the 5' end of the mRNA is likely single-stranded enough to initiate.

    Folds the WHOLE construct with ViennaRNA's ``RNAfold`` when it is reachable (directly or
    through the ``sample-expression`` environment), then reads the 5' window's own slice of the
    resulting structure -- folding only the first ~45 nt in isolation, as an earlier version of
    this function did, cannot see a hairpin the start codon forms with a complementary stretch
    further downstream in the SAME transcript (inside SUMO or a large carrier like MBP is exactly
    where this happens); a whole-molecule fold finds that pairing as part of its one global
    optimum, a windowed fold structurally cannot. The global MFE scales with construct length and
    is not a comparable "blocking" threshold across different carriers, so the warning is read
    from the window's own base-pairing in that global structure, not from the whole-molecule MFE
    number. Without RNAfold, a transparent windowed proxy is reported instead: GC fraction and the
    longest self-complementary stem the window can form; the report says which was used so a
    heuristic number is never mistaken for a folded one.

    :param dna: The construct's coding DNA (the whole ORF, folded in full).
    :param window: 5' nucleotides examined for base-pairing once the whole molecule is folded.
    :param upstream_utr: The vector's real 5' UTR (up to and including the ribosome-binding site),
        when known. Without it, this folds only the ORF's own sequence -- real, but blind to a
        hairpin the RBS/UTR itself forms with the start codon. When given, the last
        :data:`_UPSTREAM_CONTEXT_LEN` nucleotides of it are folded together with the ORF, so the
        same interaction the ribosome actually encounters is part of the same global fold.
        Optional, not required -- most users designing a quick construct will not have their
        vector's exact sequence on hand, and a heuristic-quality answer from the ORF alone is
        still more useful than refusing one.
    :returns: ``{"method", "mfe" or "gc_fraction"/"max_stem", "warning", "long_range_pairing",
        "note", "upstream_context_used"}``.
    """
    rna = re.sub(r"[^ACGTUacgtu]", "", str(dna or "")).upper().replace("T", "U")
    upstream = ""
    if upstream_utr:
        cleaned = re.sub(r"[^ACGTUacgtu]", "", str(upstream_utr)).upper().replace("T", "U")
        upstream = cleaned[-_UPSTREAM_CONTEXT_LEN:]
    fold_target = upstream + rna
    window_end = min(len(upstream) + window, len(fold_target))
    context_note = (f" Folded with {len(upstream)} nt of the supplied vector context upstream of "
                    f"the start codon." if upstream else
                    " No vector 5' UTR supplied -- blind to any hairpin the RBS/UTR forms with the "
                    "start codon.")

    folded = _rnafold(fold_target)
    if folded is not None:
        structure, mfe = folded
        window_structure = structure[:window_end]
        paired = any(c in "()" for c in window_structure)
        # An unmatched bracket inside the window's own slice means its partner base lies OUTSIDE
        # the window -- i.e. downstream in the construct -- exactly the long-range interaction a
        # windowed-only fold structurally could not represent.
        long_range = window_structure.count("(") != window_structure.count(")")
        return {"method": "ViennaRNA (RNAfold, whole construct)", "mfe_kcal_mol": round(mfe, 2),
               "structure": structure, "sequence": fold_target,
               "window_structure": window_structure, "window_sequence": fold_target[:window_end],
               "warning": paired, "long_range_pairing": long_range,
               "upstream_context_used": len(upstream),
               "note": ("The 5' region is " + ("base-paired" if paired else "unpaired") +
                        " in the whole-construct fold" +
                        (", including pairing with a region downstream of the window itself."
                         if long_range else ".") + context_note)}

    head = fold_target[:window_end]
    gc = (head.count("G") + head.count("C")) / len(head) if head else 0.0
    # Longest reverse-complement stem the window can pair with itself (crude hairpin proxy) --
    # this fallback has no whole-molecule fold to draw on, so it stays windowed and self-only.
    comp = {"A": "U", "U": "A", "G": "C", "C": "G"}
    rc = "".join(comp.get(b, "N") for b in reversed(head))
    max_stem = 0
    for i in range(len(head)):
        for j in range(len(rc)):
            k = 0
            while i + k < len(head) and j + k < len(rc) and head[i + k] == rc[j + k]:
                k += 1
            max_stem = max(max_stem, k)
    return {"method": "heuristic (install the sample-expression environment for RNAfold MFE)",
           "gc_fraction": round(gc, 3), "max_self_complementary_stem": max_stem,
           "warning": gc > 0.65 or max_stem >= 8, "long_range_pairing": None,
           "upstream_context_used": len(upstream),
           "note": "high 5' GC or a long self-complementary stem suggests a blocking hairpin "
                   "(windowed proxy only -- cannot detect long-range pairing; install RNAfold for "
                   "a whole-construct fold)." + context_note}


#: CAI bands -> qualitative yield expectation, per the widely-used reading of CAI as an expression
#: correlate. Not a promise -- expression depends on solubility, toxicity and the vector too -- but
#: the single most predictive sequence feature.
_YIELD_BANDS: Tuple[Tuple[float, str], ...] = (
    (0.8, "high"), (0.6, "moderate"), (0.4, "low"), (0.0, "poor"),
)


def _yield_estimate(cai: float) -> str:
    """:param cai: A CAI value. :returns: A qualitative yield band."""
    for threshold, label in _YIELD_BANDS:
        if cai >= threshold:
            return label
    return "poor"


#: Expression host -> the N-end-rule system it corresponds to in
#: :data:`sample.expression_halflife.N_END_RULE_HALF_LIFE` (Bachmair, Finley & Varshavsky 1986,
#: as tabulated by ExPASy ProtParam). NOTE: that table was shared with sAMPle's
#: `peptide_predictors` module before this tool was split out, and is now a vendored copy. The
#: two can therefore drift -- they are the same published table, so any divergence is a bug in
#: one of them, not a disagreement to reconcile.
_HOST_TO_HALF_LIFE_SYSTEM: Dict[str, str] = {"ecoli": "e_coli", "yeast": "yeast", "human": "mammalian"}


def _released_peptide_half_life(peptide: str, host: str) -> Dict[str, Any]:
    """
    N-end-rule half-life of the FREED peptide after linker cleavage, not the fusion.

    Every construct's own N-terminus is Met (the fixed start of His-[carrier]-linker-...), so an
    N-end-rule read on the fusion itself is constant and uninformative. What matters for the
    peptide the user actually wants is its stability once the protease (SUMO or TEV) releases it
    with its own native N-terminus (see :func:`_cleavage_report`) -- that residue is what the
    N-end rule acts on in vivo.

    :param peptide: The peptide as released, one-letter code (its own first residue is read).
    :param host: Expression host; a key of :data:`_HOST_TO_HALF_LIFE_SYSTEM`.
    :returns: ``{"n_terminal", "hours", "system"}``, or ``{}`` when the host or residue has no
        entry in the table (never a fabricated number).
    """
    from sample.expression_halflife import N_END_RULE_HALF_LIFE

    system = _HOST_TO_HALF_LIFE_SYSTEM.get(host)
    first = peptide[:1].upper()
    hours = N_END_RULE_HALF_LIFE.get(first, {}).get(system) if system else None
    if hours is None:
        return {}
    return {"n_terminal": first, "hours": hours, "system": system}


#: SUMOylation consensus motifs, as regexes over the one-letter sequence. These are the published,
#: citable motifs -- NOT a re-implementation of GPS-SUMO or JASSA, whose trained models are behind
#: web forms this project deliberately does not scrape per request (it would make the wizard depend
#: on a third-party site being up, and hammer an academic server at volume). A motif scan is a
#: weaker, more permissive signal than those tools' scoring, and the report says so rather than
#: implying equivalence.
#:
#: Each entry: name -> (pattern, offset of the modified lysine within the match, description).
#:
#: * **consensus** psi-K-x-[DE]: the core motif. psi is a large hydrophobic residue; the
#:   modified lysine is the second position. (Rodriguez et al. 2001; Sampson et al. 2001.)
#: * **inverted** [DE]-x-K-psi: the inverted configuration found by site-specific SUMO-2
#:   proteomics (Matic et al., Mol Cell 2010).
#: * **ndsm** psi-K-x-[DE] followed by an acidic residue within the next few positions: the
#:   negatively-charged-amino-acid-dependent motif, a stronger substrate than the bare consensus
#:   (Yang et al. 2006).
#: * **pdsm** psi-K-x-[DE]-x-x-[ST]-P: phosphorylation-dependent, where a phosphorylated serine
#:   downstream enhances conjugation (Hietakangas et al., PNAS 2006).
SUMOYLATION_MOTIFS: Dict[str, Tuple[str, int, str]] = {
    "consensus": (r"[IVLFMAP]K.[DE]", 1, "psi-K-x-D/E, the core SUMOylation consensus"),
    "inverted": (r"[DE].K[IVLFMAP]", 2, "E/D-x-K-psi, the inverted consensus (Matic et al. 2010)"),
    "ndsm": (r"[IVLFMAP]K.[DE].{0,3}[DE]", 1,
             "psi-K-x-D/E with a downstream acidic cluster (NDSM; a stronger substrate)"),
    "pdsm": (r"[IVLFMAP]K.[DE]..[ST]P", 1,
             "psi-K-x-D/E-x-x-S/T-P (PDSM; phosphorylation-dependent)"),
}

#: Hosts whose SUMOylation machinery actually exists. *E. coli* has none -- no SUMO, no Ubc9 -- so
#: a predicted site there is not a risk at all, and reporting one as if it were would be a false
#: warning. This is the same host-awareness the secretion signals already apply.
SUMOYLATION_HOSTS: frozenset = frozenset({"yeast", "pichia", "human"})


def sumoylation_sites(peptide: str, host: str = "ecoli") -> Dict[str, Any]:
    """
    Scans a peptide for SUMOylation consensus motifs.

    **Why this is in an expression tool.** In a eukaryotic host the endogenous SUMOylation
    machinery can conjugate SUMO to a lysine in the expressed product, giving a heterogeneous
    preparation (a fraction of the product carrying an extra ~11 kDa) that is easy to misread as
    degradation or aggregation on a gel. It is a different process from the His-SUMO-peptide
    fusion this wizard builds -- there SUMO is a *cleavable tag*, here it would be an *unwanted
    modification* -- and confusing the two is exactly the trap this function's report is worded to
    avoid.

    **This is a motif scan, not GPS-SUMO or JASSA.** Those tools score sites with trained models
    behind web forms; querying them per request would make this page depend on a third-party
    server and would not be a polite thing to do at volume. A consensus-motif hit is a weaker,
    more permissive signal -- most motif matches are not modified in vivo, since accessibility and
    context decide -- so the result is framed as "worth checking", and the report links the two
    tools for a real prediction rather than pretending to be one.

    :param peptide: The peptide to scan, one-letter code (its own sequence, not the fusion).
    :param host: The expression host; a key of :data:`CODON_USAGE`.
    :returns: ``{"applicable", "host", "sites", "note", "tools"}``. ``applicable`` is ``False`` for
        a host with no SUMOylation machinery, in which case ``sites`` is empty by construction
        rather than by absence of hits.
    """
    sequence = str(peptide or "").strip().upper()
    applicable = host in SUMOYLATION_HOSTS
    tools = [
        {"name": "GPS-SUMO", "url": "http://sumosp.biocuckoo.org/"},
        {"name": "JASSA", "url": "http://www.jassa.fr/?m=jassa"},
    ]
    if not sequence or not applicable:
        return {
            "applicable": False, "host": host, "sites": [], "tools": tools,
            "note": (f"{HOST_NAMES.get(host, host)} has no SUMOylation machinery (no SUMO, no "
                     f"Ubc9), so an endogenous SUMOylation site is not a risk in this host."
                     if sequence else "No sequence to scan."),
        }

    sites: List[Dict[str, Any]] = []
    seen_positions: Dict[int, Dict[str, Any]] = {}
    for name, (pattern, lysine_offset, description) in SUMOYLATION_MOTIFS.items():
        for match in re.finditer(pattern, sequence):
            position = match.start() + lysine_offset
            if position >= len(sequence) or sequence[position] != "K":
                continue  # the motif matched but its lysine slot is not a K -- not a site
            existing = seen_positions.get(position)
            if existing is not None:
                # The same lysine can satisfy several motifs (an NDSM is also a consensus); record
                # every motif it matches rather than reporting the residue more than once.
                if name not in existing["motifs"]:
                    existing["motifs"].append(name)
                continue
            site = {
                "position": position + 1,  # 1-indexed, as a biologist reads a sequence
                "residue": "K",
                "context": sequence[max(0, position - 4):position + 5],
                "motifs": [name],
                "description": description,
            }
            seen_positions[position] = site
            sites.append(site)

    sites.sort(key=lambda s: s["position"])
    if sites:
        note = (f"{len(sites)} lysine(s) match a SUMOylation consensus motif. In "
                f"{HOST_NAMES.get(host, host)} the endogenous machinery may conjugate SUMO there, "
                f"giving a heterogeneous product (~11 kDa heavier for the modified fraction). A "
                f"motif match is permissive -- most are not modified in vivo -- so confirm with "
                f"GPS-SUMO or JASSA before acting, and note this is unrelated to the SUMO fusion "
                f"tag this wizard builds, which is cleaved off deliberately.")
    else:
        note = (f"No SUMOylation consensus motif found. {HOST_NAMES.get(host, host)} does have the "
                f"machinery, so this is a real (if permissive) negative rather than a "
                f"not-applicable one.")
    return {"applicable": True, "host": host, "sites": sites, "note": note, "tools": tools}


#: Per-linker cleavage-protease report shape. Both SUMO and TEV release the peptide's own residue
#: as P1' and both share the identical proline restriction (SUMO structurally, TEV per the
#: contact-map/mutagenesis data cited at :data:`TEV_SITE`) -- the difference between them is only
#: the protease name and where the scissile bond sits, not the underlying rule being checked.
_LINKER_PROTEASE: Dict[str, Tuple[str, str]] = {
    "sumo": ("SUMO protease (Ulp1 / SENP)", "immediately after SUMO's C-terminal Gly-Gly"),
    "tev": ("TEV protease (NIa)", "between ENLYFQ's Gln and the peptide's first residue (P1')"),
}


def _cleavage_report(peptide: str, linker: str) -> Dict[str, Any]:
    """
    Reports the chosen protease's cleavage of a His-[carrier]-linker-peptide fusion.

    Both SUMO and TEV release the downstream peptide with its own first residue as the new
    N-terminus (no protease-derived scar), and both fail to cleave efficiently when that residue
    is proline -- see :data:`SUMO_TAG`/:data:`TEV_SITE` for why each has that restriction.

    :param peptide: The peptide immediately downstream of the linker.
    :param linker: ``"sumo"`` or ``"tev"``; a key of :data:`_LINKER_PROTEASE`.
    :returns: ``{"protease", "site", "released_peptide", "efficient", "note"}``.
    """
    protease, site = _LINKER_PROTEASE[linker]
    first = peptide[:1]
    efficient = first != "P"
    note = ("Leaves the peptide's native N-terminus with no scar."
            if efficient else
            f"The peptide starts with proline; {protease} does NOT cleave efficiently before a "
            f"proline, so the native N-terminus will not be released cleanly.")
    return {"protease": protease, "site": site,
            "released_peptide": peptide, "efficient": efficient, "note": note}


def build_construct(peptide: str, host: str = "ecoli", his_tag: bool = True,
                    his_position: str = "N", carrier: str = "none", add_stop: bool = True,
                    custom_carrier: Optional[str] = None,
                    avoid_sites: Optional[List[str]] = None,
                    stop_codon: str = DEFAULT_STOP_CODON,
                    upstream_utr: Optional[str] = None,
                    linker: str = "sumo",
                    secretion: str = "none") -> Dict[str, Any]:
    """
    Assembles a full expression construct for a peptide and reports its expression outlook.

    Order, N to C, and it is fixed by biology rather than by preference: start Met, His6 (always
    first, so the affinity handle is at the very N-terminus), an optional extra carrier for
    solubility, then the **cleavable linker** (SUMO or TEV), then the peptide, then the stop. The
    linker sits immediately before the peptide because both proteases release it with its native
    N-terminus -- see :func:`_cleavage_report`. The whole protein is codon-optimized for `host` as
    one piece so the CAI reflects the sequence actually ordered; requested restriction sites are
    then removed by silent codon swaps so the gene drops cleanly into its vector.

    **SUMO and a carrier are mutually exclusive.** SUMO (:data:`SUMO_TAG`) is already a strong
    solubility partner on its own -- that is *why* it is the default linker, not merely how it is
    cleaved -- so stacking Trx/MBP/GST in front of it adds bulk without a real benefit and is
    rejected outright rather than silently allowed. TEV (:data:`TEV_SITE`) is a 6-residue linear
    motif with no folded-domain solubility benefit of its own, so it is the linker to reach for
    when a carrier's solubility help is actually wanted.

    :param peptide: The peptide to express, one-letter code.
    :param host: Expression host; a key of :data:`CODON_USAGE`.
    :param his_tag: Add the N-terminal hexahistidine purification tag.
    :param his_position: Accepted for backward compatibility; the His-tag is always N-terminal
        (before the carrier), so anything other than ``"N"`` is rejected.
    :param carrier: An optional extra carrier before the linker; a key of :data:`CARRIER_PROTEINS`
        (``none``/``trx``/``mbp``/``gst``), ignored when `custom_carrier` is given. Must be
        ``"none"`` when `linker` is ``"sumo"``.
    :param add_stop: Append a stop codon.
    :param custom_carrier: A user-supplied carrier protein sequence, used instead of `carrier`.
        Also rejected when `linker` is ``"sumo"``.
    :param avoid_sites: Restriction enzymes (names from :data:`RESTRICTION_SITES`) or raw DNA
        recognition sequences whose sites must not appear in the coding DNA; removed by
        :func:`remove_restriction_sites`.
    :param stop_codon: Which stop codon to append when `add_stop`; a key of :data:`STOP_CODONS`
        (``TAA``/``TAG``/``TGA``), defaulting to ochre for its termination efficiency.
    :param upstream_utr: The vector's real 5' UTR/RBS sequence, when known -- see
        :func:`_five_prime_structure` for why supplying it improves the structural read.
    :param linker: The cleavable linker before the peptide: ``"sumo"`` (default; needs no carrier)
        or ``"tev"`` (a key of :data:`_LINKER_PROTEASE`).
    :param secretion: An N-terminal secretion signal; a key of :data:`SECRETION_SIGNALS`
        (``none``/``pelb``/``alpha_mf``/``igk``/``il2``). Must belong to `host` -- a signal peptide
        is read by its own host's translocation machinery, so a mismatched pair is rejected rather
        than silently built. When set, the signal leads the construct and supplies its own
        initiator Met (no separate start Met is added).
    :returns: A report dict: the assembled protein, its optimized DNA, per-component boundaries,
        CAI, the 5' structure assessment, the linker's cleavage outcome, the yield estimate and
        the restriction-site edits.
    :raises ValueError: For an invalid peptide, host, carrier key, linker key, a carrier requested
        alongside SUMO, His position or stop codon.
    """
    seq = str(peptide or "").strip().upper()
    problem = sorted(set(seq) - _AA)
    if not seq:
        raise ValueError("Empty peptide.")
    if problem:
        raise ValueError(f"Non-standard residue(s): {', '.join(problem)}")
    if his_position != "N":
        raise ValueError("The His-tag is always N-terminal (before the carrier); "
                         "his_position must be 'N'.")
    stop_codon = str(stop_codon or DEFAULT_STOP_CODON).upper()
    if add_stop and stop_codon not in STOP_CODONS:
        raise ValueError(f"Unknown stop codon {stop_codon!r}; choose {sorted(STOP_CODONS)}.")
    linker = str(linker or "sumo").lower()
    if linker not in _LINKER_PROTEASE:
        raise ValueError(f"Unknown linker {linker!r}; choose {sorted(_LINKER_PROTEASE)}.")

    carrier_seq = str(custom_carrier or "").strip().upper() if custom_carrier else \
        CARRIER_PROTEINS.get(carrier)
    if carrier_seq is None:
        raise ValueError(f"Unknown carrier {carrier!r}; choose {sorted(CARRIER_PROTEINS)}.")
    if custom_carrier and (set(carrier_seq) - _AA):
        raise ValueError("Custom carrier has non-standard residues.")
    if linker == "sumo" and carrier_seq:
        raise ValueError(
            "SUMO does not take a carrier: it is already a strong solubility partner on its own, "
            "so an additional Trx/MBP/GST/custom carrier adds bulk with no real benefit. Use "
            "carrier='none' with SUMO, or switch linker='tev' if you want a carrier's solubility "
            "help -- TEV is a short linear motif with no solubility benefit of its own.")

    secretion = str(secretion or "none").lower()
    if secretion not in SECRETION_SIGNALS:
        raise ValueError(f"Unknown secretion signal {secretion!r}; "
                         f"choose {sorted(SECRETION_SIGNALS)}.")
    signal_seq, signal_host, signal_note, signal_ref, signal_ref_url = SECRETION_SIGNALS[secretion]
    if signal_seq and signal_host and host not in _signal_hosts(signal_host):
        allowed = ", ".join(HOST_NAMES.get(h, h) for h in _signal_hosts(signal_host))
        raise ValueError(
            f"The {secretion!r} secretion signal belongs to the {allowed} system, not "
            f"{HOST_NAMES.get(host, host)}. A signal peptide is recognized by its own host's "
            f"translocation machinery, so pairing it with a different host does not secrete "
            f"-- choose a signal listed for this host, or secretion='none'.")

    # Fixed order: [secretion signal], Met, His6, optional carrier, the cleavable linker, peptide.
    # A signal peptide must be the ribosome's FIRST product (it is recognized co-translationally),
    # so it precedes everything -- and it supplies its own initiator Met, so the usual standalone
    # start Met is not added on top of it.
    parts: List[Tuple[str, str]] = []
    if signal_seq:
        parts.append((f"secretion signal ({secretion})", signal_seq))
    else:
        parts.append(("start (Met)", "M"))
    if his_tag:
        parts.append(("His6 tag", HIS_TAG))
    if carrier_seq:
        parts.append(("carrier", carrier_seq))
    linker_seq = SUMO_TAG if linker == "sumo" else TEV_SITE
    linker_label = "SUMO (cleavable linker)" if linker == "sumo" else "TEV site (cleavable linker)"
    parts.append((linker_label, linker_seq))
    parts.append(("peptide", seq))

    protein = "".join(p for _, p in parts)
    # A leading Met is the start; the carrier's own Met (e.g. SUMO's) is kept -- it is part of the
    # fusion. The protein (without the stop) drives the codon optimization; the stop is appended
    # after, and its single codon is not restriction-edited.
    coding = optimize_codons(protein, host)

    # Silent restriction-site removal on the coding region only, then re-optimize-safe (the edits
    # already used synonymous codons, so the protein is unchanged -- assert nothing else).
    restriction_changes: List[Dict[str, Any]] = []
    resolved_avoid: List[str] = []
    if avoid_sites:
        resolved_avoid = [RESTRICTION_SITES.get(s, str(s).upper()) for s in avoid_sites]
        coding, restriction_changes = remove_restriction_sites(coding, protein, host, resolved_avoid)

    dna = coding + (stop_codon if add_stop else "")

    # Component nucleotide boundaries for annotation.
    boundaries: List[Dict[str, Any]] = []
    aa_cursor = 0
    for name, part in parts:
        boundaries.append({"component": name, "protein": part,
                          "nt_start": aa_cursor * 3, "nt_end": (aa_cursor + len(part)) * 3})
        aa_cursor += len(part)

    cai = codon_adaptation_index(dna, host)
    five_prime = _five_prime_structure(dna, upstream_utr=upstream_utr)
    remaining = [c for c in restriction_changes if not c.get("removed", True)]
    return {
        "host": host, "host_name": HOST_NAMES.get(host, host),
        "protein": protein, "protein_length": len(protein),
        "dna": dna, "dna_length": len(dna),
        "components": boundaries,
        "his_tag": his_tag, "his_position": his_position if his_tag else None,
        "carrier": None if not carrier_seq else (carrier if not custom_carrier else "custom"),
        "carrier_note": None if not carrier_seq else (
            CARRIER_NOTES.get(carrier, "custom carrier") if not custom_carrier else "custom carrier"),
        "stop_codon": add_stop,
        "stop_codon_used": stop_codon if add_stop else None,
        "stop_codon_name": STOP_CODONS[stop_codon][0] if add_stop else None,
        "stop_codon_note": STOP_CODONS[stop_codon][1] if add_stop else None,
        "cai": round(cai, 3),
        "five_prime_structure": five_prime,
        "cleavage": _cleavage_report(seq, linker),
        "linker": linker,
        "secretion": secretion,
        "secretion_note": signal_note if signal_seq else SECRETION_SIGNALS["none"][2],
        "secretion_reference": signal_ref, "secretion_reference_url": signal_ref_url,
        "released_peptide_half_life": _released_peptide_half_life(seq, host),
        # Scanned on the PEPTIDE, not the fusion: the carrier and SUMO tag are cleaved off and
        # discarded, so a motif inside them is not a property of the product being made.
        "sumoylation": sumoylation_sites(seq, host),
        "yield_estimate": _yield_estimate(cai),
        "peptide_cai_alone": round(codon_adaptation_index(optimize_codons(seq, host), host), 3),
        "avoided_sites": avoid_sites or [],
        "restriction_changes": restriction_changes,
        "restriction_sites_remaining": len(remaining),
    }


#: MPEPE's own repository (script + pretrained model weights), cloned on first use rather than
#: committed -- it is third-party code plus ~130 MB of weights, the same reason other external
#: downloads (CycPeptMPDB, RefSeq genomes) live in `data/` (gitignored) instead of git history.
MPEPE_REPO_URL: str = "https://github.com/BRITian/MPEPE.git"
MPEPE_ENV: str = (os.environ.get("EXPRESSION_WIZARD_MPEPE_ENV")
                  or os.environ.get("SAMPLE_MPEPE_ENV")
                  or "sample-mpepe")
def _default_mpepe_dir() -> str:
    """
    Resolves where MPEPE's repository and its ~130 MB of weights live.

    This used to be ``<sample repo>/data/mpepe``, derived from the module's own location. After
    the wizard was split out of sAMPle that path moved with the module, which silently pointed at
    an empty directory inside this tool and made :func:`mpepe_available` report ``False`` on a
    host where MPEPE was in fact installed. So the location is now explicit, and an existing
    sAMPle checkout is honoured rather than orphaned.

    Order: ``EXPRESSION_WIZARD_MPEPE_DIR``, then ``SAMPLE_MPEPE_DIR``, then a sibling
    ``data/mpepe`` of this tool's root, then the same path under a sAMPle checkout one level up.

    :returns: The first candidate that exists, else this tool's own default (where
        ``_ensure_mpepe_repo`` would clone it).
    """
    for variable in ("EXPRESSION_WIZARD_MPEPE_DIR", "SAMPLE_MPEPE_DIR"):
        configured = os.environ.get(variable)
        if configured:
            return configured

    tool_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    own = os.path.join(tool_root, "data", "mpepe")
    # A sAMPle checkout this tool was extracted from, when it is still the parent directory.
    inherited = os.path.join(os.path.dirname(tool_root), "data", "mpepe")
    for candidate in (own, inherited):
        if os.path.isdir(candidate):
            return candidate
    return own


MPEPE_DIR: str = _default_mpepe_dir()


def _ensure_mpepe_repo(repo_dir: str = MPEPE_DIR) -> bool:
    """
    Clones MPEPE's repo on first use; a no-op once it is present.

    :param repo_dir: Where to clone it.
    :returns: Whether the prediction script is present after this call.
    """
    script = os.path.join(repo_dir, "MPEPE_pred.codonc4.py")
    if os.path.exists(script):
        return True
    try:
        os.makedirs(os.path.dirname(repo_dir), exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", MPEPE_REPO_URL, repo_dir],
                       check=True, capture_output=True, timeout=300)
    except Exception as e:
        logger.warning(f"Could not clone MPEPE ({MPEPE_REPO_URL}): {e}")
        return False
    return os.path.exists(script)


def rnafold_available() -> bool:
    """
    :returns: Whether ViennaRNA's ``RNAfold`` can be invoked, directly or through
        :data:`EXPRESSION_ENV`. When it cannot, the 5' mRNA structure check is skipped and the
        construct is still designed -- the field is reported as unavailable, never guessed.
    """
    return _rnafold_command() is not None


def mpepe_available() -> bool:
    """:returns: Whether MPEPE's environment and repo are both present."""
    from sample.expression_halflife import predictor_command
    return (predictor_command("python", env=MPEPE_ENV) is not None
            and os.path.exists(os.path.join(MPEPE_DIR, "MPEPE_pred.codonc4.py")))


def mpepe_yield_estimate(dna: str, sequence_id: str = "construct") -> Dict[str, Any]:
    """
    Scores a coding DNA sequence with MPEPE's learned expression-yield model.

    MPEPE predicts *E. coli* soluble expression from the coding (codon) sequence with a 10-model
    ensemble -- exactly the input :func:`build_construct` already produces (its ``"dna"`` field).
    Verified against its own published example (2026-08-14): reproduces the documented AVE scores
    exactly, and cleanly separates its bundled high- vs low-expression example sets (0.74-0.85 vs
    0.09-0.46 mean probability) -- see `DECISIONS.md`'s 2026-08-14 entry.

    Runs in its own environment (`sample-mpepe`): MPEPE requires Python 2.7, TensorFlow 1.15 and
    Theano -- none of which coexist with this project's Python-3 stack or its other predictors'
    environments. See `environments/sample-mpepe.yml` for why that legacy stack is used despite
    being end-of-life, and the real, ongoing risk that represents; this is why the result carries
    an explicit ``note`` about that even when the call succeeds, not only when it fails.

    **Genuinely slow**: ~4 minutes per call (loading TensorFlow, Theano and a 10-model ensemble
    from disk with no warm server) -- like :func:`fold_construct`, this is never part of
    :func:`build_construct`'s fast path; it is an on-demand action a caller opts into explicitly.

    :param dna: Coding DNA (nucleotides, in frame), e.g. ``build_construct(...)["dna"]``.
    :param sequence_id: FASTA header label; carried through to the request only, not the result.
    :returns: ``{"available", "probability", "std", "note"}``, mirroring :func:`fold_construct`'s
        degrade-gracefully shape. ``probability``/``std`` are ``None`` when unavailable or the run
        fails; never a fabricated default.
    """
    from sample.expression_halflife import predictor_command

    result: Dict[str, Any] = {"available": False, "probability": None, "std": None, "note": ""}

    if not _ensure_mpepe_repo():
        result["note"] = ("MPEPE's repository could not be fetched. Run `make env-mpepe` (builds "
                          "the environment) and check network access to GitHub.")
        return result
    python_cmd = predictor_command("python", env=MPEPE_ENV)
    if not python_cmd:
        result["note"] = "MPEPE is not installed. Run `make env-mpepe` to enable it."
        return result
    result["available"] = True
    result["note"] = ("Python 2.7 / TensorFlow 1.15 / Theano -- end-of-life software this project "
                      "does not control the security posture of. Verified working and correct on "
                      "its own published example; see DECISIONS.md.")

    dna = re.sub(r"[^ACGTacgt]", "", str(dna or "")).upper()
    if not dna:
        result["available"] = False
        result["note"] = "No coding sequence to score."
        return result

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        # MPEPE's script expects its model folder alongside the script and the input FASTA (its
        # own documented convention) -- symlink the repo's contents in rather than copying ~130 MB
        # of model weights on every call.
        for name in os.listdir(MPEPE_DIR):
            if name.startswith("."):
                continue
            os.symlink(os.path.join(MPEPE_DIR, name), os.path.join(tmp, name))
        fasta_name = "query.fa"
        with open(os.path.join(tmp, fasta_name), "w", encoding="utf-8") as fh:
            fh.write(f">{sequence_id}\n{dna}\n")
            # Real, confirmed upstream bug (found 2026-08-14, not in MPEPE's own README/issues):
            # its name_seq() collapses a single-record FASTA's name/sequence lists to scalar
            # strings, and the caller then does `zip(name_list, seq_list)` unconditionally --
            # which, on two strings rather than two lists, iterates CHARACTER BY CHARACTER. Each
            # single base then fails MPEPE's own length-3 codon check and it exits (status 0,
            # printing "Your sequence is not a cds!!!" -- silently, no result file, no non-zero
            # exit this caller could have caught). A second dummy record avoids the collapse
            # entirely; only `sequence_id`'s row is read back below.
            fh.write(f">__mpepe_single_seq_workaround__\n{dna}\n")
        try:
            subprocess.run(python_cmd + ["MPEPE_pred.codonc4.py", fasta_name],
                           cwd=tmp, check=True, capture_output=True, timeout=900)
        except Exception as e:
            result["note"] = f"MPEPE run failed: {e}"
            return result

        # The script writes into a dated subdirectory it names itself -- find the result by its
        # fixed filename pattern rather than guess the directory name.
        target = f"Pred_codonc4_{os.path.splitext(fasta_name)[0]}.res"
        result_path = next(
            (os.path.join(root, fn) for root, _dirs, files in os.walk(tmp)
             for fn in files if fn == target), None)
        if not result_path:
            result["note"] = "MPEPE produced no result file."
            return result

        try:
            with open(result_path, encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("#") or not line.strip():
                        continue
                    parts = line.strip().split("\t")
                    # Two rows are present (the workaround above); match by id explicitly rather
                    # than take the first, so a future MPEPE version reordering its output can't
                    # silently return the dummy row's score instead of the real one.
                    if len(parts) >= 3 and parts[0] == sequence_id:
                        result["probability"] = float(parts[1])
                        result["std"] = float(parts[2])
                        break
            if result["probability"] is None:
                result["note"] = "MPEPE's result file did not contain the requested sequence."
        except Exception as e:
            result["note"] = f"Could not parse MPEPE output: {e}"
    return result


#: Component name -> the GenBank feature key and qualifiers it maps to. Written with real,
#: standard INSDC feature keys (`sig_peptide`, `CDS`, `misc_feature`) rather than invented ones, so
#: SnapGene and Benchling render each part as the annotation it actually is instead of a generic
#: block. `/note` carries the human-readable label both tools display.
_GENBANK_FEATURE_KEYS: Dict[str, str] = {
    "start (Met)": "misc_feature",
    "His6 tag": "misc_feature",
    "carrier": "misc_feature",
    "SUMO (cleavable linker)": "misc_feature",
    "TEV site (cleavable linker)": "misc_feature",
    "peptide": "misc_feature",
}


def construct_fasta(construct: Dict[str, Any], name: str = "sample_construct",
                    molecule: str = "dna", line_width: int = 60) -> str:
    """
    Renders a built construct as FASTA -- the plain-sequence companion to
    :func:`construct_genbank`, for the many tools that take a sequence and nothing else
    (primer design, a synthesis order form, BLAST).

    The header carries the construct's composition rather than just a name, since FASTA has
    nowhere else to put it: strip the header and the file is only a sequence, so what the parts
    were would otherwise be lost the moment it leaves this page.

    :param construct: A :func:`build_construct` result.
    :param name: Sequence id for the header.
    :param molecule: ``"dna"`` for the coding sequence, ``"protein"`` for the assembled protein.
    :param line_width: Residues/bases per line; 60 is the conventional FASTA width.
    :returns: The FASTA record as text.
    :raises ValueError: For an unknown `molecule`.
    """
    molecule = str(molecule or "dna").lower()
    if molecule not in ("dna", "protein"):
        raise ValueError(f"Unknown molecule {molecule!r}; choose 'dna' or 'protein'.")

    sequence = construct["dna"] if molecule == "dna" else construct["protein"]
    parts = " | ".join(c["component"] for c in construct.get("components", []))
    header = (f">{name} {'CDS' if molecule == 'dna' else 'protein'} "
              f"host={construct.get('host', '')} linker={construct.get('linker', '')} "
              f"secretion={construct.get('secretion', 'none')} cai={construct.get('cai', '')}"
              + (f" [{parts}]" if parts else ""))
    lines = [sequence[i:i + line_width] for i in range(0, len(sequence), line_width)]
    return header + "\n" + "\n".join(lines) + "\n"


def construct_genbank(construct: Dict[str, Any], name: str = "construct",
                      molecule: str = "dna") -> str:
    """
    Renders a built construct as a GenBank flat file, for SnapGene / Benchling / ApE.

    Written with BioPython's own GenBank writer rather than string-formatted by hand: the format
    has strict column and continuation rules that a hand-rolled writer gets subtly wrong in ways
    that only show up when a downstream tool refuses the file.

    Every component :func:`build_construct` already tracked (the secretion signal, His-tag,
    carrier, cleavable linker, peptide) becomes its own annotated feature, so opening the file
    shows the same coloured part map the wizard displays -- rather than one opaque sequence the
    user has to re-annotate by hand.

    :param construct: A :func:`build_construct` result.
    :param name: LOCUS name for the record.
    :param molecule: ``"dna"`` for the coding sequence (with per-part features and a translated
        CDS), or ``"protein"`` for the assembled protein (features in amino-acid coordinates).
    :returns: The GenBank flat file as text.
    :raises ValueError: For an unknown `molecule`.
    """
    from Bio.Seq import Seq
    from Bio.SeqFeature import FeatureLocation, SeqFeature
    from Bio.SeqRecord import SeqRecord
    from io import StringIO
    from Bio import SeqIO

    molecule = str(molecule or "dna").lower()
    if molecule not in ("dna", "protein"):
        raise ValueError(f"Unknown molecule {molecule!r}; choose 'dna' or 'protein'.")

    is_dna = molecule == "dna"
    sequence = construct["dna"] if is_dna else construct["protein"]
    record = SeqRecord(
        Seq(sequence), id=name[:16] or "construct", name=name[:16] or "construct",
        description=(f"Expression construct for {construct.get('host_name', '')} "
                     f"({'coding sequence' if is_dna else 'protein'})").strip(),
        annotations={
            "molecule_type": "DNA" if is_dna else "protein",
            "topology": "linear",
            "source": construct.get("host_name", ""),
            # Not a real accession -- this is a designed construct, not a database record. Saying
            # so explicitly is better than leaving a blank field a tool may fill with something
            # that looks authoritative.
            "comment": ("Designed by the Expression Wizard. Not a database record: no "
                        "accession is claimed. "
                        f"CAI {construct.get('cai')}; linker {construct.get('linker')}; "
                        f"secretion {construct.get('secretion')}."),
        })

    for component in construct.get("components", []):
        start, end = component["nt_start"], component["nt_end"]
        if not is_dna:
            start, end = start // 3, end // 3
        label = component["component"]
        key = _GENBANK_FEATURE_KEYS.get(label, "misc_feature")
        if label.startswith("secretion signal"):
            key = "sig_peptide"
        record.features.append(SeqFeature(
            FeatureLocation(start, end), type=key,
            # `label` is what SnapGene shows on the map; `note` is the portable INSDC equivalent,
            # and Benchling reads both -- emit both rather than pick one and lose a viewer.
            qualifiers={"label": [label], "note": [label]}))

    if is_dna:
        # The CDS spans the whole record, stop codon included -- that is the GenBank convention,
        # and it is what makes SnapGene/Benchling show the translation against the right frame.
        record.features.insert(0, SeqFeature(
            FeatureLocation(0, len(sequence)), type="CDS",
            qualifiers={"label": ["expression construct"], "note": ["expression construct"],
                        "translation": [construct["protein"]],
                        "codon_start": ["1"], "transl_table": ["11"]}))

    handle = StringIO()
    SeqIO.write(record, handle, "genbank")
    return handle.getvalue()


def available_hosts() -> List[Dict[str, str]]:
    """:returns: ``[{"id", "name"}]`` for the supported expression hosts, for a UI dropdown."""
    return [{"id": h, "name": HOST_NAMES.get(h, h)} for h in CODON_USAGE]


def available_carriers() -> List[Dict[str, str]]:
    """:returns: ``[{"id", "note"}]`` for the supported carriers, for a UI dropdown."""
    return [{"id": c, "note": CARRIER_NOTES.get(c, "")} for c in CARRIER_PROTEINS]


#: A signal's declared host -> every host whose translocation machinery actually recognizes it.
#: Only one entry is not one-to-one, and it is not a convenience: the alpha-factor prepro leader
#: is *S. cerevisiae*'s OWN sequence (UniProt P01149) that P. pastoris adopted, so it is native to
#: `yeast` and standard in `pichia` -- restricting it to either alone would be wrong.
_SIGNAL_HOST_ALIASES: Dict[str, Tuple[str, ...]] = {"pichia": ("pichia", "yeast")}


def _signal_hosts(signal_host: str) -> Tuple[str, ...]:
    """:returns: Every host that can use a signal declared for `signal_host`."""
    return _SIGNAL_HOST_ALIASES.get(signal_host, (signal_host,))


def available_secretion_signals() -> List[Dict[str, str]]:
    """
    :returns: ``[{"id", "host", "hosts", "note", "reference", "reference_url"}]`` for the
        supported secretion signals, for a UI dropdown. ``hosts`` is the full list of hosts that
        can use the signal (see :data:`_SIGNAL_HOST_ALIASES` -- the alpha-factor leader is valid
        for both yeasts); it is empty for ``"none"``, which is valid everywhere. The UI filters on
        ``hosts`` so it offers exactly what :func:`build_construct` will accept. The reference
        travels with each entry so the page can cite where the sequence and the recommendation
        come from.
    """
    return [{"id": s, "host": host, "hosts": list(_signal_hosts(host)) if host else [],
             "note": note, "reference": ref, "reference_url": url}
            for s, (_seq, host, note, ref, url) in SECRETION_SIGNALS.items()]


def available_restriction_enzymes() -> List[Dict[str, str]]:
    """:returns: ``[{"name", "site"}]`` for the restriction enzymes the wizard can avoid."""
    return [{"name": name, "site": site} for name, site in sorted(RESTRICTION_SITES.items())]


def available_stop_codons() -> List[Dict[str, str]]:
    """:returns: ``[{"codon", "name", "note"}]`` for the selectable stop codons, for a UI dropdown."""
    return [{"codon": codon, "name": name, "note": note}
            for codon, (name, note) in STOP_CODONS.items()]

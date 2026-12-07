#!/usr/bin/env python3
"""
Builds ``paper/manuscript_jcim.docx`` — the sAMPle manuscript converted to Word (.docx),
reframed for the ACS Journal of Chemical Information and Modeling (JCIM), with all
figures embedded, ACS-formatted tables, and verified DOI numbers on references.
"""
import os
import re
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

PAPER_DIR = Path(__file__).resolve().parent
FIGURES_DIR = PAPER_DIR / "figures"
OUT_DOCX = PAPER_DIR / "manuscript_jcim.docx"

#: Tracked-corrections build. Same manuscript, preceded by a revision summary naming every
#: change made in response to review, so a reader can see what moved without diffing two PDFs.
OUT_DOCX_CORRECTED = PAPER_DIR / "manuscript__corrected.docx"

#: Every correction applied after the first review round.
#:
#: Each entry is (section, what changed, why). "Why" names the review finding it answers, so the
#: table doubles as a point-by-point response. Entries are appended as corrections are made --
#: a change that is not recorded here does not appear in the tracked build, which is the point:
#: the registry is the single place that has to be kept honest.
REVISIONS: List[Tuple[str, str, str]] = [
    ("Title",
     "\u201cHomology-Isolated\u201d \u2192 \u201cSequence-Cluster-Aware\u201d.",
     "CD-HIT is representative-based and cannot guarantee that every cross-partition pair falls "
     "below 40% identity; the original wording claimed a guarantee the method does not provide."),
    ("3.4 Recency check",
     "Added an evaluation across publication era within the dated-citation stratum of the "
     "holdout: precision/recall 0.811/0.750 for peptides first reported in 2024 or later against "
     "0.835/0.708 for pre-2015, with the prevalence confound and the distinction from a true "
     "temporal split stated.",
     "Reviewers asked for validation on peptides published after development; this is the "
     "strongest such check the existing data supports, and its limits are reported with it."),
    ("Abstract",
     "Recall (0.619) and selective coverage (0.6\u201338.6%) reported alongside precision; "
     "\u201cbiological prevalence\u201d \u2192 \u201cbenchmark positive fraction\u201d; the ESM-2 "
     "result restated as consistent with generator artifacts rather than proven to be caused by "
     "them; an explicit statement that no prospective experimental validation is presented.",
     "The abstract reported only the metrics on which the classifier wins, and asserted a "
     "mechanism the experiment establishes separability for but does not identify."),
    ("1. Introduction",
     "The AMR figure is given as 4.95 million deaths associated with bacterial AMR in 2019, not "
     "an invariant annual rate; the resistance-barrier claim is qualified; \u201cempirical "
     "proof\u201d replaced with evidence-proportionate wording.",
     "Overstatement of both an epidemiological estimate and what a retrospective analysis can "
     "establish."),
    ("2.3 Negative-class construction",
     "Swiss-Prot bands renamed \u201cputative negatives\u201d; the intermediate potency band "
     "defined unambiguously as > 10 and \u2264 100 \u03bcM; thresholds described as operational "
     "rather than clinical breakpoints.",
     "Absence of an antimicrobial annotation is not demonstrated inactivity, and the original "
     "band boundaries overlapped at 10 and 100 \u03bcM."),
    ("2.3 Homology isolation",
     "Partitioning described as cluster-disjoint, with an explicit statement that no "
     "all-against-all identity audit of the split was performed; parameters moved to "
     "Supplementary Method M5.",
     "The original text claimed no pair sharing \u2265 40% identity crosses the split, which "
     "representative-based clustering does not establish."),
    ("3.3 Shortcut learning",
     "The n-gram mechanism restated as the most parsimonious reading rather than the "
     "demonstrated cause, with the controls that would identify it named as absent.",
     "ROC-AUC 0.9999 establishes separability, not the mechanism behind it."),
    ("3.4 Benchmarking",
     "The holdout reconciled explicitly (N = 13,188 drawn from the 66,675 labelled peptides); "
     "recall trade-off stated (0.619 vs 0.802\u20130.960); the single-threshold limitation and "
     "the absence of a training-overlap audit stated; the prospective synthesis-savings claim "
     "withdrawn.",
     "The text described 66,675 as the holdout, reported only the metrics favouring sAMPle, and "
     "claimed a prospective benefit from retrospective data."),
    ("3.4 Prior shift",
     "The namespace arithmetic stated (9 failed + 23 withdrawn + 1 served = 33); "
     "\u201cdouble-counted imbalance\u201d softened to an association pending a factorial "
     "ablation.",
     "Stacking undersampling and reweighting is a design choice whose cause was not isolated."),
    ("3.6 Unit-conversion artifact",
     "Replaced the two-cohort comparison with a PAIRED test on the same \u03bcg/mL-measured "
     "E. coli rows before and after conversion: \u03c1 = +0.200 \u2192 +0.438 (\u0394 = +0.238), "
     "with a \u03bcM control moving 0.000. Mechanism claims restated as associations.",
     "The published \u03c1 = +0.072 vs +0.200 contrast was between different peptides, so it "
     "could not isolate the arithmetic; it also understated the true size of the artifact."),
    ("3.8 Potency regressors",
     "Reframed as a negative result. The four models are withheld from the web interface and "
     "excluded from the offline CLI; selection optimism stated explicitly.",
     "Serving models whose grouped-CV R\u00b2 collapses to 0.049\u20130.214, while 23 classifiers "
     "were withdrawn for a calibration failure, applied two standards to two sets of models."),
    ("4. Conclusions",
     "Rewritten to carry the limitations: unverified mined records, putative-negative bias, "
     "limits of cluster isolation, retrospective benchmarking, low selective coverage, and "
     "unestablished regressor generalization.",
     "The conclusions asserted outcomes the evidence does not reach."),
    ("Tables",
     "Inline **bold** spans now render as bold instead of literal asterisks (35 cells affected).",
     "The bold test required the whole cell to be wrapped, so cells like \u201c**0.933** "
     "[0.917, 0.952]\u201d typeset their asterisks."),
    ("Figures 10 and 12",
     "Regenerated: Figure 10 at 522 dpi (was 262, below the 300 dpi floor) with a legend and "
     "corrected \u03bcM/scientific notation; Figure 12 legends moved clear of the data and type "
     "sizes raised above the 4.5 pt minimum.",
     "Both figures fell below ACS artwork requirements at their published size, and Figure 12's "
     "legends overlapped the plotted points."),
    ("Supporting Information",
     "Added ASSOCIATED CONTENT with an ACS-format listing; Methods M1\u2013M9, Figures S1\u2013S8 "
     "and Tables S1\u2013S5 created and all 12 items cited in the body.",
     "The manuscript cited Supplementary Table S1 without declaring any Supporting Information."),
    ("2.5, 3.7, Data and Software Availability",
     "Removed every remaining description of the four potency regressors as served or bundled: a "
     "dangling fragment in 2.5, the CLI's regression output rows, the active Analysis-menu entry "
     "in 3.7, and the availability statement's claim that the CLI ships them.",
     "Section 3.8 withdrew the regressors but three other sections still described them as live, "
     "contradicting it."),
    ("2.1 Curation",
     "Stated that the 147-document audit is a pre-mitigation measurement, that the residual error "
     "rate after tiers 1-2 was not re-measured, that zero records carry a curator verification "
     "mark at v1.0.0, and that mined records therefore enter the modeling and SAR cohorts "
     "unverified with no verified-only subset shipped.",
     "The audit reported a 56.7% false-positive rate among audited extracted records, but the "
     "manuscript did not say what remained after mitigation or whether unverified records reach "
     "the models; a deployed curation interface is not completed curation."),
    ("3.4 Benchmark cohort",
     "Explained the attrition: the 13,188-peptide holdout is reduced to a label-blind random "
     "sample of at most 1,000 (fixed seed), of which 967 parse in every reference tool.",
     "The drop from N = 13,188 to n = 967 was unexplained and invited the suspicion of a "
     "selection on predicted activity."),
    ("3.5 kNN representation",
     "Added a paragraph reconciling the exclusion of ESM-2 from supervised classifiers with its "
     "use in the kNN, and tying the 0.6-38.6% selective coverage to evolutionary embedding "
     "density for synthetic and de novo peptides.",
     "Using ESM-2 in one module after excluding it from another was left undiscussed."),
    ("2.5 ADMET",
     "Moved sample-cleaver's validation statistics to Supplementary Note S8 and condensed the "
     "module description.",
     "Standalone validation metrics appeared in Methods with no corresponding Results, against "
     "ACS structure."),
    ("Table 5",
     "Removed the six rows whose comparator cells were all \u201cnot assessed\u201d and rewrote the "
     "caption to state what the table does and does not compare.",
     "Those rows compared a modelling platform against static repositories on capabilities they "
     "never claimed, which measures a difference in kind rather than in quality."),
    ("3.6 Sensitivity control",
     "Added a control recomputing the two headline target SAR profiles on precursor-repository "
     "peptides only, excluding all 5,135 mined entries: every correlation moves by at most 0.029 "
     "and the Gram-negative/Gram-positive contrast is unchanged.",
     "Section 2.1 discloses that mined records enter the SAR cohorts unverified, which raises the "
     "question of whether they distort the profiles; this bounds their influence."),
    ("Abstract",
     "Rewritten from a results digest into the manuscript\u2019s argument: four separable ways "
     "retrospective AMP benchmarks overstate deployment performance, each quantified. Length "
     "345 \u2192 ~270 words and numeric results cut to the few that carry the argument.",
     "The abstract read as compressed Results \u2014 40 sentences and 41 numbers \u2014 with no "
     "stated central contribution."),
    ("1. Introduction",
     "The four deliverables are reframed as one argument in four measurements, with the resource "
     "presented as what makes the measurements possible rather than as a co-equal contribution.",
     "The paper read as \u201chere are all the things we built\u201d rather than one scientific "
     "contribution."),
    ("3.7 Platform",
     "Cut to the three capabilities that bear on the arguments \u2014 search and export, the "
     "within-unit SAR constraint, and the UMAP neighbourhood the conformal gate acts on. Server "
     "architecture, Redis caching, account management and the endpoint inventory moved to "
     "Supplementary Note S9.",
     "The section read as software documentation, which invites the criticism that the "
     "manuscript is a manual rather than a study."),
    ("3.6 Sensitivity baselines",
     "Recomputed the control with sample.sar's own descriptor pipeline so its baselines equal "
     "the values Table 4 and the Figure 10 caption report: \u03c1 = +0.331 and +0.075 for "
     "E. coli, +0.085 and +0.250 for S. aureus. Largest shift on excluding mined records is "
     "0.030.",
     "The first version read net charge from the descriptors table rather than deriving it from "
     "the sequence, giving +0.089 against a published +0.085 for S. aureus."),
    ("Table 2 caption",
     "\u201cbiological prevalence\u201d \u2192 \u201cbenchmark positive fraction\u201d.",
     "The abstract was corrected in an earlier round but the caption still carried the "
     "superseded phrase."),
    ("Terminology",
     "\u201chomology-isolated\u201d / \u201chomology isolation\u201d replaced with "
     "\u201ccluster-isolated\u201d / \u201ccluster isolation\u201d throughout the abstract, the 2.3 "
     "and 3.4 headings, the Figure 9 caption and the Supporting Information listing.",
     "The title was corrected but five other places still claimed homology isolation, which "
     "representative-based clustering does not deliver."),
    ("Supporting Information",
     "ASSOCIATED CONTENT now lists Notes S1\u2013S8 and describes Note S8; the note itself was "
     "moved into the Supplementary Notes section and the SI PDF rebuilt.",
     "Section 2.5 cited Note S8 while the listing stopped at S7 and the rendered PDF did not "
     "contain it."),
    ("2.1 / 3.1 reconciliation",
     "Distinguished the offline novelty adjudication of the 1,699 string-absent candidates "
     "(264 excluded from training) from the web portal, whose tables are empty at v1.0.0, and "
     "stated that the 3,436 mined peptides overlapping precursor repositories receive neither.",
     "Section 2.1 said no record is verified while Section 3.1 described a graded verification, "
     "which read as a contradiction."),
    ("Copyediting",
     "Fixed a duplicated \u201cassociated with\u201d in the Introduction and a duplicated "
     "\u201cbuttons to links to\u201d in 3.7, and stopped 3.7 listing a withheld view as an active "
     "menu entry.",
     "Both slips were introduced by earlier tracked edits."),
    ("Counts",
     "Biological targets 2,081 \u2192 2,049, with the 7,663 \u2192 7,335 \u2192 2,049 "
     "derivation stated.",
     "Records whose assay metric is a placeholder carry no usable measurement and are excluded "
     "from the target views, so the served figure and the manuscript had diverged."),
]

NAVY = RGBColor(0x0F, 0x2C, 0x59)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x47, 0x55, 0x69)


# ---------------------------------------------------------------------------
# Low-level XML styling helpers for publication-grade ACS/JCIM Word formatting
# ---------------------------------------------------------------------------

def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=60, bottom=60, left=90, right=90) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_booktabs_borders(table) -> None:
    """Applies clean ACS/booktabs horizontal-only rules (top, header-bottom, bottom)."""
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '  <w:top w:val="single" w:sz="12" w:space="0" w:color="0F2C59"/>'
        '  <w:bottom w:val="single" w:sz="12" w:space="0" w:color="0F2C59"/>'
        '  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '  <w:left w:val="none"/>'
        '  <w:right w:val="none"/>'
        '  <w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)


def add_rich_runs(paragraph, segments: Sequence[Tuple[str, str]]) -> None:
    """
    Appends formatted text runs to ``paragraph``.
    Each item is ``(text, style_flags)`` where ``style_flags`` can contain:
      'b' (bold), 'i' (italic), 's' (superscript), 'u' (subscript), 'c' (monospace code).
    """
    for text, flags in segments:
        run = paragraph.add_run(text)
        if "b" in flags:
            run.bold = True
        if "i" in flags:
            run.italic = True
        if "s" in flags:
            run.font.superscript = True
        if "u" in flags:
            run.font.subscript = True
        if "c" in flags:
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)


def add_body_p(doc: docx.Document, text_or_segments, *, space_after: float = 6.0):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if isinstance(text_or_segments, str):
        p.add_run(text_or_segments)
    else:
        add_rich_runs(p, text_or_segments)
    return p


def add_heading_1(doc: docx.Document, title: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(title.upper())
    run.bold = True
    run.font.size = Pt(12)
    run.font.color.rgb = NAVY
    return p


def add_heading_2(doc: docx.Document, title: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(title)
    run.bold = True
    run.font.size = Pt(11)
    run.font.color.rgb = SLATE
    return p


def add_bullet(doc: docx.Document, lead_bold: str, rest: str):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.12
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r1 = p.add_run(lead_bold)
    r1.bold = True
    p.add_run(rest)
    return p


def add_figure(doc: docx.Document, filename: str, fig_num: int, caption_lead: str, caption_body: str, width_in: float = 6.1):
    fig_path = FIGURES_DIR / filename
    if not fig_path.is_file():
        raise FileNotFoundError(f"Missing manuscript figure: {fig_path}")
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(8)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(fig_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(10)
    p_cap.paragraph_format.line_spacing = 1.08
    p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r_lbl = p_cap.add_run(f"Figure {fig_num}. ")
    r_lbl.bold = True
    r_lbl.font.size = Pt(9.5)
    r_lead = p_cap.add_run(caption_lead + " ")
    r_lead.bold = True
    r_lead.font.size = Pt(9.5)
    r_body = p_cap.add_run(caption_body)
    r_body.font.size = Pt(9.5)


def add_table(doc: docx.Document, table_num: int, caption: str, headers: List[str], rows: List[List[str]], *, font_size: float = 8.5):
    p_cap = doc.add_paragraph()
    p_cap.paragraph_format.space_before = Pt(10)
    p_cap.paragraph_format.space_after = Pt(4)
    p_cap.paragraph_format.keep_with_next = True
    r1 = p_cap.add_run(f"Table {table_num}. ")
    r1.bold = True
    r1.font.size = Pt(9.5)
    r2 = p_cap.add_run(caption)
    r2.font.size = Pt(9.5)

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_booktabs_borders(tbl)

    # Header row
    hdr_cells = tbl.rows[0].cells
    for idx, text in enumerate(headers):
        cell = hdr_cells[idx]
        set_cell_shading(cell, "E2E8F0")
        set_cell_margins(cell, top=60, bottom=60, left=70, right=70)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text)
        r.bold = True
        r.font.size = Pt(font_size)
        r.font.color.rgb = NAVY

    # Body rows
    for r_i, row_vals in enumerate(rows):
        cells = tbl.rows[r_i + 1].cells
        shade = "F8FAFC" if (r_i % 2 == 1) else None
        for c_i, val in enumerate(row_vals):
            cell = cells[c_i]
            if shade:
                set_cell_shading(cell, shade)
            set_cell_margins(cell, top=45, bottom=45, left=70, right=70)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            # **bold** spans anywhere in the cell, not only a cell that is entirely wrapped.
            # The previous test required the value to both start and end with "**", so a cell
            # like "**0.933** [0.917, 0.952]" failed it and the asterisks were typeset literally
            # -- 35 of them across the tables of the submitted draft.
            for piece in re.split(r"(\*\*.+?\*\*)", val):
                if not piece:
                    continue
                emphasized = piece.startswith("**") and piece.endswith("**") and len(piece) > 4
                r = p.add_run(piece[2:-2] if emphasized else piece)
                r.bold = emphasized
                r.font.size = Pt(font_size)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(6)


# ---------------------------------------------------------------------------
# Verified ACS / JCIM Bibliography with explicit DOI numbers
# ---------------------------------------------------------------------------

REFERENCES: List[Tuple[str, str]] = [
    # (citation_text_before_doi, doi_or_url)
    (
        "Murray, C. J. L.; Ikuta, K. S.; Sharara, F.; Swetschinski, L.; Aguilar, G. R.; Gray, A.; "
        "Han, C.; Bisignano, C.; Rao, P.; Wool, E.; et al. Global Burden of Bacterial Antimicrobial "
        "Resistance in 2019: A Systematic Analysis. Lancet 2022, 399 (10325), 629–655.",
        "DOI: 10.1016/S0140-6736(21)02724-0",
    ),
    (
        "Zasloff, M. Antimicrobial Peptides of Multicellular Organisms. Nature 2002, 415 (6870), 389–395.",
        "DOI: 10.1038/415389a",
    ),
    (
        "Marr, A. K.; Gooderham, W. J.; Hancock, R. E. W. Antibacterial Peptides for Therapeutic Use: "
        "Obstacles and Realistic Outlook. Curr. Opin. Pharmacol. 2006, 6 (5), 468–472.",
        "DOI: 10.1016/j.coph.2006.04.006",
    ),
    (
        "Lazzaro, B. P.; Zasloff, M.; Rolff, J. Antimicrobial Peptides: Application Informed by Evolution. "
        "Science 2020, 368 (6490), eaau5480.",
        "DOI: 10.1126/science.aau5480",
    ),
    (
        "Hancock, R. E. W.; Haney, E. F.; Gill, E. E. The Immunology of Host Defence Peptides: Beyond "
        "Antimicrobial Activity. Nat. Rev. Immunol. 2016, 16 (5), 321–334.",
        "DOI: 10.1038/nri.2016.29",
    ),
    (
        "Wang, G.; Li, X.; Wang, Z. APD3: The Antimicrobial Peptide Database as a Tool for Research and "
        "Education. Nucleic Acids Res. 2016, 44 (D1), D1087–D1093.",
        "DOI: 10.1093/nar/gkv1278",
    ),
    (
        "Ma, T.; Huang, Y.; Liu, H.; Wu, W.; Ren, L.; Akhtar, F.; Nawaz, M.; Hua, Z.; Zheng, H.; Lao, X. "
        "DRAMP 5.0: An Update Integrating Sequence and Structure in a Novel FASTS Format for AI-Driven "
        "Design of Antimicrobial Peptides. Nucleic Acids Res. 2026, advance article.",
        "DOI: 10.1093/nar/gkag989",
    ),
    (
        "Pirtskhalava, M.; Amstrong, A. A.; Grigolava, M.; Chubinidze, M.; Alimbarashvili, E.; "
        "Vishnepolsky, B.; Gabrielian, A.; Rosenthal, A.; Hurt, D. E.; Tartakovsky, M. DBAASP v3: "
        "Database of Antimicrobial/Cytotoxic Activity and Structure of Peptides as a Resource for "
        "Development of New Therapeutics. Nucleic Acids Res. 2021, 49 (D1), D288–D297.",
        "DOI: 10.1093/nar/gkaa991",
    ),
    (
        "Yao, L.; Guan, J.; Xie, P.; Chung, C. R.; Zhao, Z.; Dong, D.; Guo, Y.; Zhang, W.; Deng, J.; "
        "Pang, Y.; Liu, Y.; Peng, Y.; Horng, J. T.; Chiang, Y. C.; Lee, T. Y. dbAMP 3.0: Updated "
        "Resource of Antimicrobial Activity and Structural Annotation of Peptides in the Post-Pandemic "
        "Era. Nucleic Acids Res. 2025, 53 (D1), D364–D376.",
        "DOI: 10.1093/nar/gkae1019",
    ),
    (
        "Gawde, U.; Chakraborty, S.; Waghu, F. H.; Barai, R. S.; Khanderkar, A.; Indraguru, R.; Shirsat, "
        "T.; Idicula-Thomas, S. CAMPR4: A Database of Natural and Synthetic Antimicrobial Peptides. "
        "Nucleic Acids Res. 2023, 51 (D1), D377–D384.",
        "DOI: 10.1093/nar/gkac933",
    ),
    (
        "Agrawal, P.; Bhagat, D.; Mahalwal, M.; Sharma, N.; Raghava, G. P. S. AntiCP 2.0: An Updated "
        "Model for Predicting Anticancer Peptides. Briefings Bioinf. 2021, 22 (3), bbaa153.",
        "DOI: 10.1093/bib/bbaa153",
    ),
    (
        "Ji, Z.; Lee, N.; Frieske, R.; Yu, T.; Su, D.; Xu, Y.; Ishii, E.; Bang, Y. J.; Madotto, A.; "
        "Fung, P. Survey of Hallucination in Natural Language Generation. ACM Comput. Surv. 2023, "
        "55 (12), Article 248, 1–38.",
        "DOI: 10.1145/3571730",
    ),
    (
        "Bairoch, A. The Cellosaurus, a Cell-Line Knowledge Resource. J. Biomol. Tech. 2018, 29 (2), 25–38.",
        "DOI: 10.7171/jbt.18-2902-002",
    ),
    (
        "Osorio, D.; Rondón-Villarreal, P.; Torres, R. Peptides: A Package for Data Mining of "
        "Antimicrobial Peptides. R J. 2015, 7 (1), 4–14.",
        "DOI: 10.32614/RJ-2015-001",
    ),
    (
        "Lin, Z.; Akin, H.; Rao, R.; Hie, B.; Zhu, Z.; Lu, W.; Smetanin, N.; Verkuil, R.; Kabeli, O.; "
        "Shmueli, Y.; et al. Evolutionary-Scale Prediction of Atomic-Level Protein Structure with a "
        "Language Model. Science 2023, 379 (6637), 1123–1130.",
        "DOI: 10.1126/science.ade2574",
    ),
    (
        "Jumper, J.; Evans, R.; Pritzel, A.; Green, T.; Figurnov, M.; Ronneberger, O.; Tunyasuvunakool, "
        "K.; Bates, R.; Žídek, A.; Potapenko, A.; et al. Highly Accurate Protein Structure Prediction "
        "with AlphaFold. Nature 2021, 596 (7873), 583–589.",
        "DOI: 10.1038/s41586-021-03819-2",
    ),
    (
        "Mirdita, M.; Schütze, K.; Moriwaki, Y.; Heo, L.; Ovchinnikov, S.; Steinegger, M. ColabFold: "
        "Making Protein Folding Accessible to All. Nat. Methods 2022, 19 (6), 679–682.",
        "DOI: 10.1038/s41592-022-01488-1",
    ),
    (
        "Fu, L.; Niu, B.; Zhu, Z.; Wu, S.; Li, W. CD-HIT: Accelerated for Clustering the Next-Generation "
        "Sequencing Data. Bioinformatics 2012, 28 (23), 3150–3152.",
        "DOI: 10.1093/bioinformatics/bts565",
    ),
    (
        "Mistry, J.; Chuguransky, S.; Williams, L.; Qureshi, M.; Salazar, G. A.; Sonnhammer, E. L. L.; "
        "Tosatto, S. C. E.; Paladin, L.; Raj, S.; Richardson, L. J.; et al. Pfam: The Protein Families "
        "Database in 2021. Nucleic Acids Res. 2021, 49 (D1), D412–D419.",
        "DOI: 10.1093/nar/gkaa913",
    ),
    (
        "Eddy, S. R. Accelerated Profile HMM Searches. PLoS Comput. Biol. 2011, 7 (10), e1002195.",
        "DOI: 10.1371/journal.pcbi.1002195",
    ),
    (
        "Camacho, C.; Coulouris, G.; Avagyan, V.; Ma, N.; Papadopoulos, J.; Bealer, K.; Madden, T. L. "
        "BLAST+: Architecture and Applications. BMC Bioinf. 2009, 10, 421.",
        "DOI: 10.1186/1471-2105-10-421",
    ),
    (
        "Chen, T.; Guestrin, C. XGBoost: A Scalable Tree Boosting System. In Proceedings of the 22nd ACM "
        "SIGKDD International Conference on Knowledge Discovery and Data Mining; ACM: New York, 2016; "
        "pp 785–794.",
        "DOI: 10.1145/2939672.2939785",
    ),
    (
        "Wang, C.; Wu, Q.; Weimer, M.; Zhu, E. FLAML: A Fast and Lightweight AutoML Library. Proc. Mach. "
        "Learn. Syst. (MLSys) 2021, 3, 434–447.",
        "DOI: 10.48550/arXiv.1911.04706",
    ),
    (
        "Pedregosa, F.; Varoquaux, G.; Gramfort, A.; Michel, V.; Thirion, B.; Grisel, O.; Blondel, M.; "
        "Prettenhofer, P.; Weiss, R.; Dubourg, V.; et al. Scikit-learn: Machine Learning in Python. "
        "J. Mach. Learn. Res. 2011, 12, 2825–2830.",
        "DOI: 10.48550/arXiv.1201.0490",
    ),
    (
        "Cock, P. J. A.; Antao, T.; Chang, J. T.; Chapman, B. A.; Cox, C. J.; Dalke, A.; Friedberg, I.; "
        "Hamelryck, T.; Kauff, F.; Wilczynski, B.; de Hoon, M. J. L. Biopython: Freely Available Python "
        "Tools for Computational Molecular Biology and Bioinformatics. Bioinformatics 2009, 25 (11), "
        "1422–1423.",
        "DOI: 10.1093/bioinformatics/btp163",
    ),
    (
        "Landrum, G. RDKit: Open-Source Cheminformatics Software. https://www.rdkit.org.",
        "DOI: 10.5281/zenodo.591637",
    ),
    (
        "Sehnal, D.; Bittrich, S.; Deshpande, M.; Svobodová, R.; Berka, K.; Bazgier, V.; Velankar, S.; "
        "Burley, S. K.; Koča, J.; Rose, A. S. Mol* Viewer: Modern Web App for 3D Visualization and "
        "Analysis of Large Biomolecular Structures. Nucleic Acids Res. 2021, 49 (W1), W431–W437.",
        "DOI: 10.1093/nar/gkab314",
    ),
    (
        "McInnes, L.; Healy, J.; Melville, J. UMAP: Uniform Manifold Approximation and Projection. "
        "J. Open Source Software 2018, 3 (29), 861.",
        "DOI: 10.21105/joss.00861",
    ),
    (
        "Santos-Júnior, C. D.; Pan, S.; Zhao, X.-M.; Coelho, L. P. Macrel: Antimicrobial Peptide "
        "Screening in Genomes and Metagenomes. PeerJ 2020, 8, e10555.",
        "DOI: 10.7717/peerj.10555",
    ),
    (
        "Li, C.; Sutherland, D.; Hammond, S. A.; Yang, C.; Taho, F.; Bergman, L.; Houston, S.; Warren, "
        "R. L.; Wong, T.; Hoang, L. M. N.; et al. AMPlify: Attentive Deep Learning Model for Discovery "
        "of Novel Antimicrobial Peptides Effective against WHO Priority Pathogens. BMC Genomics 2022, "
        "23, 77.",
        "DOI: 10.1186/s12864-022-08310-4",
    ),
    (
        "Luna-Aragão, M. A.; da Silva, R. L.; Bezerra Neto, J. P.; dos Santos-Silva, C. A.; da Silva "
        "Santos, D. E.; Benko-Iseppon, A. M. AMPidentifier: A Cross-Platform Ensemble Toolkit for "
        "Antimicrobial Peptide Prediction; Software (INPI Reg. BR 51 2025 005859-4), 2025.",
        "URL: https://github.com/madsondeluna/AMPidentifier",
    ),
    (
        "Lawrence, T. J.; Carper, D. L.; Spangler, M. K.; Carrell, A. A.; Rush, T. A.; Minter, S. J.; "
        "Weston, D. J.; Labbé, J. L. amPEPpy 1.0: A Portable and Accurate Antimicrobial Peptide "
        "Prediction Tool. Bioinformatics 2021, 37 (14), 2058–2060.",
        "DOI: 10.1093/bioinformatics/btaa917",
    ),
]


def add_revision_summary(doc: docx.Document) -> None:
    """
    Prepends the point-by-point record of what changed since the reviewed draft.

    Written as its own front section rather than as Word tracked changes: the revisions here are
    rewritten passages and recomputed numbers, not word-level edits, so an insert/delete diff
    would be unreadable where it matters most. A reviewer wants to know which claim moved and
    why, which is what this table states.
    """
    heading = doc.add_paragraph()
    run = heading.add_run("REVISION SUMMARY — tracked corrections")
    run.bold = True
    run.font.size = Pt(15)
    run.font.color.rgb = NAVY
    heading.paragraph_format.space_after = Pt(4)

    add_body_p(doc, [
        ("This build records every correction applied to the reviewed draft. Each row names the "
         "section, the change, and the review finding it answers. The manuscript text that "
         "follows is identical to ", ""),
        ("manuscript_jcim.docx", "c"),
        ("; only this summary is added, so the two files cannot drift.", ""),
    ])

    tbl = doc.add_table(rows=1 + len(REVISIONS), cols=3)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_booktabs_borders(tbl)
    for col_i, header in enumerate(("Section", "Correction", "Reason")):
        cell = tbl.rows[0].cells[col_i]
        set_cell_shading(cell, "0F2C59")
        set_cell_margins(cell)
        run = cell.paragraphs[0].add_run(header)
        run.bold = True
        run.font.size = Pt(8.5)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    for row_i, (sec, change, reason) in enumerate(REVISIONS, start=1):
        for col_i, value in enumerate((sec, change, reason)):
            cell = tbl.rows[row_i].cells[col_i]
            if row_i % 2 == 1:
                set_cell_shading(cell, "F8FAFC")
            set_cell_margins(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            para = cell.paragraphs[0]
            para.paragraph_format.space_before = Pt(0)
            para.paragraph_format.space_after = Pt(0)
            run = para.add_run(value)
            run.font.size = Pt(8.0)
            run.bold = (col_i == 0)

    from docx.enum.text import WD_BREAK

    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def write_revisions_markdown() -> Path:
    """
    Writes the revision registry as Markdown next to the manuscript.

    The same list also drives the table at the front of the tracked-corrections .docx. It is
    emitted here as plain text as well so the record can be read, searched and diffed in git
    without opening Word or this script -- a tracked correction nobody can find is not tracked.
    """
    lines = [
        "# Revision summary — tracked corrections",
        "",
        "Every correction applied to the reviewed draft of the JCIM manuscript.",
        "",
        "Generated by `paper/build_jcim_docx.py` from its `REVISIONS` registry, which also "
        "produces the summary table at the front of `manuscript__corrected.docx`. The two cannot "
        "disagree: edit the registry, rebuild, and both update.",
        "",
        f"**{len(REVISIONS)} corrections.**",
        "",
    ]
    for i, (section, change, reason) in enumerate(REVISIONS, start=1):
        lines += [
            f"## {i}. {section}",
            "",
            f"**Changed.** {change}",
            "",
            f"**Why.** {reason}",
            "",
        ]
    path = PAPER_DIR / "REVISIONS.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {path} ({len(REVISIONS)} corrections)")
    return path


def build_docx(corrected: bool = False) -> Path:
    """
    :param corrected: Also prepend the revision summary and write
        ``manuscript__corrected.docx`` instead of the clean manuscript.
    """
    doc = docx.Document()

    # Standard US Letter page setup with 1-inch margins (ACS JCIM manuscript format)
    for section in doc.sections:
        section.page_width = Inches(8.5)
        section.page_height = Inches(11.0)
        section.top_margin = Inches(0.95)
        section.bottom_margin = Inches(0.95)
        section.left_margin = Inches(0.95)
        section.right_margin = Inches(0.95)

    # Default font
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)

    if corrected:
        add_revision_summary(doc)

    # Header / Manuscript Type tag
    p_tag = doc.add_paragraph()
    p_tag.paragraph_format.space_after = Pt(4)
    r_tag = p_tag.add_run("ARTICLE — Submitted to Journal of Chemical Information and Modeling (ACS)")
    r_tag.bold = True
    r_tag.font.size = Pt(9.5)
    r_tag.font.color.rgb = MUTED

    # Title
    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(4)
    p_title.paragraph_format.space_after = Pt(8)
    r_title = p_title.add_run(
        "sAMPle: A Sequence-Cluster-Aware Cheminformatics Knowledgebase, Shortcut-Learning Audit, "
        "and Uncertainty-Quantified Modeling Platform for Bioactive Peptides"
    )
    r_title.bold = True
    r_title.font.size = Pt(16)
    r_title.font.color.rgb = NAVY

    # Authors
    p_auth = doc.add_paragraph()
    p_auth.paragraph_format.space_after = Pt(4)
    add_rich_runs(p_auth, [
        ("Daniela Peres Martinez", ""), ("1", "s"),
        (", Isabel Ladeira Pereira", ""), ("1", "s"),
        (", Rafaella Sinnott Dias", ""), ("1", "s"),
        (", Luiza Perez Casagrande", ""), ("1", "s"),
        (", Gratchela Rodrigues Dutra", ""), ("1", "s"),
        (", João Pedro Gomes Greco", ""), ("1", "s"),
        (", Déborah Trota Farias de Albernaz", ""), ("1", "s"),
        (", Ana Lucia Chaves", ""), ("2", "s"),
        (", Odir Antônio Dellagostin", ""), ("1", "s"),
        (", Daiane Drawanz Hartwig", ""), ("3", "s"),
        (", Tiago Veiras Collares", ""), ("1", "s"),
        (", Luciano da Silva Pinto", ""), ("1", "s"),
        (", and Frederico Schmitt Kremer", ""), ("1,*", "s"),
    ])

    # Affiliations
    affils = [
        ("1", "Centro de Desenvolvimento Tecnológico (CDTec), Universidade Federal de Pelotas (UFPel), Capão do Leão, RS, Brazil"),
        ("2", "Centro de Ciências Químicas, Farmacêuticas e de Alimentos (CCQFA), Universidade Federal de Pelotas (UFPel), Capão do Leão, RS, Brazil"),
        ("3", "Instituto de Biologia (IB), Universidade Federal de Pelotas (UFPel), Capão do Leão, RS, Brazil"),
        ("*", "Corresponding author: fred.s.kremer@hotmail.com"),
    ]
    for sup, text in affils:
        p_af = doc.add_paragraph()
        p_af.paragraph_format.space_before = Pt(0)
        p_af.paragraph_format.space_after = Pt(1.5)
        r_s = p_af.add_run(sup)
        r_s.font.superscript = True
        r_s.font.size = Pt(9.5)
        r_t = p_af.add_run(" " + text)
        r_t.italic = (sup != "*")
        r_t.font.size = Pt(9.5)
        r_t.font.color.rgb = MUTED

    # Abstract
    add_heading_1(doc, "Abstract")
    add_body_p(doc, [
        ("Retrospective benchmarks for antimicrobial peptide (AMP) discovery routinely report "
         "near-perfect discrimination that does not survive contact with deployment. We argue "
         "that this is not one problem but four separable and individually measurable ones, and "
         "we quantify each on a single harmonized corpus. First, protein language models separate "
         "real peptides from composition-matched shuffled decoys at ROC-AUC 0.9999 \u2014 "
         "consistent with recognition of the decoy generator rather than of antimicrobial "
         "chemistry \u2014 so any benchmark built on shuffled negatives measures the generator. "
         "Second, partitioning that is not cluster-disjoint leaves homologues on both sides of a "
         "split. Third, classifiers tuned on a balanced training objective collapse at deployment "
         "prevalence: across 23 pathogen-specific models, ranking performance stayed high "
         "(ROC-AUC 0.873\u20130.975) while calibrated precision fell to 0.019\u20130.477, and we "
         "withdrew all 23 from service rather than ship them. Fourth, converting mass "
         "concentrations to molar potency injects molecular weight into the response; measured on "
         "the same observations before and after conversion, it inflates the apparent "
         "molecular-weight correlation from \u03c1 = +0.200 to +0.438. Controlling all four, an "
         "XGBoost classifier reaches ROC-AUC 0.933 at a 13.0% benchmark positive fraction, the "
         "most precise of five tools compared (0.629) but the least sensitive (recall 0.619), and "
         "a split-conformal ESM-2 kNN predicts potency to 0.331\u20130.425 log10 units where "
         "direct regression fails outright. The corpus these results rest on \u2014 55,879 "
         "curated peptides, 225,858 measurements, structures, embeddings and matched negatives "
         "\u2014 is released openly so the diagnoses can be reproduced and the safeguards reused. "
         "All validation reported here is retrospective; no prospective experimental validation "
         "is presented.", ""),
    ])

    p_kw = doc.add_paragraph()
    p_kw.paragraph_format.space_before = Pt(2)
    p_kw.paragraph_format.space_after = Pt(8)
    add_rich_runs(p_kw, [
        ("Keywords: ", "b"),
        ("antimicrobial peptides; cheminformatics; QSAR; shortcut learning; homology-aware validation; "
         "conformal prediction; uncertainty quantification; protein language models; automated biocuration", "i"),
    ])

    # =========================================================================
    # 1. INTRODUCTION
    # =========================================================================
    add_heading_1(doc, "1. Introduction")
    add_body_p(doc, [
        ("Antimicrobial resistance (AMR) is among the most urgent threats to global health, implicated "
         "in an estimated 4.95 million deaths associated with bacterial AMR in 2019.", ""), ("1", "s"),
        (" As conventional small-molecule antibiotics lose clinical efficacy against multi-drug-resistant "
         "(MDR) pathogens, naturally occurring and rationally engineered antimicrobial peptides (AMPs) "
         "offer privileged chemical scaffolds.", ""), ("2,3", "s"),
        (" By disrupting microbial membranes through electrostatic and amphipathic interactions or engaging "
         "conserved intracellular targets, host-defense peptides have been argued to impose higher "
         "evolutionary barriers to resistance than single-site small-molecule inhibitors, although "
         "resistance to AMPs does arise and the barrier depends on the peptide, the organism and the "
         "mechanism involved.", ""), ("4,5", "s"),
    ])
    add_body_p(doc, [
        ("Despite rapid growth in peptide medicinal chemistry and deep-learning-guided molecular design, "
         "quantitative structure-activity relationship (QSAR) modeling for AMPs suffers from three "
         "interlocking data and methodological pathologies. First, experimental bioactivities remain "
         "fragmented across static, periodically updated repositories—including APD3,", ""), ("6", "s"),
        (" DRAMP 5.0,", ""), ("7", "s"), (" DBAASP v3,", ""), ("8", "s"), (" dbAMP 3.0,", ""), ("9", "s"),
        (" and CAMPR4", ""), ("10", "s"),
        ("—which rely largely on manual curation that cannot keep pace with over 1,200 newly published "
         "peptides annually in peak years (Figure 1), while patent disclosures carrying rich experimental "
         "assays remain poorly standardized. Second, mixing heterogeneous units (such as μg/mL and μM) "
         "or converting mass concentrations to molar potency introduces severe mathematical confounding "
         "in downstream SAR analysis. Third, contemporary peptide ML benchmarks routinely report "
         "near-perfect discrimination (ROC-AUC > 0.95) on random sequence splits or against shuffled "
         "synthetic decoys.", ""),
    ])
    add_body_p(doc, [
        ("Here, we introduce ", ""), ("sAMPle", "b"),
        (" (https://sample-database.com.br), a cheminformatics and peptide-informatics modeling platform "
         "designed to diagnose and resolve these failure modes simultaneously. Rather than operating as a "
         "passive aggregator or an unconstrained generative-LLM extractor, sAMPle couples deterministic "
         "candidate discovery (Aho–Corasick automata, syntactic regex parsers, Docling TableFormer, and "
         "source-grounded LangExtract) with bounded, schema-enforced LLM claim verification and an "
         "evidence-first human curation interface. Beyond unifying 55,879 curated bioactive peptides, "
         "225,858 bioactivity records, 55,874 MMFF94-minimized 3D SDF conformers, 48,664 AlphaFold2/"
         "ColabFold structures, and 320-dimensional ESM-2 embeddings,", ""), ("15–17", "s"),
        (" we make one argument, in four measurements. Each names a way retrospective AMP "
         "benchmarks overstate what a model will do at deployment, and each is quantified here "
         "rather than asserted: (i) the negatives can be the signal \u2014 protein language "
         "models separate shuffled decoys from real peptides at ROC-AUC 0.9999, consistent with "
         "recognition of the generator rather than of antimicrobial chemistry; (ii) the split "
         "can leak \u2014 partitioning that is not cluster-disjoint leaves homologues on both "
         "sides, so we partition at 40% CD-HIT identity throughout and report what that costs; "
         "(iii) the operating point can be wrong \u2014 a balanced training objective produces "
         "classifiers that rank well and decide badly at natural prevalence, which we diagnose "
         "across 23 pathogen-specific models and act on by withdrawing all 23; and (iv) the "
         "response variable can be contaminated \u2014 converting mass concentrations to molar "
         "potency writes molecular weight into the very quantity a structure-activity analysis "
         "is correlating against. The resource exists to make these measurable: a corpus large "
         "and harmonized enough that each failure mode can be isolated, and open enough that the "
         "measurements can be repeated. What survives the four controls \u2014 a precise but "
         "insensitive classifier, and a conformal ESM-2 kNN that predicts potency where direct "
         "regression fails \u2014 is reported with its limits rather than its best numbers.", ""),
    ])

    # =========================================================================
    # 2. MATERIALS AND METHODS
    # =========================================================================
    add_heading_1(doc, "2. Materials and Methods")

    add_heading_2(doc, "2.1 Literature Acquisition, Patent Harvesting, and Hybrid Deterministic–LLM Curation")
    add_body_p(doc, [
        ("Primary scientific literature is harvested programmatically from PubMed/MEDLINE and Scopus using "
         "structured boolean queries pairing bioactivity classes (antimicrobial, anticancer, antifungal, "
         "antiviral) with peptide and quantitative assay terms (MIC, IC50, MBC, EC50, Ki). Patent "
         "specifications are acquired from Google Patents and major patent offices (USPTO, EPO, WIPO) "
         "under therapeutic-peptide IPC codes (A61K38/00, C07K7/00, C07K14/00).", ""),
    ])
    add_body_p(doc, [
        ("Because unconstrained LLMs exhibit high hallucination rates in biomedical extraction—fabricating "
         "sequences, transcribing erroneous values, or misassigning units", ""), ("12", "s"),
        ("—sAMPle enforces an \"NLP-first, LLM-verified, human last-word\" architecture. Candidate sequences "
         "(5–100 IUPAC residues) and assay expressions are first discovered deterministically via "
         "Aho–Corasick matching and regex parsers, augmented by Docling TableFormer (with Tesseract OCR "
         "fallback) for 2D PDF tables and LangExtract (local Ollama backend) for character-offset-grounded "
         "record extraction. Candidate pairs are then adjudicated locally via Ollama using ", ""),
        ("gemma4:latest", "c"), (" paired with ", ""), ("qwen2.5-coder:1.5b", "c"),
        (" for relevance triage under strictly deterministic decoding (temperature τ = 0.0, top-k = 1, "
         "top-p = 1.0, seed = 0, repeat penalty = 1.0, context window 4,096 escalating to 8,192 tokens, "
         "reasoning traces disabled). Grammar-constrained JSON-Schema decoding and Pydantic validation "
         "rejected 21.4% of raw candidates prior to staging. An earlier natural-language-inference "
         "entailment gate was evaluated and abandoned because it rejected essentially every correct "
         "extraction (Supplementary Note S1). Surviving extractions must satisfy external "
         "biological authorities: NCBI Taxonomy for target organisms, a closed 29-term controlled vocabulary "
         "for units, and a 38-term ontology for assay metrics.", ""),
    ])
    add_body_p(doc, [
        ("To quantify pipeline reliability honestly rather than asserting unverified global accuracy, we "
         "audited 147 stratified primary PDFs (119 peer-reviewed articles, 28 patents) directly against "
         "source documents (using ", ""), ("gemini-3.1-pro-preview", "c"),
        ("; 4 additional PDFs hit API quota and were unscored). At the document level, 64/147 (43.5%) were "
         "judged accurate, 1 (0.7%) had minor errors, 80 (54.4%) carried major errors, and 2 (1.4%) were "
         "unreadable scans. Across 127 audited peptide records, 55 (43.3%) were confirmed true extractions "
         "and 72 (56.7%) were false positives, alongside 252 missed peptides (132 inside dense tables or "
         "figures) and 298 field-level defects (empty values [76], secondary review citations [62], numeric "
         "mismatches [62], organism/strain errors [27], sequence errors [24]). sAMPle addresses these "
         "defects in three tiers: (1) deterministic unit-coherence rules resolve 3,536 corpus defects "
         "(1,423 incompatible metric–unit pairs, 1,163 U+FFFD decoding artifacts, 882 unbounded ranges, "
         "68 prose activity types) prior to any LLM call; (2) conservative per-field review (", ""),
        ("sample.field_review", "c"),
        (") achieves 75% recall on known-bad ", ""), ("activity_unit", "c"),
        (" defects at 5% false-alarm rate (60% abstention as ", ""), ("unsure", "c"),
        (") and 35% recall on ", ""), ("activity_type", "c"),
        (" defects at 20% false-alarm rate (72% ", ""), ("unsure", "c"),
        ("); and (3) remaining ambiguities escalate to an evidence-first human curation portal covering "
         "only the 5,135 mined peptides and their 79,860 activities (never overwriting the 50,744 imported "
         "repository peptides). The curation interface renders the extraction JSON beside the source PDF "
         "and an automated passage crop (~85% localization success on text-layer PDFs), writes edits to an "
         "append-only staged database that survives pipeline rebuilds, and stamps per-record curator "
         "verification marks directly onto public records.", ""),
    ])
    add_body_p(doc, [
        ("Three statements about the residual state of the mined records are necessary, because "
         "the audit above is the strongest claim this work can make about extraction quality and "
         "it is a PRE-mitigation measurement. First, the 147-document audit was performed on raw "
         "extractions, before tiers 1 and 2; the error rate remaining after those tiers has not "
         "been re-measured, because doing so requires a second human-referenced audit of the "
         "corrected records, which this work does not report. The deterministic rules of tier 1 "
         "are exact and their effect is countable (3,536 defects resolved), but the conservative "
         "per-field review of tier 2 abstains on most records by design, so neither tier licenses "
         "an inference about what fraction of the remaining records is correct. Second, tier 3 is "
         "a deployed interface, not completed work: at the v1.0.0 release, zero records carry a "
         "curator verification mark, and the curation and override tables are empty. Third, and "
         "consequently, the mined records enter the modeling and SAR cohorts unverified \u2014 "
         "there is no verified-only filter on the training sets of Section 2.3, on the kNN "
         "reference index of Section 2.4, or on the target cohorts of Section 3.6, and the release "
         "ships no verified-only subset. Readers should treat the 5,135 mined peptides and their "
         "79,860 activities as automatically extracted data of unmeasured residual accuracy, and "
         "the 50,744 imported repository peptides \u2014 which the pipeline never overwrites \u2014 "
         "as carrying the provenance of their source databases instead. Supplying a verified-only "
         "view, and re-auditing after mitigation, are the two things most needed before these "
         "records should carry the weight a curated database implies. A sensitivity analysis "
         "restricted to manually verified records is for the same reason not available: there are "
         "none to restrict to. The nearest feasible control substitutes provenance for "
         "verification \u2014 recomputing a result on the 50,744 precursor-repository peptides "
         "alone, which carry their source databases\u2019 own curation rather than this "
         "pipeline\u2019s \u2014 and is reported for the target SAR profiles in Section 3.6. One qualification belongs "
         "with that statement: the novelty adjudication of Section 3.1 is a separate, offline "
         "pass over the 1,699 string-absent candidates, checked against primary text before "
         "release, and the 264 it could not resolve are excluded from the training sets. It is "
         "not the web portal, whose tables initialize empty at v1.0.0; the remaining 3,436 mined "
         "peptides that also appear in a precursor repository enter without either form of "
         "verification.", ""),
    ])

    add_heading_2(doc, "2.2 Multi-Repository Harmonization, Molecular Descriptors, and 3D Structure Generation")
    add_body_p(doc, [
        ("Newly mined records were consolidated with six precursor repositories (additional anticancer "
         "repositories were assessed and excluded; Supplementary Note S5): dbAMP 3.0 (32,958 peptides),", ""),
        ("9", "s"), (" DRAMP 5.0 (31,255),", ""), ("7", "s"), (" DBAASP v3 (16,754),", ""), ("8", "s"),
        (" CAMPR4 (16,136),", ""), ("10", "s"), (" AntiCP 2.0 (4,709),", ""), ("11", "s"),
        (" and APD3 (3,306).", ""), ("6", "s"),
        (" Sequences were canonicalized to uppercase IUPAC single-letter codes and deduplicated into "
         "stable identifiers (", ""), ("SAMPLE0000000001", "c"), ("–", ""), ("SAMPLE0000055879", "c"),
        (") preserving multi-database provenance, NCBI TaxID target normalization, and Cellosaurus", ""),
        ("13", "s"), (" cell-line standardization. Canonicalization and identifier assignment "
         "are specified in Supplementary Method M1, and the molar conversion factors and the "
         "metric-unit coherence vocabulary in Supplementary Method M2.", ""),
    ])
    add_body_p(doc, [
        ("Each peptide is enriched across four cheminformatics layers: (1) physicochemical descriptors "
         "(pI, Henderson–Hasselbalch net charge at pH 7.4 corrected for C-terminal amidation, Boman index, "
         "instability index, aliphatic index, Kyte–Doolittle GRAVY, and Eisenberg α-helical [100°] and "
         "β-sheet [160°] hydrophobic moments) via ", ""), ("peptides.py", "c"), ("14", "s"),
        (" and Biopython ", ""), ("ProtParam", "c"), ("25", "s"),
        (", plus molecular weight, logP, hydrogen-bond donors/acceptors, and TPSA via RDKit", ""),
        ("26", "s"), (" from sequence-derived SMILES graphs; (2) 320-dimensional mean-pooled ESM-2 "
         "contextual embeddings (", ""), ("esm2_t6_8M_UR50D", "c"), (", selected over ProtBERT and "
         "hand-crafted representations in a controlled comparison; Supplementary Note S2)", ""), ("15", "s"),
        ("; (3) energy-minimized 3D stereochemical conformers (RDKit ETKDG + MMFF94 force field, MDL SDF "
         "format) across 55,874 peptides (99.99% coverage); and (4) AlphaFold2/ColabFold", ""),
        ("16,17", "s"),
        (" macromolecular 3D coordinates with per-residue pLDDT confidence scores in the B-factor column "
         "for all 48,664 peptides within the solvable folding regime (16 ≤ length ≤ 400; 87.1% of the "
         "corpus), as shorter oligopeptides (<16 aa) yield unphysical extended AlphaFold2 chains with "
         "median pLDDT < 35. All 55,879 JSON records, 48,664 PDBs, and 55,874 SDFs are packaged into a "
         "synchronized 584.13 MB archive (", ""), ("sample_records_json_pdb_sdf.zip", "c"),
        (") within Zenodo release v1.0.0 (105,044 files; 12.53 GB uncompressed, 7.20 GB compressed, with "
         "MANIFEST.json and SHA-256 verification; retired models are excluded from the published "
         "archive). Embedding, conformer-generation and projection parameters are listed in "
         "Supplementary Method M8.", ""),
    ])

    add_heading_2(doc, "2.3 Negative-Class Construction, 40% CD-HIT Cluster Isolation, and AutoML Modeling")
    add_body_p(doc, [
        ("To eliminate confounding decoy shortcuts, sAMPle pairs a balanced 1:1:1 tripartite synthetic "
         "decoy pool (55,066 sequences) with a three-band experimental potency stratum:", ""),
    ])
    add_bullet(doc, "Composition-matched shuffled sequences (17,922; 32.5%): ",
               "Random permutations of active peptides preserving length, single-residue composition, and molecular weight.")
    add_bullet(doc, "Filtered Swiss-Prot putative negatives (18,593; 33.8%): ",
               "Reviewed Swiss-Prot protein fragments carrying no antimicrobial, toxin, defense or cytolytic annotation, length-matched to active AMPs. Absence of annotation is not evidence of experimentally demonstrated inactivity, so these are treated throughout as putative negatives rather than measured inactives.")
    add_bullet(doc, "Physicochemically matched putative negatives (18,551; 33.7%): ",
               "Swiss-Prot fragments selected (not engineered) to match AMP physicochemistry: net charge ≥ +2 at pH 7.4 over Lys and Arg only, hydrophobic fraction ≥ 0.30 over AVILMFWYC, and pairwise identity < 70% to all known actives. Matching on charge and hydrophobicity removes the easiest shortcut; it does not by itself establish that these are hard negatives in any broader sense.")
    add_bullet(doc, "Three-band experimental potency stratum: ",
               "Every (peptide, target, assay) median is classified as high-potency positive (≤ 10 μM), intermediate (> 10 and ≤ 100 μM, withheld from binary classification rather than assigned to either class), or low-potency (> 100 μM, grouped with the decoys). Withholding the intermediate band removes 67,158 of 93,124 pairs that a single 5 μM cutoff would have labelled inactive. These are operational modeling thresholds, not clinical susceptibility breakpoints, and \u201clow-potency\u201d is not a claim of measured inactivity. On the general antibacterial task 66,675 labelled peptides remain (9,239 high-potency positives; 13.9% positive fraction), from which the cluster-disjoint holdout below is drawn.")

    add_body_p(doc, [
        ("All peptides are clustered with CD-HIT", ""), ("18", "s"),
        (" at 40% sequence identity (c = 0.40) and partitioned via ", ""),
        ("StratifiedGroupKFold", "c"),
        (" so that no CD-HIT cluster is split across train and test. Because CD-HIT assigns members "
         "to a representative rather than enforcing all-against-all identity, this yields "
         "cluster-disjoint partitions; it does not by itself guarantee that every cross-partition pair "
         "falls below 40% identity, and no independent all-against-all alignment audit of the split is "
         "reported here. Clustering parameters (executable, word size, length cutoffs) are given in "
         "Supplementary Method M5. Served classifiers are "
         "trained with XGBoost", ""), ("22", "s"), (" optimized by FLAML", ""), ("23", "s"),
        (" over a fixed 586-feature chemical/sequence descriptor vector (400 dipeptide composition [DPC], "
         "147 Composition–Transition–Distribution [CTD], and 39 physicochemical/composition descriptors); "
         "ESM-2 embeddings are deliberately excluded from served supervised classifiers because of the "
         "shuffled-decoy shortcut documented in Section 3.3. On training splits only, Tomek-link cleaning "
         "(touching ≤ 0.32% of rows), 10:1 majority undersampling, and post-resampling ", ""),
        ("scale_pos_weight", "c"),
        (" were applied; holdouts are never resampled. Statistical publication gates require held-out "
         "ROC-AUC ≥ 0.75 (100-resample bootstrap lower bound ≥ 0.65), 20-repeat y-randomization mean "
         "ROC-AUC ≤ 0.60, and p ≤ 0.05 (Welch's t-test or Kruskal–Wallis); regressions require R² ≥ 0.30. "
         "Decoy acceptance thresholds, CD-HIT word-size and minimum-length settings, and the "
         "full resampling and gate configuration are given in Supplementary Methods M4, M5 and M6. "
         "Unsupervised anomaly detection uses an Isolation Forest", ""), ("24", "s"),
        (" (contamination='auto') across all 110,945 records on 361 joint features (13 descriptors, 28 "
         "composition spectra, 320 ESM-2 dimensions).", ""),
    ])

    add_heading_2(doc, "2.4 Multi-Peptide Annotation and Uncertainty-Gated Conformal ESM-2 kNN Prediction")
    add_body_p(doc, [
        ("To enable rapid multi-modal annotation of up to 50 query peptides per request, sAMPle integrates "
         "physicochemical profiling, batched Pfam-A domain scans (", ""), ("hmmsearch --cut_ga", "c"),
        (")", ""), ("19,20", "s"), (" and sAMPle derived family HMM scans (", ""), ("hmmscan", "c"),
        (") with an exact cosine k-nearest-neighbor (k = 15) predictor over L2-normalized 320-dimensional "
         "ESM-2 embeddings of all 55,879 curated non-decoy peptides (", ""), ("sample.knn_predictor", "c"),
        ("). Neighbor weights decay exponentially with cosine distance, w_i = exp(-(1 - s_i)/τ) (τ = 0.05, "
         "in-domain floor s_i ≥ 0.70), paired with explicit epistemic and aleatoric uncertainty metrics: "
         "Kish's effective sample size N_eff = (Σ w_i)² / Σ w_i², weighted neighbor similarity s̄ (epistemic "
         "uncertainty 1 - s̄), Wilson 95% lower confidence bounds (LCB95) parameterized by N_eff for binary "
         "functional classes and biological targets, and local weighted dispersion σ̂(q) = sqrt(Σ w_i (y_i - "
         "ŷ)² / Σ w_i + σ_floor²) (σ_floor = 0.15) with split-conformalized 90% prediction intervals "
         "[ŷ - q_0.90 σ̂(q), ŷ + q_0.90 σ̂(q)] for quantitative potency (-log10[M]).", ""),
    ])
    add_body_p(doc, [
        ("Validation used strict 5-fold ", ""), ("GroupKFold", "c"),
        (" across 12,301 40% CD-HIT clusters so no neighbor sharing > 40% sequence identity with a test "
         "peptide ever enters the reference index. High-trust selective gates (τ_p, τ_lcb, τ_s, τ_n) and "
         "conformal quantiles q_0.90 were calibrated strictly out-of-fold and evaluated with 400-resample "
         "bootstrap 95% CIs, 20-repeat y-randomization null tests, ECE, Brier scores, risk–coverage curves, "
         "and error–uncertainty Spearman correlations. Endpoints failing ≥ 0.80 out-of-fold high-trust "
         "precision (binary) or Spearman ρ ≥ 0.45 and MAE ≤ 0.55 log10 units (potency) are disabled in "
         "production, and low-support queries explicitly abstain. Neighbourhood, weighting and "
         "conformal-calibration settings are listed in Supplementary Method M7.", ""),
    ])

    add_heading_2(doc, "2.5 Served Analysis and Design Modules: Annotation, Proteolytic "
                       "Stability, Heterologous Expression, and Offline Deployment")
    add_body_p(doc, [
        ("A prediction is only actionable if the peptide can be characterized, survives in a "
         "physiological matrix, and can actually be produced, so sAMPle exposes the methods above "
         "through four modules that carry a bare sequence from annotation to a testable "
         "construct.", ""),
    ])
    add_body_p(doc, [
        ("Multi-peptide annotation.", "b"), (" The Peptide Annotation Suite (", ""),
        ("/annotate", "c"), (" and ", ""), ("POST /api/v1/annotate/batch", "c"),
        (") is the entry point for sequences that are not yet in the corpus. It accepts up to 50 "
         "peptides per request as multi-FASTA or plain lines and returns, for each, the "
         "physicochemical descriptor panel of Section 2.2, batched Pfam-A domain assignments "
         "(", ""), ("hmmsearch --cut_ga", "c"), (") and sAMPle-derived family HMM hits (", ""),
        ("hmmscan", "c"), ("), and the distance-weighted, uncertainty-gated conformal ESM-2 kNN "
         "predictions of Section 2.4 — functional classes, canonical target organisms, and "
         "quantitative potencies with 90% conformal prediction intervals. The module is "
         "deliberately conservative: only endpoints that cleared the out-of-fold serving floor "
         "are offered at all, and within those, a query whose weighted neighbor similarity or "
         "effective sample size falls below the calibrated high-trust gate abstains explicitly "
         "rather than returning a low-confidence number. An abstention is reported as such, so "
         "the suite never converts sparse local evidence into a confident-looking annotation.", ""),
    ])
    add_body_p(doc, [
        ("Proteolytic stability and ADMET.", "b"),
        (" The ", ""), ("/admet", "c"), (" module embeds ", ""), ("sample-cleaver", "c"),
        (" v3.0 (https://github.com/omixlab/sample-cleaver), a support-vector regressor with an "
         "RBF kernel trained on PepLife half-lives that predicts log10 t1/2 across seven "
         "physiological environments, and maps cleavage liabilities with ExPASy PeptideCutter "
         "and MEROPS protease models, behind an applicability-domain check implemented after "
         "the OECD guidance (an implementation of those principles, not a certification "
         "against them). It is an auxiliary platform feature rather than a contribution of "
         "this work, so its own validation statistics are reported in Supplementary Note S8 "
         "rather than here; no result in this manuscript depends on them. An out-of-domain "
         "peptide is flagged rather than silently scored. Batches of up to 50 peptides are "
         "accepted, results are memoized by canonical SHA-256 checksum, and "
         "the module degrades gracefully to a sequence-only ADMET profile when the optional "
         "dependency is absent.", ""),
    ])
    add_body_p(doc, [
        ("Heterologous expression design.", "b"),
        (" The Expression Wizard (", ""), ("/express", "c"),
        (") turns a peptide into a proposed synthetic-gene construct — a computational design, not a "
         "demonstrated expression outcome; no construct reported here has been expressed. The residue "
         "sequence is "
         "reverse-translated under the codon-usage table of the selected host (", ""),
        ("Escherichia coli", "i"), (", ", ""), ("Saccharomyces cerevisiae", "i"), (", ", ""),
        ("Komagataella phaffii", "i"), (" or human), wrapped in an N-terminal His6 purification "
         "tag and a cleavable SUMO or TEV linker with an optional MBP, GST or thioredoxin "
         "solubility carrier, and cleared of user-selected restriction sites by synonymous "
         "recoding. Because a 10–40-residue peptide is both protease-labile and poorly soluble "
         "on its own, the carrier choice is constrained rather than free: SUMO is rejected in "
         "combination with an additional carrier, and the protease report states where the "
         "scissile bond falls and whether a proline at position P1' will block efficient "
         "cleavage. Expression risk is then read three ways: the Codon Adaptation Index "
         "(Sharp and Li relative adaptiveness, w = f / f_max) as the best-established "
         "sequence-only correlate of yield; the minimum free energy of the 5' window computed "
         "with ViennaRNA, which detects the start-codon hairpins that silently abolish "
         "translation initiation (falling back to a transparent GC and self-complementarity "
         "heuristic when ViennaRNA is unavailable); and, on explicit demand, MPEPE, a "
         "ten-model learned ensemble scoring the construct's own coding sequence. The module "
         "also scans the released peptide for SUMOylation consensus motifs in hosts that "
         "possess the machinery and reports its N-end-rule half-life, and it exports GenBank "
         "and FASTA for SnapGene or Benchling. GPU-bound ColabFold structure modeling is "
         "deliberately excluded to keep the module responsive on commodity hardware.", ""),
    ])
    add_body_p(doc, [
        ("Offline deployment.", "b"), (" Reviewers and users who cannot or will not send "
         "sequences to a web service run the same models locally through ", ""),
        ("sample-amp-pred", "c"), (" (https://github.com/omixlab/sample-amp-pred), a "
         "dependency-light command-line tool that bundles the served general antibacterial "
         "classifier as a 2.2 MB artifact. The per-organism potency regressors of Section 3.8 are "
         "deliberately not bundled, for the reason given there. No network access, API key "
         "or copy of the full sAMPle codebase is required. The tool reproduces sAMPle's "
         "586-feature computation bit-for-bit against the live inference path on the canonical linear "
         "hold-out sequences tested; that equivalence is asserted only for those inputs. Cyclization "
         "and disulfide corrections drawn from sAMPle's internal curation are not reproduced, so a "
         "modified peptide is scored as a linear chain and its score may differ from the server's; the "
         "CLI also carries the one supervised classifier only, not the kNN annotation pipeline and "
         "not the potency regressors. Rows carry the calibrated probability rather than only the "
         "thresholded label, and a sequence that cannot be scored still yields a row carrying the "
         "reason instead of being dropped.", ""),
    ])

    # =========================================================================
    # 3. RESULTS AND DISCUSSION
    # =========================================================================
    add_heading_1(doc, "3. Results and Discussion")

    add_heading_2(doc, "3.1 Corpus Composition, Chronological Growth, and Novelty Adjudication")
    add_body_p(doc, [
        ("The sAMPle v1.0.0 corpus comprises ", ""), ("110,945 records", "b"),
        (" (55,879 curated bioactive peptides and 55,066 matched decoys) spanning ", ""),
        ("225,858 distinct bioactivity measurements", "b"),
        (" across antibacterial, anticancer, antifungal, antiviral, and antiparasitic endpoints (Figure 1, "
         "Figure 2). Within the relational database (", ""), ("sample.db", "c"),
        (") and REST API, 100.0% referential integrity maps 204,370 canonical measurements to the 55,879 "
         "peptides \u2014 a property of the relational schema, not evidence of the biological correctness "
         "of the values it stores \u2014 while the unconstrained CSV preserves an additional 21,488 "
         "measurements for peptides with non-canonical residues or chemical modifications from DBAASP "
         "and DRAMP. Those modified entities are held separately from the canonical relational records "
         "precisely because sequence-level identity does not make them the same chemical entity.", ""),
    ])

    add_figure(
        doc,
        "14_literature_growth.png",
        1,
        "Chronological growth of bioactive peptide discovery (1990–2025).",
        "Annual volume of newly reported bioactive peptides entering scientific literature and patent "
        "disclosures, surging past 500 entries/year in 2005 and peaking at 1,238 newly reported peptides "
        "in 2018, illustrating why static manual biocuration lags behind primary publication output.",
        width_in=5.4,
    )
    add_figure(
        doc,
        "01_sequences_and_activities_per_group.png",
        2,
        "Distribution of curated peptides and bioactivity measurements across functional domains.",
        "Breakdown of sAMPle's 55,879 unique bioactive peptides and 225,858 bioactivity records across "
        "antibacterial, anticancer, antifungal, antiviral, and antiparasitic classes.",
        width_in=5.4,
    )
    add_figure(
        doc,
        "02_peptides_per_source_database.png",
        3,
        "Peptide contributions across integrated precursor repositories.",
        "Harmonized entry counts integrated from dbAMP 3.0 (32,958), DRAMP 5.0 (31,255), DBAASP v3 "
        "(16,754), CAMPR4 (16,136), AntiCP 2.0 (4,709), and APD3 (3,306).",
        width_in=5.4,
    )
    add_figure(
        doc,
        "15_database_overlap.png",
        4,
        "Cross-repository sequence redundancy and novelty across six precursor databases.",
        "UpSet intersection analysis of the top 15 overlap subsets across dbAMP, DRAMP, DBAASP, CAMPR4, "
        "AntiCP2, and APD3 (including 6,726 shared between dbAMP and DRAMP, 5,677 across CAMP/dbAMP/DBAASP, "
        "and 480 common to all six). Beyond these intersections, sAMPle recovers 830 adjudicated-novel "
        "peptides absent from all six repositories.",
        width_in=5.8,
    )

    add_body_p(doc, [
        ("Cross-repository UpSet analysis reveals substantial sequence overlap across legacy repositories "
         "(Figure 3, Figure 4). Crucially, novelty claims from automated mining are nested and must be "
         "adjudicated against primary text rather than raw string set-differences. Of 55,879 released "
         "peptides, ", ""), ("5,135", "b"),
        (" carry direct literature or patent citations harvested by sAMPle (5,027 literature-only, 82 "
         "patent-only, 26 both). Of these, 3,436 also appear in at least one precursor database, leaving "
         "1,699 string-absent entries. Graded verification against primary text resolves those 1,699 "
         "candidates into ", ""), ("830 adjudicated-novel peptides", "b"),
        (", 605 already-described peptides unindexed by legacy databases, and 264 unverifiable fragments "
         "or ambiguous variants (Supplementary Figure S8). \u201cAdjudicated-novel\u201d is used in an "
         "operational sense: absent from the specified snapshots of all six precursor repositories and "
         "supported by primary-source text on inspection. It denotes newly indexed rather than newly "
         "discovered peptides, since a sequence may have been described in a source none of these "
         "repositories indexes. The 264 unresolved candidates remain public as ordinary records, "
         "flagged as unverified, and are excluded from the training sets reported here. On this "
         "definition, naive set membership overstates novelty roughly twofold.", ""),
    ])

    add_heading_2(doc, "3.2 Pfam Superfamilies, Physicochemical Space, and Mechanistic Outliers")
    add_body_p(doc, [
        ("HMM profiling anchored 14,544 curated peptides (26.0%) to 646 distinct Pfam-A families (218 "
         "singletons, 428 multi-member; Figure 5), led by Defensin_beta_2 (PF13841; 746), Gamma-thionin "
         "(PF00304; 709), Thaumatin (PF00314; 706), FSAP signal propeptide (PF03032; 692), Antimicrobial_2 "
         "(PF08023; 578), Cyclotide (PF03784; 516), Defensin_beta (PF00711; 473), and Cathelicidin "
         "(PF00666; 193). The remaining non-Pfam peptides partition into 20,763 CD-HIT sequence clusters "
         "(38,064 peptides; 88.3% singletons, mean 1.83 peptides/cluster; the length-ratio constraint on "
         "near-identity clustering is derived in Supplementary Note S4) plus 3,271 unassigned singletons, "
         "indicating substantial sequence diversity in the long tail of the corpus, though these "
         "categories are assignment outcomes rather than independent families and the counts reconcile "
         "to 55,879 by construction (Supplementary Figures "
         "S1 and S2). Gene Ontology coverage, per-class amino-acid composition and source-organism "
         "distribution are reported in Supplementary Figures S3, S6 and S7.", ""),
    ])

    add_figure(
        doc,
        "04_top_pfam_families.png",
        5,
        "Most abundant Pfam-A protein families in sAMPle.",
        "Distribution of top curated Pfam families anchored across 14,544 active peptides via hmmsearch "
        "at gathering thresholds (--cut_ga), led by beta-defensins, gamma-thionins, thaumatins, and cyclotides.",
        width_in=5.4,
    )

    add_body_p(doc, [
        ("Across the curated active repertoire, peptides exhibit canonical amphipathic cationic profiles "
         "(Figure 6): median net charge at pH 7.4 is +2.61 (IQR 0.05 to +4.94), median pI 9.84 (IQR 7.55–"
         "11.65), median molecular weight 2,248.5 Da (IQR 1,478.9–3,782.8 Da), median logP −7.20, median "
         "Boman index 1.57, median aliphatic index 82.11, median instability index 37.21, and median "
         "Kyte–Doolittle GRAVY −0.27. Two-dimensional UMAP projection", ""), ("28", "s"),
        (" of joint 320-D ESM-2 embeddings and physicochemical descriptors achieves high neighborhood "
         "trustworthiness (0.926, k = 15, n = 3,000), separating defensin-like, cathelicidin-like, and "
         "synthetic peptide manifolds (Figure 7).", ""),
    ])

    add_figure(
        doc,
        "12_descriptor_boxplots.png",
        6,
        "Physicochemical descriptor distributions stratified by bioactivity class.",
        "Eight core molecular descriptors (net charge at pH 7.4, isoelectric point, molecular weight, "
        "RDKit logP, Boman index, aliphatic index, instability index, and Kyte–Doolittle hydrophobicity) "
        "across functional classes; vertical axes are clipped to Tukey fences (Q1 − 1.5 IQR to Q3 + 1.5 IQR) "
        "for visual comparability of medians.",
        width_in=5.8,
    )
    add_figure(
        doc,
        "13_umap.png",
        7,
        "UMAP chemical and sequence manifold of 55,879 curated bioactive peptides.",
        "2D projection of 320-dimensional ESM-2 embeddings and physicochemical descriptors colored by "
        "dominant biological activity class (neighborhood trustworthiness = 0.926).",
        width_in=5.8,
    )

    add_body_p(doc, [
        ("Unsupervised Isolation Forest screening flagged 6,224 sequences (5.6% of all 110,945 release "
         "records) as distributional outliers (anomaly score < 0). Flagged sequences are substantially more "
         "cationic (median net charge +4.99 vs +1.99; median pI 11.50 vs 9.70), more hydrophilic (median "
         "GRAVY −0.76 vs −0.26), and carry higher protein-binding potential (median Boman index 2.32 vs 1.59; "
         "all Mann–Whitney p < 10⁻¹⁵) at nearly identical length (median 19 vs 20 aa). Inspection confirms "
         "that these outliers correspond to poly-Lys/poly-Arg synthetic constructs, cell-penetrating "
         "peptides, and proline-rich non-lytic binders rather than curation noise; they are retained with "
         "an advisory applicability-domain flag.", ""),
    ])

    add_heading_2(doc, "3.3 Exposing Shortcut Learning Against Shuffled Decoys")
    add_body_p(doc, [
        ("A central cheminformatics finding of this study is quantifying shortcut learning in protein "
         "language models (Table 1). When trained to distinguish curated active AMPs from "
         "composition-matched shuffled decoys, physicochemical descriptors achieve ROC-AUC 0.6597 and "
         "amino-acid composition yields 0.5839. In stark contrast, 320-dimensional ESM-2 embeddings achieve "
         "an artifactual ROC-AUC of ", ""), ("0.9999", "b"),
        (" (PR-AUC 0.9995, Accuracy 0.9944, F1 0.9860). Random permutation destroys the higher-order "
         "residue-transition statistics that an evolutionary language model represents, so this result "
         "is consistent with the embeddings separating sequences by generator-associated artifacts "
         "rather than by antimicrobial pharmacophores. The experiment establishes separability, not "
         "the mechanism behind it: discriminating the generator is the most parsimonious reading, but "
         "parent-paired splits, explicit n-gram and language-model-likelihood baselines, and "
         "generator-held-out testing would be required to identify the cause, and are not reported "
         "here. "
         "Full metric panels with bootstrap intervals for every feature block and both tasks are reported "
         "in Supplementary Table S5. Consequently, high retrospective ROC-AUCs evaluated against "
         "shuffled negatives do not measure "
         "therapeutic generalization.", ""),
    ])

    add_table(
        doc,
        1,
        "Classification performance across feature blocks differentiating active peptides from "
        "composition-matched shuffled decoys, exposing severe generator shortcut learning in ESM-2.",
        ["Feature Representation", "ROC-AUC", "PR-AUC", "Accuracy", "F1-Score"],
        [
            ["Physicochemical Descriptors", "0.6597", "0.2708", "0.5733", "0.4135"],
            ["Amino Acid Composition", "0.5839", "0.2124", "0.4810", "0.3925"],
            ["Joint Descriptors + Composition", "0.6224", "0.2390", "0.5328", "0.4034"],
            ["ESM-2 Contextual Embeddings", "**0.9999**", "**0.9995**", "**0.9944**", "**0.9860**"],
        ],
    )

    add_heading_2(doc, "3.4 Cluster-Isolated Benchmarking, Stratified Ablation, and Prior-Shift Diagnosis")
    add_body_p(doc, [
        ("We benchmarked sAMPle's FLAML/XGBoost general antibacterial classifier (586 DPC+CTD+physicochemical "
         "features; no ESM-2 embeddings) against Macrel,", ""), ("29", "s"), (" AMPlify,", ""), ("30", "s"),
        (" AMPidentifier,", ""), ("31", "s"), (" and amPEPpy", ""), ("32", "s"),
        (" (AMPlify is used for benchmarking only, for the licensing reason given in Supplementary "
         "Note S3)", ""),
        (" on identical 40% CD-HIT held-out sequences parsed by all reference tools (n = 967 for Macrel/"
         "AMPlify/AMPidentifier: 126 actives, 841 negatives, 13.03% prevalence; n = 968 for amPEPpy) at "
         "the standard 0.50 operating threshold (Table 2, Figure 8). The cohort is reached in two "
         "steps and neither depends on how any tool scores: the cluster-disjoint holdout "
         "(N = 13,188) is first reduced to a reproducible random sample of at most 1,000 labelled "
         "peptides drawn with a fixed seed (sample.benchmark, BENCHMARK_SAMPLE_SIZE = 1000, "
         "BENCHMARK_SAMPLE_SEED = 0), because each reference tool has to be installed and run in "
         "its own environment over every sequence; of those 1,000, the 967 parsed by Macrel, "
         "AMPlify and AMPidentifier alike form the common cohort, with amPEPpy parsing one more "
         "(968). The 33 losses are each tool's own input rejections, not a selection on predicted "
         "activity, and the sampling is label-blind, so the 13.03% positive fraction of the cohort "
         "is an unbiased draw from the holdout rather than an enrichment. On the full cluster-disjoint "
         "holdout drawn from the 66,675 labelled peptides (N = 13,188, the same partition used for the "
         "stratified ablation below), "
         "sAMPle attains ROC-AUC 0.907 [0.902, 0.913]; on the n = 967 common benchmark cohort it attains "
         "ROC-AUC ", ""), ("0.933 [0.917, 0.952]", "b"), (" and PR-AUC ", ""), ("0.696 [0.614, 0.772]", "b"),
        (" (p = 2.10 × 10⁻²⁵ vs 20-repeat y-randomization null mean 0.530). While bootstrap 95% CIs on "
         "PR-AUC overlap among the top three methods, sAMPle is the most precise of the five at this "
         "threshold (Precision 0.629 vs 0.237–0.406; Specificity 0.945 vs 0.553–0.824; MCC 0.568 vs "
         "0.324–0.482; Brier score 95% CI [0.059, 0.077] vs [0.122, 0.301]), corresponding to a 1.5- to "
         "2.7-fold lower rate of false positives among predicted actives. This is bought at a real cost "
         "in sensitivity: recall is 0.619, the lowest of the five, against 0.802–0.960 for the reference "
         "tools, so sAMPle misses actives those tools recover. The comparison is also made at a single "
         "shared 0.50 cutoff rather than at each tool's own recommended operating point, and the "
         "benchmark cohort is retrospective, with no audit of overlap against the reference tools' own "
         "training data. The appropriate reading is therefore that sAMPle suits precision-limited "
         "triage, where the cost of synthesising a false positive dominates; whether that translates "
         "into reduced synthesis attrition is a prospective question this work does not test.", ""),
    ])
    add_body_p(doc, [
        ("A recency check addresses the related worry that the classifier succeeds only on older, "
         "densely represented families. Within the 2,192 cluster-disjoint holdout peptides "
         "carrying a dated literature citation, performance is stable across publication era: "
         "peptides first reported in 2024 or later (n = 174) are classified at precision 0.811 "
         "and recall 0.750, against 0.835 and 0.708 for those first reported in 2015 or earlier "
         "(n = 1,018), with the 2023-or-later subset (n = 246) between them at 0.824 and 0.763. "
         "Two caveats bound what this shows. It is a recency check, not a temporal split: the "
         "training partition also contains peptides first reported in those years, so the model "
         "is not blind to contemporaneous literature, and a genuine temporal validation would "
         "require retraining on pre-cutoff data. And the dated stratum is not a random sample of "
         "the holdout \u2014 carrying a literature citation is itself associated with being "
         "active, so it runs at 78% positive against the holdout\u2019s 13.4%, which is why "
         "precision and recall are compared within the stratum while ROC-AUC, which is sensitive "
         "to that difference in prevalence, is not compared across strata. What the comparison "
         "supports is narrow and worth stating anyway: on this corpus the classifier does not "
         "degrade on recently reported chemistry.", ""),
    ])

    add_table(
        doc,
        2,
        "Head-to-head benchmarking of sAMPle against external AMP predictors on identical 40% CD-HIT "
        "held-out sequences (n = 967; n = 968 for amPEPpy) at the 0.50 operating threshold under 13.0% "
        "benchmark positive fraction. Brackets denote 95% bootstrap CIs; Δ indicates sAMPle minus "
        "reference tool.",
        ["Metric", "sAMPle (FLAML)", "Macrel", "AMPlify", "AMPidentifier", "amPEPpy"],
        [
            ["ROC-AUC", "**0.933** [0.917, 0.952]", "0.887 [0.857, 0.913]", "0.907 [0.884, 0.930]", "0.881 [0.844, 0.904]", "0.836 [0.796, 0.872]"],
            ["Δ ROC-AUC", "—", "+0.046", "+0.026", "+0.052", "+0.096"],
            ["PR-AUC (AUPRC)", "**0.696** [0.614, 0.772]", "0.585 [0.500, 0.670]", "0.607 [0.514, 0.701]", "0.549 [0.459, 0.631]", "0.483 [0.384, 0.573]"],
            ["Δ PR-AUC", "—", "+0.110", "+0.089", "+0.146", "+0.211"],
            ["Accuracy", "**0.903** [0.887, 0.918]", "0.821 [0.794, 0.845]", "0.665 [0.634, 0.699]", "0.615 [0.588, 0.645]", "0.602 [0.572, 0.635]"],
            ["Precision", "**0.629** [0.552, 0.704]", "0.406 [0.340, 0.457]", "0.275 [0.232, 0.317]", "0.246 [0.213, 0.281]", "0.237 [0.204, 0.274]"],
            ["Recall", "0.619 [0.552, 0.704]", "**0.802** [0.733, 0.870]", "**0.960** [0.920, 0.989]", "**0.944** [0.911, 0.988]", "**0.929** [0.881, 0.963]"],
            ["Specificity", "**0.945** [0.930, 0.960]", "0.824 [0.793, 0.851]", "0.621 [0.590, 0.659]", "0.566 [0.536, 0.596]", "0.553 [0.527, 0.589]"],
            ["F1-Score", "**0.624** [0.568, 0.687]", "0.539 [0.469, 0.589]", "0.428 [0.373, 0.478]", "0.390 [0.346, 0.433]", "0.378 [0.334, 0.424]"],
            ["MCC", "**0.568** [0.509, 0.639]", "0.482 [0.416, 0.541]", "0.393 [0.346, 0.436]", "0.344 [0.305, 0.387]", "0.324 [0.279, 0.369]"],
            ["Brier Score (95% CI)", "**[0.059, 0.077]**", "[0.122, 0.141]", "[0.231, 0.271]", "[0.259, 0.301]", "[0.240, 0.263]"],
        ],
        font_size=8.0,
    )

    add_figure(
        doc,
        "16_benchmark_vs_external_tools.png",
        8,
        "Head-to-head benchmark comparison on 40% CD-HIT held-out sequences.",
        "Six-panel evaluation of sAMPle against Macrel, AMPlify, AMPidentifier, and amPEPpy across "
        "ROC-AUC, Accuracy, Precision, Recall, F1-score, and MCC (n = 967–968, 13.0% positive prevalence, "
        "0.50 threshold; error bars denote 95% bootstrap CIs).",
        width_in=5.8,
    )

    add_body_p(doc, [
        ("Stratified specificity ablation across 500-sequence draws from each negative stratum of the "
         "held-out set (N = 13,188) confirms that sAMPle does not collapse to a simple charge/hydrophobicity "
         "heuristic: specificity is 0.998 on Swiss-Prot non-AMP fragments, ", ""), ("0.982", "b"),
        (" on adversarial hard negatives engineered to share AMP charge (≥ +2) and hydrophobicity (≥ 0.30), "
         "and 0.934 on composition-matched shuffled sequences.", ""),
    ])
    add_body_p(doc, [
        ("Extending supervised FLAML/XGBoost modeling across 33 namespaces (9 failing the statistical "
         "gate, 23 passing it but withdrawn for the prior-shift reason below, and 1 served) yielded a "
         "calibration "
         "lesson for imbalanced QSAR modeling. Nine namespaces failed the statistical gate outright: all "
         "eight continuous potency regressions (held-out R² = −0.11 to 0.17 vs 0.30 required) and the "
         "general anticancer classifier (ROC-AUC 0.609). Twenty-three pathogen-specific MIC/MBC/IC50 "
         "classifiers passed ranking gates cleanly (held-out ROC-AUC 0.873–0.975, median 0.939; p ≤ 2.3 × "
         "10⁻⁸ vs y-randomization), yet when scored at out-of-fold-calibrated cutoffs (τ = 0.414–0.784), "
         "precision collapsed to 0.019–0.477 (Spearman ρ = −0.95 with log prior-shift ratio) while recall "
         "remained unaffected (ρ = 0.00). Root-cause analysis showed that recomputing ", ""),
        ("scale_pos_weight", "c"),
        (" after 10:1 undersampling leaves the training objective anchored near a 50:50 prior, against "
         "natural deployment prevalences of 0.23%–5.30% (1.7×–38.9× prior shift). Applying both is a "
         "design choice rather than an error in itself, and the present evidence is an association "
         "between the prior-shift ratio and the precision collapse rather than an isolated cause: a "
         "factorial ablation (unweighted, undersampled only, weighted only, both) with calibration "
         "assessed on natural-prior data would be needed to attribute it, and is not reported here. "
         "Rather than serving miscalibrated per-pathogen operating points, all 23 pathogen classifiers "
         "were withdrawn from production service and excluded from the Zenodo weights bundle (while "
         "retaining full evaluation tables and scripts in the repository for deployment-prior "
         "recalibration). The complete rollout — all 33 namespaces with calibrated thresholds, held-out "
         "metrics, bootstrap intervals, serving outcome and verbatim gate failures — is reported in "
         "Supplementary Table S2.", ""),
    ])

    add_heading_2(doc, "3.5 Uncertainty-Quantified Conformal ESM-2 kNN Prediction Recovers Quantitative Potency")
    add_body_p(doc, [
        ("Whereas global tree regressions failed to predict numeric MICs from sequence descriptors alone, "
         "local distance-weighted ESM-2 kNN succeeded across all 12 quantitative potency endpoints under "
         "strict 5-fold 40% CD-HIT cluster isolation (12,301 clusters; Figure 9, Table 3). Exponential "
         "distance weighting (τ = 0.05) outperformed uniform kNN across every metric on antibacterial "
         "classification (ROC-AUC 0.819 vs 0.810; PR-AUC 0.938 vs 0.930; Brier 0.196 vs 0.200; all "
         "y-randomization p ≤ 1.2 × 10⁻³⁸). Applying out-of-fold high-trust selective gates boosted "
         "precision across all served functional classes—antibacterial 0.953 [0.948, 0.957] (vs 0.923 "
         "ungated), antiviral 0.961 [0.933, 0.989], and anticancer 0.852 [0.796, 0.909] (+15.3 pp)—and "
         "across nine canonical bacterial targets (0.828–0.886), while conservatively withholding "
         "sub-threshold endpoints (antifungal 0.733, antiparasitic, and six sparse organisms). Every "
         "classification endpoint evaluated, served or withheld, is reported with its calibration, "
         "uniform-weight ablation and y-randomization null in Supplementary Table S3.", ""),
    ])
    add_body_p(doc, [
        ("Using ESM-2 here, having excluded it from the supervised classifiers of Section 2.3, is a "
         "deliberate asymmetry rather than an inconsistency, and it carries a cost worth stating. "
         "The exclusion in Section 3.3 is specifically about discriminating real peptides from "
         "SYNTHETIC decoys, where the embedding separates the generator rather than the "
         "pharmacophore; the kNN index contains no decoys at all, so that particular shortcut has "
         "nothing to act on. What the embedding still encodes, though, is evolutionary sequence "
         "density, and that is exactly what a conformal gate converts into abstention: a peptide "
         "with close natural homologs sits in a dense neighbourhood and clears the similarity and "
         "effective-sample-size thresholds, whereas a synthetic or de novo sequence with no natural "
         "relatives does not, however active it may be. The selective coverages bear this out "
         "\u2014 38.6% for general antibacterial activity, 3.5\u20139.5% for the major bacterial "
         "targets, and 0.8% and 0.6% for antiviral and anticancer activity, where the curated "
         "corpus is sparsest and most synthetic. The module is therefore most useful for "
         "annotating peptides related to characterized families and least useful for the de novo "
         "designs that most need a prediction; an abstention on such a query is the honest "
         "output, not a failure, but it is a real limit on the module's reach.", ""),
    ])
    add_body_p(doc, [
        ("For quantitative potency (-log10[M] MIC/MBC), out-of-fold split-conformal 90% prediction "
         "intervals achieved empirical coverage of 0.898–0.901 across all 12 endpoints (0.906–0.952 inside "
         "the high-trust subset), and local dispersion σ̂ correlated significantly with true absolute "
         "prediction error on every endpoint (Spearman ρ = 0.234–0.367, all p < 10⁻¹⁰; complete "
         "full-coverage and gated panels for all 12 endpoints in Supplementary Table S4). Restricting "
         "predictions to the high-trust gate (s̄ ≥ 0.90, N_eff ≥ 3.0, σ̂ ≤ 0.65; 44.8%–70.7% coverage) "
         "reduced MAE monotonically by 11.6%–22.1%, reaching ", ""),
        ("MAE = 0.331–0.425 log10 units", "b"),
        ("—approaching the 0.301 log10 (two-fold serial dilution) resolution of broth microdilution "
         "assays—with R² = 0.340–0.708 and Spearman ρ = 0.573–0.804 (e.g., K. pneumoniae MIC: MAE = 0.337, "
         "R² = 0.576, ρ = 0.730; S. enterica MIC: MAE = 0.331, R² = 0.708, ρ = 0.804).", ""),
    ])

    add_figure(
        doc,
        "19_knn_annotation_validation.png",
        9,
        "40% CD-HIT cluster-isolated validation of uncertainty-gated ESM-2 kNN annotation.",
        "(A) Out-of-fold selective high-trust precision (95% bootstrap CIs) versus ungated precision for "
        "served functional classes and top canonical targets (dashed line: 0.80 serving floor). "
        "(B) Risk–coverage curves demonstrating monotonic MAE reduction toward the 0.301 log10 two-fold "
        "dilution benchmark. (C) Explained variance (R²) gains and out-of-fold split-conformal 90% "
        "prediction-interval empirical coverage (diamonds; dotted vertical line at 0.90).",
        width_in=6.2,
    )

    add_table(
        doc,
        3,
        "Out-of-fold 5-fold 40% CD-HIT grouped cross-validation summary for representative served "
        "endpoints of the distance-weighted, split-conformal ESM-2 kNN module.",
        ["Endpoint (Task)", "n", "ROC-AUC / Full MAE", "Ungated Prec. / Full R²", "High-Trust Prec. / MAE", "High-Trust R² / ρ", "Cov. / PI90"],
        [
            ["Antibacterial (class)", "18,526", "0.819 [0.814, 0.826]", "0.923", "**0.953** [0.948, 0.957]", "—", "38.6%"],
            ["Antiviral (class)", "1,979", "0.818 [0.807, 0.828]", "0.899", "**0.961** [0.933, 0.989]", "—", "0.8%"],
            ["Anticancer (class)", "3,717", "0.737 [0.728, 0.748]", "0.699", "**0.852** [0.796, 0.909]", "—", "0.6%"],
            ["E. coli (target)", "10,128", "0.795 [0.790, 0.801]", "0.760", "**0.854** [0.840, 0.870]", "—", "9.5%"],
            ["S. aureus (target)", "9,083", "0.797 [0.791, 0.803]", "0.739", "**0.860** [0.842, 0.880]", "—", "5.8%"],
            ["P. aeruginosa (target)", "6,528", "0.799 [0.792, 0.805]", "0.725", "**0.846** [0.820, 0.873]", "—", "3.5%"],
            ["E. coli MIC (-log10[M])", "9,616", "0.457", "0.356", "**0.402** (−12.1%)", "0.413 / 0.618", "69.6% / 0.909"],
            ["S. aureus MIC (-log10[M])", "8,971", "0.481", "0.283", "**0.425** (−11.6%)", "0.357 / 0.573", "66.9% / 0.906"],
            ["P. aeruginosa MIC (-log10[M])", "6,277", "0.421", "0.361", "**0.370** (−12.1%)", "0.410 / 0.634", "70.7% / 0.921"],
            ["C. albicans MIC (-log10[M])", "2,419", "0.485", "0.252", "**0.379** (−21.9%)", "0.410 / 0.618", "46.8% / 0.933"],
            ["K. pneumoniae MIC (-log10[M])", "2,191", "0.399", "0.465", "**0.337** (−15.5%)", "0.576 / 0.730", "53.1% / 0.936"],
            ["A. baumannii MIC (-log10[M])", "1,756", "0.420", "0.459", "**0.350** (−16.6%)", "0.585 / 0.741", "51.3% / 0.946"],
            ["S. enterica MIC (-log10[M])", "1,210", "0.425", "0.520", "**0.331** (−22.1%)", "0.708 / 0.804", "44.8% / 0.950"],
        ],
        font_size=7.8,
    )

    add_heading_2(doc, "3.6 Target-Centered SAR Exposes a Unit-Conversion Artifact and Recovers Envelope Specificity")
    add_body_p(doc, [
        ("The activity table stores 7,663 distinct strain-level strings, of which 7,335 carry at least "
         "one measurement whose assay metric is recorded rather than a placeholder; the remainder are "
         "excluded from the target views, exports and SAR cohorts because they hold no usable "
         "measurement. Consolidating those by species/cell-line name (preserving human cancer cell "
         "lines like HeLa, MCF-7, and A549 separately rather than collapsing them into TaxID 9606; a "
         "hand-curation error caught in their disease classification is documented in Supplementary "
         "Note S6) yields "
         "2,049 biological targets carrying at least one measurement with a usable assay metric "
         "(assay coverage per target in Supplementary Figures S4 and S5; "
         "replicate aggregation and the descriptor-ranking procedure in Supplementary Methods M3 and "
         "M9). Computing Benjamini–Hochberg-adjusted Spearman SAR across 15 molecular "
         "descriptors uncovered a pervasive cheminformatics pitfall: converting mass-based "
         "concentrations (\u03bcg/mL) to molar potency divides by molecular weight, which enters the "
         "converted response additively and by construction, since "
         "\u2212log10(MIC[M]) = \u2212log10(MIC[\u03bcg/mL]) + 3 + log10(MW). Because a rank correlation "
         "against a monotone function of molecular weight can only rise, the size of the resulting "
         "bias has to be measured on the same observations analysed twice rather than inferred from "
         "two different cohorts. Restricting to the E. coli MIC rows actually reported in "
         "\u03bcg/mL (n = 4,610 peptides, replicates aggregated as geometric means) and correlating "
         "molecular weight against that cohort\u2019s own response before and after conversion gives ", ""),
        ("\u03c1 = +0.200 as reported versus \u03c1 = +0.438 after conversion", "b"),
        (" \u2014 a shift of +0.238 attributable to the conversion alone. The same procedure applied to "
         "the cohort already reported in \u03bcM, where the conversion is a no-op, moves \u03c1 by "
         "0.000 (+0.072 before and after), confirming that the shift measures the arithmetic and not "
         "the analysis. The \u03c1 = +0.072 of that \u03bcM cohort and the \u03c1 = +0.200 of the "
         "\u03bcg/mL cohort differ because they are different peptides, not because one is converted; "
         "conflating the two comparisons would both misattribute a cohort difference to arithmetic and "
         "understate the true size of the artifact. Requiring an assay metric and a reported unit "
         "before a report is computed removes the explicit conversion coupling; it cannot remove "
         "biological or study-level confounding by source, strain, medium or peptide length.", ""),
    ])
    add_body_p(doc, [
        ("Because the mined records enter these cohorts unverified (Section 2.1), we repeated the "
         "two headline target profiles on precursor-repository peptides alone, excluding all "
         "5,135 mined entries. The cohorts shrink from 6,211 to 4,804 peptides for ", ""),
        ("E. coli", "i"), (" and from 5,618 to 4,310 for ", ""), ("S. aureus", "i"),
        (", and every correlation moves by at most 0.030: net charge against ", ""),
        ("E. coli", "i"), (" potency \u03c1 = +0.331 \u2192 +0.320, logP \u03c1 = +0.075 \u2192 "
         "+0.083; net charge against ", ""), ("S. aureus", "i"),
        (" potency \u03c1 = +0.085 \u2192 +0.056, logP \u03c1 = +0.250 \u2192 +0.264. The "
         "Gram-negative/Gram-positive contrast that the section rests on is therefore carried by "
         "the curated precursor corpus and is not an artifact of the unverified extractions, "
         "although this control bounds their influence on these descriptor rankings only and says "
         "nothing about the accuracy of any individual mined value.", ""),
    ])
    add_body_p(doc, [
        ("Computed within a single assay and unit, the corpus yields three distinct descriptor "
         "association profiles (Figure 10, Table 4), consistent with proposed envelope-dependent "
         "mechanisms but not establishing them: against Gram-negative E. coli (MIC, μM; n = 6,211), "
         "cationicity leads (net charge ρ = +0.331, pI +0.286, cationic fraction +0.260), as expected "
         "if electrostatic engagement of the anionic outer membrane were rate-limiting; against "
         "Gram-positive S. aureus (MIC, μM; n = 5,618), lipophilicity leads while net charge recedes "
         "(anionic fraction −0.265, logP +0.250, hydrophobic fraction +0.208 vs net charge +0.085); and "
         "against HeLa cells (IC50, μM; n = 262), hydrophobicity (+0.272) with a negative Boman index "
         "(−0.236) leads. A correlation with a descriptor cannot identify LPS binding, membrane "
         "partitioning or cell lysis, the descriptors are themselves correlated, and the HeLa cohort "
         "carries no non-malignant control, so it supports no claim of lytic action or cancer "
         "selectivity; a selectivity index against normal cells would be required for either.", ""),
    ])

    add_figure(
        doc,
        "18_sar_by_pathogen.png",
        10,
        "Within-unit target-centered descriptor associations differ between a Gram-negative and a "
        "Gram-positive target.",
        "Scatter plots with least-squares trend lines and activity-quartile medians against net charge "
        "(pH 7.4) and RDKit logP for E. coli (A, C) and S. aureus (B, D). The plotted response is "
        "−log10(MIC expressed in μM); cohorts are restricted to a single assay metric and reported "
        "unit. Net charge is associated with E. coli potency (Spearman ρ = +0.331, n = 6,211, vs +0.085 "
        "for S. aureus, n = 5,618), whereas lipophilicity is associated with S. aureus potency "
        "(ρ = +0.250 vs +0.075 for E. coli); all four hold at BH-adjusted q ≤ 0.05. The trend lines are "
        "least-squares fits shown for orientation only — the inference quoted is rank-based.",
        width_in=6.2,
    )

    add_table(
        doc,
        4,
        "Leading physicochemical SAR correlates for three representative targets computed strictly within "
        "a single assay metric and reported unit (all BH-adjusted q ≤ 0.05 across 15 descriptors).",
        ["Target (Assay, Unit)", "Leading Descriptor", "Spearman ρ", "Peptides (n)"],
        [
            ["E. coli (MIC, μM)", "Net charge (pH 7.4)", "+0.331", "6,211"],
            ["", "Isoelectric point (pI)", "+0.286", ""],
            ["", "Cationic residue fraction", "+0.260", ""],
            ["S. aureus (MIC, μM)", "Anionic residue fraction", "−0.265", "5,618"],
            ["", "RDKit logP", "+0.250", ""],
            ["", "Hydrophobic residue fraction", "+0.208", ""],
            ["HeLa (IC50, μM)", "Hydrophobicity (Kyte–Doolittle)", "+0.272", "262"],
            ["", "Boman index", "−0.236", ""],
            ["", "Hydrophobic residue fraction", "+0.171", ""],
        ],
    )

    add_heading_2(doc, "3.7 Interactive Cheminformatics Platform, Custom UMAP Overlay, and Precursor Comparison")
    add_body_p(doc, [
        ("All data, SAR analytics, and predictive models are openly accessible at ", ""),
        ("https://sample-database.com.br", "c"),
        (" (Figure 11). Three capabilities matter for the arguments above rather than as features. "
         "Search reaches peptides four ways \u2014 faceted filters, regular expression, NCBI "
         "BLAST+", ""), ("21", "s"), (" and HMMER3", ""), ("20", "s"),
        (" profile scans, and ESM-2 embedding similarity \u2014 with any result set exportable "
         "whole as JSON or FASTA, so a cohort examined on screen is the cohort analysed offline. "
         "The Biological Targets view inverts the search: it lists the organisms and cell lines "
         "the corpus holds measurements against and computes the within-unit SAR report of "
         "Section 3.6 on demand, requiring an assay metric and a reported unit to be fixed before "
         "it will produce one \u2014 the constraint, not a caveat, that keeps the artifact of "
         "Section 3.6 out of the result. The Explore dashboard projects all 55,879 peptides into "
         "the UMAP space of Figure 7 and accepts uploaded sequences, placing a user\u2019s own "
         "peptide among its nearest curated neighbours by ESM-2 barycentric interpolation, which "
         "is the same neighbourhood structure the conformal kNN of Section 3.5 abstains on when "
         "it is sparse. Prediction is served asynchronously, and the Analysis menu also carries "
         "the annotation, stability and construct-design modules of Section 2.5 and the offline "
         "CLI. Server architecture, caching, account management and the full endpoint inventory "
         "are implementation rather than argument and are described in Supplementary Note S9. "
         "Table 5 summarizes sAMPle\u2019s corpus attributes relative to five precursor "
         "repositories.", ""),
    ])

    add_figure(
        doc,
        "17_web_portal_interface.png",
        11,
        "The sAMPle interactive web platform and evidence-first curation interface.",
        "(A) Live faceted search across 55,879 curated peptides and 204,370 canonical activities with "
        "JSON/FASTA export. (B) Peptide detail view (Magainin-2, SAMPLE0000000122) with modifications, "
        "descriptors, DOI citations, and interactive Mol* 3D viewer. (C) Interactive Plotly.js Explore "
        "UMAP dashboard with activity/potency filters, custom peptide projection, and PNG/SVG/PDF export. "
        "(D) Evidence-first human curation portal displaying extracted fields beside primary PDF evidence.",
        width_in=6.2,
    )


    add_table(
        doc,
        5,
        "Feature-by-feature comparison of sAMPle against five precursor antimicrobial and bioactive "
        "peptide repositories. The comparison is restricted to corpus and curation attributes that "
        "all six resources make claims about. Capabilities specific to a modelling platform "
        "\u2014 uncertainty-gated prediction, interactive projection, proteolytic stability, "
        "construct design, an offline CLI \u2014 are described in Section 3.7 rather than tabulated "
        "here, since the five comparators are static repositories that do not claim them and a "
        "column of absences would measure a difference in kind rather than in quality. AntiCP 2.0 "
        "is a classifier with an associated training set rather than a general bioactivity "
        "repository, so it contributes peptides to the corpus but is not compared feature by "
        "feature. Comparator record counts are approximate figures from their own publications and "
        "are not equivalent entity or assay counts. \u201cMIT\u201d describes the licence of this "
        "project\u2019s software and does not extend to redistribution rights over upstream source "
        "data.",
        ["Feature / Dimension", "sAMPle (v1.0.0)", "dbAMP 3.0", "DRAMP 5.0", "DBAASP v3", "CAMPR4", "APD3"],
        [
            ["Curated Peptides", "**55,879**", "32,958", "31,255", "16,754", "16,136", "3,306"],
            ["Bioactivity Records", "**225,858** (204,370 canonical)", "~33,000", "~25,000", "~50,000", "~16,000", "~3,300"],
            ["Adjudicated Novel Mined", "**830 novel** (5,135 mined)", "Static", "Manual", "Manual", "Static", "Manual"],
            ["Molar Normalization", "**Systematic** (μM / −log10[M])", "Raw text", "Partial", "Partial", "Binary", "Textual"],
            ["Target / Cell Standardization", "**NCBI TaxID + Cellosaurus**", "Unstandardized", "Partial", "Free text", "Free text", "Free text"],
            ["AlphaFold2 PDB + pLDDT", "**48,664 (87.1%)**", "Partial (~10k)", "No", "No", "No", "No"],
            ["3D MMFF94 SDF Conformers", "**55,874 (99.99%)**", "No", "No", "Subset (~2k)", "No", "No"],
            ["Target-Centered Within-Unit SAR", "**Yes** (2,049 targets)", "No", "No", "Tables", "No", "List"],
            ["Open License & Zenodo Archive", "**MIT / Zenodo DOI**", "Academic", "Academic", "Academic", "Academic", "Academic"],
        ],
        font_size=7.6,
    )

    add_heading_2(doc, "3.8 Direct Parametric Potency Regression Across 135 Unit-Pure, Metric-Pure Cohorts")

    add_body_p(doc, [
        ("To complement similarity-based conformal kNN potency estimation with direct parametric regression "
         "free of unit-conversion or metric-pooling bias, we systematically trained out-of-the-box ", ""),
        ("xgboost.XGBRegressor", "c"),
        (" models (default hyperparameters, no tuning, 586 sequence-computable features) across all "
         "135 single-organism, single-metric, single-unit cohorts containing at least 80 unique standard "
         "peptides (14,325 unique sequences partitioned into 2,157 40%-identity CD-HIT clusters; 80/20 "
         "cluster-isolated GroupKFold holdout with zero cluster overlap, 500 bootstrap resamples, 20 "
         "y-randomization repeats, normality-selected null tests, and standardized 5-NN Applicability Domain; "
         "Figure 12, Supplementary Note S7 and Supplementary Table S1). Across all 135 cohorts, "
         "cluster-isolated holdout R² "
         "exhibited a median of 0.064 (IQR −0.313 to 0.241; range −12.975 to 0.817), median Spearman ρ = "
         "0.419 (IQR 0.197–0.513), and median RMSE = 0.641 log10 units (IQR 0.552–0.747), whereas "
         "y-randomization collapsed to median R² = −0.425. Enforcing a strict publication reliability gate "
         "(holdout R² ≥ 0.50, 95% bootstrap CI lower bound ≥ 0.10, y-randomization mean R² ≤ 0.10, and "
         "null p < 0.05), exactly 4 models—", ""),
        ("Candida albicans", "i"), (" IC50 (μg/mL, n = 85, R² = 0.817 [0.253–0.941], ρ = 0.637), ", ""),
        ("Streptococcus pyogenes", "i"), (" MIC (μg/mL, n = 124, R² = 0.681 [0.302–0.849], ρ = 0.798), ", ""),
        ("Stenotrophomonas maltophilia", "i"), (" MIC (μg/mL, n = 156, R² = 0.595 [0.182–0.819], ρ = 0.797), and ", ""),
        ("Acinetobacter baumannii", "i"), (" MIC (μg/mL, n = 1,102, R² = 0.513 [0.404–0.615], ρ = 0.631)—", ""),
        ("cleared that gate. They are nonetheless withheld from production, for the reasons set out "
         "below; they were formerly exposed through a Target Potency Models view, Biological Targets links, "
         "and the offline ", ""), ("sample-amp-pred", "c"),
        (" CLI, reinforcing that stringent homology-aware gating is indispensable before serving "
         "continuous potency predictors.", ""),
    ])

    add_body_p(doc, [
        ("Were they to be offered, it would be through a dedicated Target Potency Models view (", ""),
        ("/targets/models", "c"),
        ("), reachable directly from each organism's Biological Targets entry. A user submits up to "
         "50 sequences as multi-FASTA or one per line, restricted to the canonical 20 amino acids, and "
         "each prediction returns the raw concentration in that model's exact reported unit, the "
         "standardized molar potency (−log10[M]), and the standardized 5-NN applicability-domain "
         "verdict against a threshold set at μ + 3σ of the training neighbor-distance distribution "
         "(for example 50.50 for the ", ""), ("C. albicans", "i"),
        (" model, whose training distances are 16.56 ± 11.31).", ""),
    ])

    add_table(
        doc,
        6,
        "The four organism-metric-unit potency regressors that passed every reliability gate, with the "
        "cross-validated estimates that qualify their holdout performance.",
        ["Target (Assay, Unit)", "n (Train/Test)", "Holdout R\u00b2 [95% CI]", "\u03c1",
         "RMSE / MAE", "5-Fold CV R\u00b2", "y-Rand R\u00b2", "AD Thr."],
        [
            ["C. albicans (IC50, \u03bcg/mL)", "85 (68/17)", "**0.817** [0.253, 0.941]", "0.637",
             "0.226 / 0.171", "0.072 \u00b1 0.556", "\u22120.789", "50.50"],
            ["S. pyogenes (MIC, \u03bcg/mL)", "124 (99/25)", "**0.681** [0.302, 0.849]", "0.798",
             "0.505 / 0.379", "0.049 \u00b1 0.332", "\u22120.343", "46.69"],
            ["S. maltophilia (MIC, \u03bcg/mL)", "156 (125/31)", "**0.595** [0.182, 0.819]", "0.797",
             "0.515 / 0.390", "0.214 \u00b1 0.177", "\u22120.312", "43.32"],
            ["A. baumannii (MIC, \u03bcg/mL)", "1,102 (882/220)", "**0.513** [0.404, 0.615]", "0.631",
             "0.570 / 0.427", "0.099 \u00b1 0.153", "\u22120.174", "46.55"],
        ],
        font_size=7.8,
    )

    add_body_p(doc, [
        ("These four models are reported as exploratory rather than as deployable predictors "
         "(Table 6). Three facts bear on their generalizability. First, their cluster-disjoint holdout "
         "R\u00b2 of 0.513\u20130.817 is not reproduced by 5-fold cluster cross-validation on the same data, "
         "where mean R\u00b2 falls to 0.049\u20130.214 with standard deviations exceeding the means in three of "
         "four cases \u2014 including A. baumannii, the only cohort large enough for a stable point estimate "
         "(CV R\u00b2 = 0.099 \u00b1 0.153). Second, three of the four holdouts contain only 17\u201331 peptides, so "
         "their 95% bootstrap intervals reach down to 0.18\u20130.30. Third, and most importantly, the four "
         "were selected from 135 candidates using the same holdout on which their performance is "
         "reported, so the reported values carry selection optimism and are not unbiased estimates of "
         "out-of-sample performance; no multiplicity adjustment was applied across the 135 cohorts, and "
         "no independent or temporal test set was held back for the selected models.", ""),
    ])
    add_body_p(doc, [
        ("All four separate from their y-randomization nulls (R\u00b2 = \u22120.174 to \u22120.789), which indicates "
         "the fitted relationships are not an artifact of the label assignment. That contrast does not, "
         "however, establish that the holdout estimates are unbiased, nor that the gap between holdout "
         "and cross-validated R\u00b2 is attributable to sampling variance alone: selection on the same "
         "split and heterogeneity between clusters are alternative explanations the present design "
         "cannot separate. The four selected models therefore showed promising single-split estimates "
         "but substantially weaker grouped cross-validation, and their generalizability remains "
         "unestablished. We therefore treat Section 3.8 as a negative result rather than a product: "
         "the four models are withheld from the web interface and excluded from the offline CLI, "
         "and the serving path is disabled by default in the released code. Reporting them is still "
         "worthwhile \u2014 that direct parametric regression on sequence descriptors fails where the "
         "conformal kNN of Section 3.5 succeeds is the informative comparison, and publishing only "
         "the four that happened to clear a gate would be the selective reporting this manuscript "
         "argues against. They remain available for inspection and can be re-enabled once nested or "
         "repeated grouped cross-validation for selection, followed by an untouched independent "
         "test, has established that they generalize; the per-cohort "
         "metrics for all 135 cohorts, including the cross-validated columns, are released in "
         "Supplementary Table S1 so that readers can apply their own gate.", ""),
    ])

    add_figure(
        doc,
        "18_organism_regression_metrics.png",
        12,
        "Distribution of 40% CD-HIT cluster-isolated default XGBoost regression metrics across all 135 "
        "unit-pure, metric-pure (organism, metric, unit) cohorts.",
        "(A) Holdout R² distribution compared with 20-repeat y-randomization null R² and the R² = 0.50 "
        "selection gate. (B) Holdout Spearman ρ distribution stratified by reported concentration unit "
        "(μM, μg/mL, mg/mL; never mixed). (C) Holdout R² versus cohort sample size; the starred points "
        "are the 4 cohorts selected on this holdout, not models validated on independent data. (D) Top "
        "15 organism–metric–unit regressors with 95% bootstrap confidence intervals. Holdout estimates "
        "are shown throughout; the corresponding grouped cross-validation R², substantially lower for "
        "every selected cohort, is reported with unit, metric and sample size in Table 6 and for all "
        "135 cohorts in Supplementary Table S1.",
        width_in=6.2,
    )


    # =========================================================================
    # 4. CONCLUSIONS
    # =========================================================================
    add_heading_1(doc, "4. Conclusions")
    add_body_p(doc, [
        ("sAMPle provides a versioned, openly licensed resource for peptide informatics and for the "
         "retrospective evaluation of modeling safeguards. It pairs deterministic extraction with "
         "schema-gated LLM review and an evidence-first curation interface; shows that protein language "
         "models separate shuffled decoys from real peptides almost perfectly (ROC-AUC 0.9999), "
         "consistent with generator-associated shortcuts; diagnoses threshold collapse under prior "
         "shift in imbalanced pathogen classifiers; shows that restricting target SAR to a single assay "
         "metric and reported unit removes an explicit mass-to-molar coupling; and reports "
         "split-conformal uncertainty-gated ESM-2 kNN potency prediction under 40% CD-HIT "
         "cluster-disjoint partitioning.", ""),
    ])
    add_body_p(doc, [
        ("The limits of that evidence should be read with it. A substantial fraction of mined records "
         "remains unverified against primary sources, and the pipeline audit reported in Section 2.1 "
         "found major errors in a majority of audited documents. The non-shuffled negative bands are "
         "putative rather than experimentally inactive, so specificity is conditional on that "
         "assumption. CD-HIT partitioning is cluster-disjoint but not independently audited for "
         "cross-partition pairwise identity. All benchmarking is retrospective, at a single shared "
         "threshold, without an audit of overlap against the reference tools' training data. Selective "
         "coverage is low for several functional classes, and the four direct potency regressors were "
         "selected on the same split that reports their performance. Independent source-verified, "
         "cluster-disjoint and prospective experimental validation remains necessary before biological "
         "or translational claims can be established on this resource.", ""),
    ])

    # =========================================================================
    # ASSOCIATED CONTENT
    # =========================================================================
    add_heading_1(doc, "Associated Content")
    add_heading_2(doc, "Supporting Information")
    add_body_p(doc, [
        ("The Supporting Information is available free of charge on the ACS Publications website.", ""),
    ], space_after=4.0)
    add_body_p(doc, [
        ("Supplementary Methods M1–M9, Notes S1–S9 and Figures S1–S8. "
         "Methods: sequence canonicalization and identifier assignment; assay-metric and "
         "reported-unit harmonization with molar conversion factors; replicate aggregation on "
         "the activity scale; negative-class construction thresholds; CD-HIT cluster isolation "
         "parameters; supervised training, resampling and statistical gates; uncertainty-gated "
         "conformal kNN settings; descriptor, embedding and 3D generation parameters; "
         "target-centered SAR computation. Notes: claim verification by natural-language "
         "inference versus bounded LLM adjudication; sequence embeddings, ESM-2 versus ProtBERT "
         "and hand-crafted descriptors; AMPlify benchmarking-only status; near-identity "
         "clustering length-ratio constraint; anticancer repositories considered and excluded; "
         "cell-line disease-classification curation error; per-organism unit-pure potency "
         "regression benchmark; sample-cleaver v3.0 proteolytic half-life validation; platform "
         "implementation. "
         "Figures: family assignment against derived clusters; "
         "family-assignment composition; Gene Ontology term frequencies; most frequently "
         "assayed antibacterial targets; most frequently assayed cancer cell lines; amino-acid "
         "composition by activity class; source organisms of natural peptides; provenance and "
         "novelty adjudication (PDF)", ""),
    ], space_after=2.0)
    add_body_p(doc, [
        ("Table S1, per-organism, unit-pure, metric-pure XGBoost potency regression metrics for "
         "all 135 (organism, metric, unit) cohorts, with cluster-isolated holdout, 5-fold cluster "
         "cross-validation, y-randomization and 5-NN applicability-domain columns (CSV)", ""),
    ], space_after=2.0)
    add_body_p(doc, [
        ("Table S2, supervised FLAML/XGBoost rollout across all 33 namespaces, with calibrated "
         "thresholds, held-out metric panel, 95% bootstrap intervals, serving outcome and verbatim "
         "gate failures (CSV)", ""),
    ], space_after=2.0)
    add_body_p(doc, [
        ("Table S3, out-of-fold kNN classification validation for 5 activity classes and 15 "
         "biological targets, with calibration, uniform-weight ablation and y-randomization "
         "columns (CSV)", ""),
    ], space_after=2.0)
    add_body_p(doc, [
        ("Table S4, out-of-fold kNN quantitative potency for 12 endpoints, with split-conformal "
         "90% prediction-interval coverage and width, error–uncertainty correlation and the "
         "high-trust gated subset (CSV)", ""),
    ], space_after=2.0)
    add_body_p(doc, [
        ("Table S5, feature-block ablation exposing ESM-2 shuffled-decoy shortcut learning across "
         "the antibacterial and anticancer tasks (CSV)", ""),
    ])

    # =========================================================================
    # DATA AND SOFTWARE AVAILABILITY
    # =========================================================================
    add_heading_1(doc, "Data and Software Availability")
    add_body_p(doc, [
        ("The sAMPle web platform, interactive Explore UMAP portal, Multi-Peptide Annotation Suite, "
         "Biological Targets SAR engine, ADMET & Proteolytic "
         "Stability module, Expression Wizard, and OpenAPI REST API are freely available without "
         "registration at https://sample-database.com.br. All source code, extraction pipelines, "
         "LLM adjudication schemas, benchmarking scripts, and Conda environment specifications are "
         "openly released under the MIT license at https://github.com/omixlab/sample-database. The "
         "two companion packages are released separately under the same license: "
         "https://github.com/omixlab/sample-amp-pred (v1.0.0; the offline prediction CLI, bundling "
         "the served general antibacterial classifier, so the predictions reported here can be "
         "reproduced with no network access; the four organism-metric-unit potency regressors of "
         "Section 3.8 are withheld and are not bundled) and https://github.com/omixlab/sample-cleaver (v3.0.0; the SVR-RBF proteolytic "
         "half-life, PeptideCutter/MEROPS cleavage, and OECD applicability-domain engine behind "
         "the ADMET module). "
         "Release v1.0.0—including ", ""),
        ("sample.db", "c"), (", ", ""), ("sample_records_json_pdb_sdf.zip", "c"),
        (" (584.13 MB; 55,879 JSONs, 48,664 AlphaFold2 PDBs, 55,874 MMFF94 SDFs), 320-D ESM-2 embeddings, "
         "tripartite decoys, trained antibacterial model weights, and SHA-256 manifest—is permanently "
         "archived on Zenodo at https://zenodo.org/records/24507386.", ""),
    ])

    add_heading_1(doc, "Funding & Conflict of Interest")
    add_body_p(doc, [
        ("This work was supported by CAPES, CNPq, FAPERGS, the African Centre for Technology Studies "
         "(ACTS), the Lacuna Fund, and the Wellcome Trust. The authors declare no competing financial interest.", ""),
    ])

    # =========================================================================
    # REFERENCES (ACS / JCIM Style with Explicit DOI Numbers)
    # =========================================================================
    add_heading_1(doc, "References")
    for idx, (citation, doi_str) in enumerate(REFERENCES, start=1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.32)
        p.paragraph_format.first_line_indent = Inches(-0.32)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(3.5)
        p.paragraph_format.line_spacing = 1.08
        r_num = p.add_run(f"({idx}) ")
        r_num.bold = True
        r_num.font.size = Pt(9.5)
        r_cit = p.add_run(citation + " ")
        r_cit.font.size = Pt(9.5)
        r_doi = p.add_run(doi_str)
        r_doi.bold = True
        r_doi.font.size = Pt(9.5)
        r_doi.font.color.rgb = NAVY

    target = OUT_DOCX_CORRECTED if corrected else OUT_DOCX
    doc.save(str(target))
    print(f"Wrote {target} ({target.stat().st_size:,} bytes)"
          + (f" — {len(REVISIONS)} tracked correction(s)" if corrected else ""))
    return target


if __name__ == "__main__":
    # Both builds every time, from one source, so the clean manuscript and the tracked-
    # corrections copy can never disagree about what the text says.
    build_docx(corrected=False)
    write_revisions_markdown()
    # manuscript__corrected.docx is produced by paper/build_tracked_changes.py, which diffs this
    # output against the reviewed draft and marks the differences as Word revisions.

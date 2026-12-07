# sAMPle: A Continuously Updatable Knowledgebase, Multi-Activity Predictor, and Homology-Aware Benchmarking Platform for Bioactive Peptides

**Daniela Peres Martinez¹**, **Isabel Ladeira Pereira¹**, **Rafaella Sinnott Dias¹**, **Luiza Perez Casagrande¹**, **Gratchela Rodrigues Dutra¹**, **João Pedro Gomes Greco¹**, **Déborah Trota Farias de Albernaz¹**, **Ana Lucia Chaves²**, **Daiane Drawanz Hartwig³**, **Luciano da Silva Pinto¹**, **Frederico Schmitt Kremer¹***

¹ Centro de Desenvolvimento Tecnológico (CDTec), Universidade Federal de Pelotas (UFPel), Capão do Leão, Brazil  
² Centro de Ciências Químicas, Farmacêuticas e de Alimentos (CCQFA), Universidade Federal de Pelotas (UFPel), Capão do Leão, Brazil  
³ Instituto de Biologia (IB), Universidade Federal de Pelotas (UFPel), Capão do Leão, Brazil  
* Corresponding author: fred.s.kremer@hotmail.com

---

## Abstract
Antimicrobial resistance (AMR) threatens global public health, driving urgent demand for novel peptide therapeutics. While thousands of new bioactivity measurements enter the scientific literature and patent record annually, existing antimicrobial peptide (AMP) repositories remain static, manually updated snapshots prone to curation lag. Automating biocuration through unconstrained large language models (LLMs) introduces high hallucination risks, unverified assertions, and transcription errors. Here, we introduce **sAMPle** (https://sample-database.com.br), a continuously updatable knowledgebase, predictive modeling engine, and machine-learning benchmarking platform for bioactive peptides. sAMPle couples deterministic, pattern-based candidate discovery (Aho–Corasick and syntactic regex parsers) with bounded LLM claim verification and strict JSON-Schema gates, guaranteeing that every extraction satisfies deterministic biological rules. Integrating PubMed, Scopus, Google Patents, and six primary repositories (dbAMP 3.0, DRAMP 5.0, DBAASP, CAMP, AntiCP2, APD3), sAMPle unifies **55,879 curated bioactive peptides** (110,945 total records including matched decoys) and **225,858 bioactivity records** across antibacterial, anticancer, antifungal, antiviral, and antiparasitic domains, recovering **830 novel peptides** whose absence from all precursor databases survives graded adjudication. Sequences are systematically enriched with physicochemical descriptors, AlphaFold2/ColabFold structures, ESM-2 320-dimensional embeddings, Pfam/near-identity families, and Cellosaurus-standardized cell lines. Crucially, sAMPle exposes and resolves fundamental shortcut-learning and homology-leakage failures in peptide ML: we demonstrate that protein language models (ESM-2) achieve an artifactual ROC-AUC of 0.9999 against shuffled decoys purely by recognizing generator patterns, prompting the implementation of adversarial hard negatives and experimentally measured sub-threshold potency controls under strict 40% CD-HIT sequence-similarity partitioning. On identical held-out sequences evaluated under biological class imbalance (13.0% positive prevalence), sAMPle achieves an ROC-AUC of 0.933 [0.917, 0.952] and a precision-recall AUC (PR-AUC) of 0.696 [0.614, 0.772], markedly outperforming Macrel (PR-AUC 0.585), AMPlify (PR-AUC 0.607), AMPidentifier (PR-AUC 0.549), and amPEPpy (PR-AUC 0.483) at the standard 0.50 operational cutoff. sAMPle additionally trains 23 pathogen-specific potency classifiers that pass the same statistical quality gate (ROC-AUC 0.873–0.975) but were withdrawn from service after their calibrated operating points proved unreliable at deployment prevalence; only the general antibacterial classifier is served, a decision this work reports and justifies. sAMPle is openly accessible via an interactive web server with 3D pLDDT confidence coloring, DOI/patent links, a versioned REST API, and permanent archives.

---

## 1. Introduction
The relentless dissemination of antimicrobial resistance (AMR) represents one of the paramount crises facing global healthcare, accounting for an estimated 4.95 million associated deaths annually. Conventional small-molecule antibiotics are increasingly compromised by multi-drug-resistant (MDR) bacterial pathogens, prompting widespread exploration of alternative therapeutic modalities. Naturally occurring and rationally engineered antimicrobial peptides (AMPs) have emerged as privileged scaffolds for novel drug development. These evolutionarily ancient host-defense molecules typically disrupt bacterial cell membranes via non-specific electrostatic and hydrophobic interactions, or target conserved intracellular components, thereby presenting a substantially higher barrier to resistance mutation compared to conventional antibiotics.

Despite intense academic and industrial activity, realizing the translational promise of therapeutic peptides is constrained by a fundamental bioinformatics bottleneck: the absence of a unified, continuously updated, machine-learning-ready repository of experimentally measured bioactivities. Established repositories—such as APD3, DRAMP, DBAASP, dbAMP, and CAMP—have served as foundational resources for the computational biology community. However, these databases rely almost exclusively on periodic manual curation. Manual literature extraction is a fixed-rate endeavor operating against an exponential publication trajectory: the rate of newly described peptide bioactivities has expanded by more than two orders of magnitude since the 1990s, exceeding 1,200 newly reported peptides annually in peak years. While resources such as DRAMP index patent-derived entries (e.g., 17,886 in DRAMP 4.0 and 18,715 in the DRAMP 5.0 release integrated here), primary patent gazettes contain vast unstructured bioactivity experimental assays, specialized chemical modifications, and emerging proprietary sequences that remain largely disconnected from standardized ontologies. Most academic biocuration efforts focus on peer-reviewed literature, leaving primary patent claims under-utilized for quantitative potency modeling.

To resolve this challenge, we developed **sAMPle** (https://sample-database.com.br), an automated, auditable knowledgebase, predictive modeling platform, and benchmarking engine for bioactive peptides. Crucially, sAMPle is not a passive aggregator or meta-database; rather, it is designed from the ground up as an active biocuration and machine-learning infrastructure. Rather than relying on unconstrained generative LLM extraction, sAMPle is constructed around an "NLP-first, LLM-verified" architecture: candidate sequences and assay values are first extracted through deterministic regular expressions, Aho–Corasick automata, and schema-enforced syntactic parsers. Generative models are invoked exclusively for narrow semantic adjudication (e.g., verifying that a quantitative claim directly references the co-extracted peptide and resolving taxonomic synonymy against NCBI databases), and all LLM outputs must satisfy strict deterministic JSON-Schema filters before database ingestion.

Beyond automated mining and multi-database harmonization (integrating 55,879 curated peptides and 225,858 activities), sAMPle addresses severe methodological deficiencies endemic to peptide machine learning. Most contemporary AMP classifiers report exceptional performance (ROC-AUC > 0.95) evaluated on naive random splits or against simplistic shuffled decoys. We demonstrate that this apparent accuracy frequently reflects *shortcut learning* and *homology leakage*: deep protein language models such as ESM-2 separate shuffled decoys from real peptides at an artifactual ROC-AUC of 0.9999 solely by recognizing unnatural n-gram statistics introduced by the generator. To establish true generalization, sAMPle implements an adversarial negative curation framework, experimentally measured sub-threshold potency controls (peptides requiring > 10 μM for antimicrobial effect or showing confirmed lack of inhibition up to assay testing limits, defining a strict high-potency lead threshold), and strict 40% CD-HIT sequence-identity clustering with Pfam superfamily isolation.

---

## 2. Materials and Methods

### 2.1. Literature and Patent Extraction
Automated pipelines harvest scientific literature (PubMed/MEDLINE, Scopus APIs) and patent specifications (Google Patents, USPTO, EPO, WIPO under IPC codes A61K38/00, C07K7/00, C07K14/00). Pattern-based tokenizers and regular expressions extract IUPAC amino acid sequences (5–100 residues) alongside quantitative bioactivity values (MIC, IC50, MBC, EC50, Ki, percent inhibition).

### 2.2. Deterministic Verification
Candidate sequence–assay assertions are paired with full sentence context and submitted to a containerized LLM validator. The validator verifies direct attribution and standardizes organism and cell line names to NCBI Taxonomy and Cellosaurus identifiers. LLM outputs must pass JSON-Schema gates enforcing biological plausibility (positive concentration values, valid amino acids, structural length limits).

### 2.3. Human Curation: Staged Review with Source Evidence

Automated gates decide what is well-formed, not what is true: a sequence can be exact and its
organism still wrong. sAMPle therefore ships a curation interface rather than a curation claim —
a reviewer-facing application, served from the platform's own administrative area, in which a
person checks an extracted record against the document it was read from and records the verdict.

Its scope is deliberately narrow. Only the **5,135** peptides sAMPle extracted from literature
and patents, and the **79,860** activities attached to them, are reviewable; the 50,744 peptides
imported from precursor repositories carry those repositories' own curation and have no source
document here to check them against. Attempting to review one is refused rather than silently
permitted, so the interface cannot be used to overwrite a third party's curation with an
unsourced opinion.

Review is evidence-first. For each record the interface shows the extraction JSON that produced
it, a link opening the source PDF in the browser, and — where the claim's context sentence can be
located in that PDF — a rendered crop of the passage itself, so the reported value, unit and
organism are read against the sentence they came from without leaving the page. Locating the
sentence succeeds for about 85% of records with a retrievable PDF; the remainder are
predominantly scans carrying no text layer, which is also why they extracted poorly, and the
interface says which case it is rather than presenting an empty frame.

Two design decisions make the review safe to perform on a release:

- **Corrections are staged.** They are written to a separate database and change nothing a
  visitor or a download can see until a curator commits, at which point the values are applied,
  the serialized archive and the public archive are rebuilt, and the interface reports each
  stage as it completes. An abandoned review costs nothing, and — because the pipeline rebuilds
  `peptides` and `activities` from the source tables on every run — a committed correction can be
  reapplied after a rebuild instead of being silently discarded by one.
- **The record of review is append-only.** An edit stores the value it replaced alongside the new
  one, an undo is itself an event referring to the event it reverses, and the current value of a
  field is whatever the most recent un-reverted edit says. Several curators can work on one
  corpus, amend each other, and reverse an amendment, without any of it rewriting what came
  before.

On commit the attribution is written into the released database and travels with it, so each
measurement on a peptide's page carries a mark naming who verified it and when, and a curator's
note appears beside the record it concerns. Verification is reported per record rather than
asserted in aggregate: an unchecked measurement is visibly unchecked, which is a weaker claim
than a global accuracy figure and a considerably more honest one. The systematic pass across the
extracted corpus is in progress rather than complete, and these per-record marks are what report
its coverage at any given release.

### 2.4. Multi-Database Harmonization
Ingests six foundational databases: dbAMP 3.0 (32,958 peptides), DRAMP 5.0 (31,255), DBAASP v3.0 (16,754), CAMP v4.0 (16,136), AntiCP2 (4,709), and APD3 (3,306). Sequences are normalized to uppercase IUPAC single-letter codes; duplicates are mapped to stable sAMPle accessions (`SAMPLE0000000001` to `SAMPLE0000055879`).

### 2.5. Physicochemical Profiling and Structural Modeling
Every peptide is enriched across four analytical layers:
- **Physicochemical Descriptors:** Isoelectric point (pI), net charge at pH 7.4 accounting for C-terminal amidation via the Henderson–Hasselbalch equation, Boman index, instability index, aliphatic index, and Kyte–Doolittle GRAVY hydropathicity computed via `peptides.py` and Biopython's `ProtParam`. Molecular weight, partition coefficient (log P), and topological polar surface area (TPSA) calculated with RDKit from sequence-derived SMILES graphs.
- **Secondary Structure and Amphipathicity:** Hydrophobic moments for $\alpha$-helical and $\beta$-sheet conformations, alongside Eisenberg hydrophobicity scales.
- **Deep Protein Language Representations:** Dense 320-dimensional contextual embeddings from ESM-2 (8M checkpoint, `facebook/esm2_t6_8M_UR50D`).
- **3D Conformation and pLDDT Confidence:** AlphaFold2/ColabFold atomic coordinates with per-residue pLDDT confidence scores (very high >90, confident 70–90, low 50–70, very low <50).

### 2.6. Dataset Serialization and Multi-Modal Packaging
To adhere strictly to FAIR data stewardship principles and facilitate high-throughput offline re-analysis without database bottlenecks, sAMPle provides a unified serialized distribution package (`sample_records_json_pdb_sdf.zip`, 584.13 MB). The archive synchronizes:
1. **Structured JSON Metadata (`json/<entry_id>.json`):** Individual JSON records for all 55,879 curated bioactive peptides, containing primary sequence strings, biophysical descriptors, curated quantitative bioactivity tables (target organisms, normalized potency in $\mu\text{M}$ and $-\log_{10}[\text{M}]$, assay types), NCBI taxonomy IDs, Cellosaurus mappings, and complete literature/patent bibliographic cross-references.
2. **AlphaFold2 Tertiary Coordinates (`pdb/<entry_id>.pdb`):** Predicted 3D atomic coordinates for 48,664 peptides with per-residue pLDDT confidence metrics recorded in the B-factor column.
3. **3D Molecular Conformers (`sdf/<entry_id>.sdf`):** 55,874 energy-minimized small-molecule/peptide conformers in MDL SDF format generated via RDKit with MMFF94 force-field refinement.

This archive is generated via `sample.serialize_archive` and indexed on both Zenodo and the Datasets tab of the web portal.

### 2.7. Negative Class Design and Adversarial Hard Negatives
The negative evaluation space comprises two complementary tiers:
1. **Tripartite Synthetic Decoy Library (55,066 sequences):**
   - *Composition-Matched Shuffled Sequences (17,922 seqs; 32.5%):* Permuted residues preserving exact composition and length.
   - *Filtered Swiss-Prot Non-AMP Fragments (18,593 seqs; 33.8%):* Fragments devoid of antimicrobial, toxin, defense, or cytolytic annotations.
   - *Adversarial Hard Negatives (18,551 seqs; 33.7%):* Swiss-Prot fragments specifically filtered to mimic the cationic and amphipathic properties of real AMPs (net charge ≥ +2 at pH 7.4, hydrophobic fraction ≥ 0.30, and <70% identity to any known AMP via CD-HIT).
2. **Experimental Potency Stratum (three bands):**
   - Every (peptide, target, assay) triple is assigned a potency band from the median of its repeat measurements: **high** (≤ 10 μM), **low** (> 10 and ≤ 100 μM) and **inactive** (> 100 μM). Positives are the high band; negatives are the inactive band plus the decoys. The **low band is excluded from classification entirely** — it is neither a therapeutic lead nor an inactive, and putting it in either class would be a false statement about a real measurement.
   - Why the middle band exists: a single bar at 5 μM produced 93,124 negative pairs of which **67,158 (72%) sat between 5 and 100 μM** — peptides with real, moderate, published activity being asserted as inactive, against a literature convention that puts the inactive bar at > 50–100 μM or > 128 μg/mL. Those counts were measured against the 5 μM bar that rule used; the high-potency bar now sits at 10 μM, which moves pairs out of the low band and into the high one while leaving the inactive bar at 100 μM. What the design buys is unchanged: a negative means a peptide that was tested and genuinely did not work. On the general antibacterial task the surviving labels are 66,675 peptides, of which 9,239 (13.9%) are high-band positives.

### 2.8. Homology-Aware Partitioning
- Clustered with CD-HIT at strict 40% sequence identity (`c = 0.40`).
- 5-fold cross-validation and independent holdouts partitioned via `StratifiedGroupKFold` ensuring homologous clusters reside strictly on either the training or testing partition.
- Pfam domains mapped via HMMER3 (`hmmsearch`) against Pfam-A (646 families identified).

### 2.9. Machine Learning Pipeline
XGBoost classifiers and regressors optimized with FLAML:
- Each served model is searched over one fixed set of 586 columns: 400 dipeptide-composition (DPC) features, 147 Composition–Transition–Distribution (CTD) features, and 39 physicochemical descriptor and amino-acid composition columns. The blocks are unioned rather than compared, leaving the AutoML search to weight them. The 320-dimensional ESM-2 embedding is **not** part of this set — it enters only the feature-block comparison that exposes shortcut learning, and no served model is built on it.
- Hyperparameter tuning optimizes balanced objective loss functions preserving probability calibration.
- Class balancing is applied to the training split only, in three stacked stages: Tomek-link cleaning drops the majority-class member of each pair of opposite-class mutual nearest neighbours (at most 0.32% of training rows at this prevalence); random undersampling then caps the majority class at 10 negatives per positive, deliberately short of parity because the decoy pool is the evidence separating a real peptide from a shuffled string; `scale_pos_weight` is recomputed on the surviving rows. The holdout is never resampled. Because the cap is per positive row, its cost falls hardest on the rarest tasks: across the 23 pathogen-specific endpoints, 865,569 of the 1,008,789 training rows otherwise available are discarded (mean 13.9% retained, median 7.8%), ranging from 1.7× fewer rows for *E. coli* MIC (3,111 positives) to 38.8× fewer for *E. cloacae* MIC (127 positives) — the sparsest endpoints lose the most decoy evidence, not the least.
- The 23 pathogen-specific classifiers (trained and quality-gated, but withdrawn from service — see §3.9) are scored at a cutoff calibrated out-of-fold on the training portion alone — every training row scored by a grouped fold model that did not see it, pooled, then the $F_1$-maximizing cutoff taken from that pool, never from the holdout whose $F_1$ is reported. Calibrated cutoffs span $\tau = 0.414$–$0.784$. The general antibacterial classifier and all external-tool comparisons stay at the conventional $\tau = 0.50$.
- Statistical significance is assessed via 100-resample bootstrap 95% confidence intervals against a null of 20 shuffled-label refits, with Welch's t-test or Kruskal–Wallis selected by a normality check on both distributions. Classifiers are rejected unless holdout ROC-AUC ≥ 0.75, the bootstrap lower bound ≥ 0.65, the mean y-randomized ROC-AUC ≤ 0.60, and p ≤ 0.05; regressors are gated on $R^2 \ge 0.30$ instead.
- Applicability domain is parameterized via 5-nearest-neighbor Euclidean distance in standardized feature space (flagging test queries > 3 SDs from training mean).

### 2.10. Peptide–Antibiotic Combination Assay Curation
An initial extraction of 5,507 experimental checkerboard combination assays from DBAASP was filtered using automated quality criteria: entries with missing FICI, peptides < 5 amino acids, or unresolvable bacterial species were excluded, and all records reporting both individual and combination MICs were cross-checked against the theoretical definition ($\text{FICI} = \text{MIC}_{\text{comb}}^{\text{pep}}/\text{MIC}_{\text{alone}}^{\text{pep}} + \text{MIC}_{\text{comb}}^{\text{abx}}/\text{MIC}_{\text{alone}}^{\text{abx}}$), discarding 654 records exhibiting > 25% mathematical discrepancy or missing single-agent controls. This yielded a rigorously audited benchmark dataset of 4,853 experimental synergy measurements (2,394 synergistic at $\text{FICI} \le 0.5$, 2,459 non-synergistic). These curated measurements are released as a benchmark dataset for downstream method development; sAMPle does not deploy a synergy predictor, as models trained on this set did not meet the held-out validation thresholds required for release.

### 2.11. Web Server Architecture, Redis Checksum Caching, and Asynchronous Prediction Worker
Built with FastAPI, Uvicorn, Jinja2, TailwindCSS, and SQLAlchemy ORM backed by SQLite (with automatic versioned `schema_migrations` executed on startup):
- **Asynchronous Task Architecture:** Heavy compute tasks (ESM-2 embedding generation and ML scoring for the general antibacterial classifier, the one bioactivity endpoint currently served) are decoupled from the HTTP cycle via a dedicated worker process (`sample.worker`). Submissions are assigned UUIDs and enqueued (Redis/Celery with automated SQLite fallback), allowing the web interface to display non-blocking real-time status transitions from `PENDING` to `SUCCESS`.
- **Redis SHA-256 Checksum Cache (Startup-Only Reset):** Deterministic compute results—peptide-level ADMET/annotator profiles, multi-peptide batch annotations (keyed per sequence and tool flags), ML predictions (keyed per model fingerprint and sequence), and uploaded PDF extractions (keyed on raw PDF byte digests, bypassing stages 1–5 on cache hits while still refreshing live database matches)—are stored in an isolated Redis namespace (`sample:cache:*`, DB `/2`) with no TTL expiration and flushed strictly on FastAPI application restart.
- **Role-Based Community Curation & Account Security:** Contributor registration enforces case-insensitive cross-table uniqueness of usernames and email addresses across contributors and administrators, 24-hour single-use STARTTLS email activation links, Cloudflare Turnstile verification, and One-Time Password (OTP) email recovery with mandatory password change on first login.
- **Search Services:** Local NCBI BLAST+ (`blastp-short`), HMMER3 (`hmmsearch`) against 646 Pfam-A defense domains, and 320-dimensional cosine vector search.
- **Curated Provenance:** External DOIs resolved to publisher journal pages; patent disclosures resolved to Google Patents.
- **3D Visualization:** Client-side Mol* and 3Dmol.js rendering AlphaFold structures with pLDDT confidence coloring.
- **Interactive Explore UMAP Overlay:** Plotly.js WebGL explorer over all 55,879 peptides with target/potency filtering, PNG/SVG/PDF export, and out-of-sample custom FASTA projection via ESM-2 kNN barycentric interpolation.
- **OpenAPI REST API:** OpenAPI/Swagger documented endpoints (`/api/v1`) for programmatic batch retrieval, annotation, and prediction.
- **Organism-Specific Potency Regression (135-Cohort Benchmark, $R^2 \ge 0.50$ Gate):** Default `xgboost.XGBRegressor` models (no hyperparameter tuning, 586 sequence features) were evaluated under 40% CD-HIT cluster-aware 80/20 splitting across all 135 unit-pure, metric-pure `(organism, metric, unit)` cohorts with $\ge 80$ unique sequences (median holdout $R^2 = 0.064$, median Spearman $\rho = 0.419$, median y-randomization $R^2 = -0.425$; full metrics in `paper/supplementary_organism_regression_metrics.csv` and `figures/18_organism_regression_metrics.png`). Only the 4 models passing strict reliability validation ($R^2 \ge 0.50$, 95% bootstrap CI lower bound $\ge 0.10$, y-randomization $R^2 \le 0.10$, $p < 0.05$) are served in `/targets/models`, Biological Targets model buttons, `/models`, and `sample-amp-pred`, outputting both raw value and molar potency ($-\log_{10}[\text{M}]$) with standardized 5-NN Applicability Domain.
- **ADMET & Proteolytic Stability (`sample-cleaver` v3.0) & Expression Wizard:** Integrated [sample-cleaver](https://github.com/omixlab/sample-cleaver) under `/admet` (SVR-RBF half-life across 6 physiological media, 38 ExPASy PeptideCutter + 8 MEROPS proteases, OECD AD, and ADMET profiling) and restored the streamlined Expression Wizard under `/express` (gene engineering, codon optimization, CAI/MPEPE *E. coli* yield analysis, and 5'/whole-construct mRNA folding, without ColabFold modeling).
- **Biological Targets Anomaly Filtering:** Users can exclude Isolation Forest anomaly-flagged sequences across `/targets`, `/targets/detail`, exports, and within-unit SAR reports/plots.
- **5-Year Maintenance Commitment:** Hosted at https://sample-database.com.br with mobile and tablet responsive layouts.

### 2.12. Unsupervised Anomaly Detection
An unsupervised Isolation Forest algorithm fitted across all 110,945 records on a joint 361-feature matrix — 13 physicochemical descriptors, 28 amino-acid composition features (single-residue and residue-group frequency spectra), and the 320 dimensions of the ESM-2 embedding — detects atypical sequences (`contamination='auto'`). Because the forest draws its split feature uniformly at random, the embedding accounts for 88.6% of split decisions; the per-block composition is recorded in the run's report, and `--esm-components N` reduces the embedding block to N principal components when a more even balance is wanted. Anomalies are surfaced on detail cards as quality caveats and can be excluded via `--filter-anomalies`.

---

## 3. Results

### 3.1. Corpus Composition and Functional Distribution
The release comprises **110,945 total records**: **55,879 unique curated bioactive peptides** and 55,066 matched decoy sequences, encompassing **225,858 distinct bioactivity measurements** across pathogens, cancer cell lines, and control tissues (Figure 1). That count is the released activity table (`activities.csv`), which retains every harmonized measurement, including those whose peptide is not itself a released entry; the queryable database and REST API expose the 204,370 of them that attach to a peptide record, so the two figures differ by construction rather than by loss.

By provenance, 50,744 peptides were imported from consensus biological databases and recorded as such, while **5,135** carry a literature or patent citation of their own: 5,027 from peer-reviewed text mining alone, 82 from patent specifications alone, and 26 supported simultaneously by both (50,744 + 5,135 = 55,879; equivalently 5,053 literature-supported and 108 patent-supported). Those 5,135 are the only entries put through novelty adjudication, and §3.2 resolves them.

A total of 23,646 curated peptides carry quantitative experimental bioactivity measurements in the database. Because antimicrobial peptides are frequently multi-functional, individual peptides frequently span multiple activity categories:
- Antibacterial: 17,495 unique peptides (168,943 measurements);
- Antifungal: 5,245 unique peptides (20,926 measurements);
- Anticancer: 7,502 unique peptides (17,270 measurements);
- Antiviral: 351 unique peptides (551 measurements);
- Antiparasitic: 308 unique peptides (744 measurements);
- Other: 4,332 unique peptides (17,424 measurements).
The remaining 32,233 peptides in the curated corpus represent qualitative AMP entries, natural defense sequences, or structural records from precursor databases without parsed quantitative MIC concentration assays.

Source database distribution (Figure 2): dbAMP 3.0 (32,958), DRAMP 5.0 (31,255), DBAASP (16,754), CAMP (16,136), AntiCP2 (4,709), APD3 (3,306).

![**Figure 1.** Sequences and bioactivity measurements across functional classes.](figures/01_sequences_and_activities_per_group.png)

![**Figure 2.** Peptide contribution across integrated precursor databases.](figures/02_peptides_per_source_database.png)

### 3.2. Literature Growth Dynamics and Novel Mining Yield
Literature output surged past 500 new peptides per year in 2005, peaking at 1,238 in 2018 (Figure 14). Over the past decade, output sustained between 600 and 1,200 novel peptides annually.

Cross-database intersection analysis reveals significant sequence redundancy across legacy databases (Figure 15). Against that background, sAMPle's literature and patent mining engines surfaced **830 adjudicated-novel peptides** absent from all six precursor repositories.

Three counts describe this mined fraction and they are nested rather than alternative, so the set differences are worth stating explicitly. Of the 5,135 peptides carrying a citation of their own, 3,436 are *also* catalogued in at least one of the six repositories — the citation simply names the paper a known peptide came from — leaving **1,699** that no repository holds. That 1,699 is what bare set membership yields, and it is not the novelty claim: absence of a string from the catalogue is not absence of the peptide from the literature. Each of the 1,699 is therefore graded against the integrated catalogue and the primary text, resolving into **830** adjudicated-novel sequences, **605** whose extracted name or citation identifies an already-described peptide no repository indexes, and **264** recorded as unverifiable — a sequence carrying an ambiguity code, one shorter than the length at which absence is informative, a fragment or flanking-text variant of a catalogued entry, or one whose extracted name identifies a different peptide (830 + 605 + 264 = 1,699). The membership test therefore overstates novelty about twofold, which is why 830 rather than 1,699 is the published figure.

![**Figure 14.** Annual publication trajectory of newly discovered bioactive peptides.](figures/14_literature_growth.png)

![**Figure 15.** Sequence overlap across six integrated precursor databases.](figures/15_database_overlap.png)

![**Figure 11.** Peptide provenance and sequence novelty.](figures/11_provenance_and_novelty.png)

### 3.3. Peptide Family Landscape and Sequence Diversity
Pfam-A profiling anchored 14,544 peptides (26.0% of the active corpus) to 646 distinct Pfam families (Figure 4), comprising 218 singleton families and 428 multi-member families. Dominant families include Defensin_beta_2 (PF13841, 746 members), Gamma-thionin (PF00304, 709), Thaumatin (PF00314, 706), FSAP signal propeptide (PF03032, 692), Antimicrobial_2 (PF08023, 578), Cyclotide (PF03784, 516), Defensin_beta (PF00711, 473), and Cathelicidin (PF00666, 193).

Of the peptides lacking Pfam domain hits, 38,064 were grouped using CD-HIT into 20,763 near-identity clusters at ≥ 80% identity and coverage (2,428 multi-member families), while 3,271 represent sequence singletons possessing neither Pfam domain hits nor clustering partners (14,544 + 38,064 + 3,271 = 55,879 total curated peptides).

![**Figure 4.** Top Pfam families represented in sAMPle.](figures/04_top_pfam_families.png)

![**Figure 5.** Proportion of active peptides assigned to Pfam families, clusters, and singletons.](figures/05_family_assignment_pizza.png)

### 3.4. Physicochemical Landscape and Structural Embeddings
Across the 55,879 curated peptides, median values are: net charge at pH 7.4 of +2.61 (IQR: 0.05 to +4.94), isoelectric point (pI) of 9.84 (IQR: 7.55 to 11.65), molecular weight of 2,248.5 Da (IQR: 1,478.9 to 3,782.8 Da), and partition coefficient log P of **-7.20** (Figure 12).

2D UMAP projection of ESM-2 contextual embeddings and biophysical features achieves a neighborhood trustworthiness of 0.926 ($k=15$, sample size 3,000; Figure 13).

![**Figure 12.** Physicochemical property distributions across major bioactivity classes. Boxes give the interquartile range and median; whiskers follow the Tukey convention. Each panel's vertical axis is clipped to that descriptor's Tukey fence (Q1 − 1.5·IQR to Q3 + 1.5·IQR), so whiskers reaching beyond it are cut off — these descriptors have tails long enough (log P to −150) that an unclipped axis compresses every box to a line.](figures/12_descriptor_boxplots.png)

![**Figure 13.** UMAP structural landscape of 55,879 bioactive peptides.](figures/13_umap.png)

### 3.5. Isolation Forest Identifies Mechanistic Outliers
Unsupervised Isolation Forest flagged **6,224 sequences (5.6% of release records)** as significant anomalies (anomaly score < 0). Against the non-anomalous remainder, anomalies show a median net charge at pH 7.4 of +4.99 (IQR: +1.99 to +7.99) versus +1.99 (IQR: -0.01 to +3.97), a median isoelectric point of 11.50 (IQR: 9.54 to 12.81) versus 9.70 (IQR: 6.53 to 11.29), median hydropathy of -0.76 versus -0.26, and a median Boman index of 2.32 versus 1.59 (all $p < 10^{-15}$, Mann–Whitney U-test) — reflecting poly-cationic synthetic constructs and proline-rich peptides. Length is not the discriminant: median 19 residues among anomalies versus 20 among the rest.

### 3.6. Exposing Shortcut Learning: Shuffled Decoys vs. Real Peptides
In controlled benchmarks evaluating feature blocks against length- and composition-matched shuffled decoys (40% CD-HIT split), ESM-2 embeddings achieved a near-perfect holdout ROC-AUC of **0.9999** (95% CI [1.000, 1.000]) and PR-AUC of **0.9995** on antibacterial prediction (0.980 precision, 0.992 recall), and ROC-AUC **0.9999** / PR-AUC **0.9987** on anticancer prediction. Conversely, physicochemical descriptors and composition features reached ROC-AUCs of only 0.660 and 0.584 on antibacterial, and 0.615 and 0.577 on anticancer data.

This demonstrates that deep neural language models memorize non-natural higher-order n-gram transitions created by random sequence permutation, establishing the necessity of sAMPle's adversarial hard negatives and experimentally measured sub-threshold biological controls.

### 3.7. Benchmarking Against External Predictors
We benchmarked sAMPle's FLAML-searched antibacterial classifier against four established predictive algorithms: Macrel, AMPlify, AMPidentifier, and amPEPpy on a reproducible random holdout sample (N = 1,000, seed 0, 40% sequence-identity cutoff; Table 2, Figure 16). Sequences unhandled by reference tool input parsers were filtered, yielding n = 967 valid evaluation sequences for Macrel, AMPlify, and AMPidentifier (126 active AMPs, 841 negatives; 13.03% positive prevalence) and n = 968 for amPEPpy. Both sAMPle and all reference predictors were evaluated at the standard operational decision cutoff of 0.50, alongside threshold-free ranking metrics (ROC-AUC and Precision-Recall AUC).

**Table 2. Head-to-head benchmarking of sAMPle against external state-of-the-art predictors on identical held-out sequences (40% sequence-identity cutoff).** Values in brackets indicate bootstrap 95% confidence intervals; Δ denotes sAMPle minus reference tool. Both sAMPle and reference models operate at the standard 0.50 decision threshold under realistic biological class imbalance (13.0% positive prevalence). Specificity is derived exactly from accuracy, recall and prevalence, since the benchmark record stores only its bootstrap interval.
| Reference Comparison | Metric | sAMPle [95% CI] | Reference Tool [95% CI] | Difference (Δ) |
|---|---|---|---|---|
| **vs. Macrel** (n = 967) | ROC-AUC | **0.933** [0.917, 0.952] | 0.887 [0.857, 0.913] | **+0.046** |
| | PR-AUC | **0.696** [0.614, 0.772] | 0.585 [0.500, 0.670] | **+0.110** |
| | Accuracy | **0.903** [0.887, 0.918] | 0.821 [0.794, 0.845] | **+0.082** |
| | Precision | **0.629** [0.552, 0.704] | 0.406 [0.340, 0.457] | **+0.223** |
| | Recall | 0.619 [0.552, 0.704] | **0.802** [0.733, 0.870] | −0.183 |
| | Specificity | **0.945** [0.930, 0.960] | 0.824 [0.793, 0.851] | **+0.121** |
| | F1-score | **0.624** [0.568, 0.687] | 0.539 [0.469, 0.589] | **+0.085** |
| | MCC | **0.568** [0.509, 0.639] | 0.482 [0.416, 0.541] | **+0.087** |
| **vs. AMPlify** (n = 967) | ROC-AUC | **0.933** [0.917, 0.952] | 0.907 [0.884, 0.930] | **+0.026** |
| | PR-AUC | **0.696** [0.614, 0.772] | 0.607 [0.514, 0.701] | **+0.089** |
| | Accuracy | **0.903** [0.887, 0.918] | 0.665 [0.634, 0.699] | **+0.238** |
| | Precision | **0.629** [0.552, 0.704] | 0.275 [0.232, 0.317] | **+0.354** |
| | Recall | 0.619 [0.552, 0.704] | **0.960** [0.920, 0.989] | −0.341 |
| | Specificity | **0.945** [0.930, 0.960] | 0.621 [0.590, 0.659] | **+0.324** |
| | F1-score | **0.624** [0.568, 0.687] | 0.428 [0.373, 0.478] | **+0.196** |
| | MCC | **0.568** [0.509, 0.639] | 0.393 [0.346, 0.436] | **+0.175** |
| **vs. AMPidentifier** (n = 967) | ROC-AUC | **0.933** [0.917, 0.952] | 0.881 [0.844, 0.904] | **+0.052** |
| | PR-AUC | **0.696** [0.614, 0.772] | 0.549 [0.459, 0.631] | **+0.146** |
| | Accuracy | **0.903** [0.887, 0.918] | 0.615 [0.588, 0.645] | **+0.288** |
| | Precision | **0.629** [0.552, 0.704] | 0.246 [0.213, 0.281] | **+0.383** |
| | Recall | 0.619 [0.552, 0.704] | **0.944** [0.911, 0.988] | −0.325 |
| | Specificity | **0.945** [0.930, 0.960] | 0.566 [0.536, 0.596] | **+0.379** |
| | F1-score | **0.624** [0.568, 0.687] | 0.390 [0.346, 0.433] | **+0.234** |
| | MCC | **0.568** [0.509, 0.639] | 0.344 [0.305, 0.387] | **+0.225** |
| **vs. amPEPpy** (n = 968) | ROC-AUC | **0.933** [0.915, 0.951] | 0.836 [0.796, 0.872] | **+0.096** |
| | PR-AUC | **0.694** [0.612, 0.771] | 0.483 [0.384, 0.573] | **+0.211** |
| | Accuracy | **0.902** [0.882, 0.919] | 0.602 [0.572, 0.635] | **+0.300** |
| | Precision | **0.624** [0.542, 0.699] | 0.237 [0.204, 0.274] | **+0.387** |
| | Recall | 0.619 [0.547, 0.704] | **0.929** [0.881, 0.963] | −0.310 |
| | Specificity | **0.944** [0.927, 0.957] | 0.553 [0.527, 0.589] | **+0.391** |
| | F1-score | **0.622** [0.553, 0.688] | 0.378 [0.334, 0.424] | **+0.244** |
| | MCC | **0.565** [0.492, 0.640] | 0.324 [0.279, 0.369] | **+0.241** |

*Note:* sAMPle separates decisively from the empirical y-randomization chance null baseline ($p = 2.10 \times 10^{-25}$, Welch's t-test; empirical null mean ROC-AUC = 0.530). The four reference tools are the more sensitive predictors at the shared 0.50 cutoff (recall 0.802–0.960 against sAMPle's 0.619) and pay for it in specificity (0.553–0.824 against 0.945) and accuracy (0.602–0.821 against 0.903); $F_1$ and MCC summarize that trade, and sAMPle leads on both. Bootstrap 95% confidence intervals for ROC-AUC and PR-AUC still overlap between sAMPle, AMPlify and Macrel, so the PR-AUC margin (+0.089 to +0.211) is a consistent point-estimate advantage rather than a separation established at 95% confidence; the MCC margin (0.568 against 0.324–0.482) is the wider one.

![**Figure 16.** Six-panel comparison of sAMPle against Macrel, AMPlify, AMPidentifier, and amPEPpy across ROC-AUC, Accuracy, Precision, Recall, $F_1$-score, and Matthews correlation coefficient (MCC) on strictly partitioned held-out peptides ($n=967$ to $968$, 40% sequence-identity cutoff) with 95% bootstrap confidence intervals. All predictors operate at the standard 0.50 decision threshold under biological class imbalance (13.0% positive prevalence).](figures/16_benchmark_vs_external_tools.png)

### 3.8. Stratified Negative-Stratum Ablation
To verify that sAMPle does not rely on trivial physicochemical shortcuts across its negative classes, model specificity and false-positive rates were evaluated across each negative stratum on held-out test sequences ($N=13,188$):
- **Filtered Swiss-Prot Non-AMP Fragments ($n=500$):** Specificity = **0.998** (False Positive rate = 0.002, Mean Probability = 0.053). The model decisively rejects natural non-antimicrobial sequences with near-zero false alarms.
- **Adversarial Hard Negatives ($n=500$):** Specificity = **0.982** (False Positive rate = 0.018, Mean Probability = 0.080). Even when faced with challenging decoys designed to mimic real AMPs in charge (≥ +2) and hydrophobicity (≥ 0.30), the model maintains an exceptionally high 98.2% specificity.
- **Composition-Matched Shuffled Sequences ($n=500$):** Specificity = **0.934** (False Positive rate = 0.066, Mean Probability = 0.168).
- **Authentic Active Positives ($n=500$):** Sensitivity (Recall) = **0.502** at the uncalibrated 0.50 threshold (Mean Probability = 0.490; full-spectrum ROC-AUC = 0.861–0.911).

This ablation directly proves that sAMPle has learned genuine antimicrobial sequence motifs rather than relying on cationic charge or hydrophobic fraction heuristics.

### 3.9. Multi-Target Bioactivity and Pathogen-Specific MIC Models: Evaluation and Withdrawal
sAMPle trained pathogen-specific potency classifiers across every organism for which the corpus holds enough measured activity to support one. The rollout attempted 33 namespaces; 24 passed the statistical quality gate described above — the general antibacterial classifier and 23 pathogen-specific MIC/MBC/IC50 classifiers — and nine failed it outright.

The nine that failed the gate are as informative as the ones that passed it. Eight were continuous potency regressions, and every one failed, with held-out $R^2$ between −0.11 and 0.17 against the 0.30 required: predicting a numeric MIC from sequence alone is a materially harder problem than ranking actives against inactives, and on this corpus it is not yet solved at a standard worth serving. The ninth was the general anticancer classifier (ROC-AUC 0.609).

Passing the gate is necessary but not sufficient, and the 23 pathogen-specific classifiers are the case that separates the two. Held-out ROC-AUC across them spans 0.873–0.975 with a median of 0.935, and discrimination across the ESKAPE panel runs from 0.873 (*P. aeruginosa* MBC) to 0.956 (*K. pneumoniae* MIC). Every one separates from its own y-randomized null at $p \le 2.3 \times 10^{-8}$, with mean y-randomized ROC-AUC between 0.465 and 0.568 — two endpoints, *E. coli* IC50 and *C. neoformans*, recorded a single shuffled-label repeat at 0.868 and 0.808 respectively, but on 126 and 172 positives one refit carries that much variance, and the gated statistic is the 20-repeat mean, which sits at 0.483 and 0.556. By ranking alone, all 23 are genuine.

Two figures are quoted for the general antibacterial classifier in this work and they describe different evaluation sets. On its own full holdout of 66,675 labelled peptides it reaches ROC-AUC 0.907 [0.902, 0.913]; on the n = 967 external-benchmark cohort of §3.7 — the subsample every reference tool could parse — it reaches 0.933 [0.917, 0.952]. The benchmark cohort is a 1,000-peptide random draw from that same holdout, reduced to the sequences all five predictors accept, so it is both smaller and marginally easier, and the wider interval on the second figure reflects its size. The 0.907 is the number to compare against the pathogen-specific models above; the 0.933 is the one to compare against the external tools.

Calibrated at their own out-of-fold-optimal cutoff ($\tau = 0.414$–$0.784$), the same 23 classifiers deliver precision of 0.019–0.477 against a recall of 0.290–0.857 (median 0.690): the cutoff transfers its recall and loses its precision. This is a prior-shift effect with a specific signature. Each cutoff is calibrated out-of-fold on a training split that random undersampling has fixed at exactly 9.1% positive, while the holdout it is then evaluated against retains the task's natural prevalence of 0.23–5.30%, a prior shift of 1.7× to 38.9×. Precision falls monotonically with that shift (Spearman $\rho = -0.95$ on its logarithm) while recall is unrelated to it ($\rho = 0.00$) — which is what a threshold carried across a change of prevalence does, and not what an undertrained model does.

The mechanism is direct rather than incidental. `scale_pos_weight` is recomputed as n_neg/n_pos on the training split *after* undersampling has already fixed that ratio near 10:1, so it equals the undersampling ratio by construction — exactly 10.0 across all 23 pathogen models — and the fitted loss is therefore effectively balanced (50:50) rather than imbalanced at the task's true prevalence. For a model trained to a balanced loss and deployed at natural prevalence $\pi$, standard prior-shift correction places the raw score level corresponding to equal posterior odds at $\hat p = 1-\pi$: 0.947–0.998 across the 23 tasks, well above every calibrated cutoff of 0.414–0.784. Out-of-fold calibration finds the best threshold the model as trained can offer, but it is calibrated on the same undersampled, effectively-balanced training split rather than on scores at the deployment prior, so it cannot by itself correct a score distribution shaped by the wrong prior during fitting.

Only part of the gap is a thresholding artefact. PR-AUC is a recall-weighted average of the precisions along a model's precision–recall curve, so every curve must contain at least one operating point whose precision is no lower than the PR-AUC itself. For *C. neoformans* that guaranteed point has precision ≥ 0.733 against the 0.039 the calibrated cutoff delivers, and for *E. coli* IC50 ≥ 0.780 against 0.034; those two, with *P. megaterium*, *S. pyogenes* and *E. coli* MBC, are the five endpoints whose PR-AUC exceeds their calibrated precision more than fivefold — mis-thresholded rather than mistrained, and in principle recoverable by recalibrating at the deployment prior rather than the training prior. For the six endpoints whose PR-AUC is itself below 0.10 — *A. baumannii* MBC (0.021), *P. aeruginosa* MBC (0.046), *S. aureus* MBC (0.072), *E. cloacae* MIC (0.073), *E. faecium* MIC (0.075) and *L. monocytogenes* MIC (0.099), between 127 and 324 positives at 0.24–0.60% prevalence — no such point exists, and the ceiling is prevalence rather than the cutoff: at *A. baumannii* MBC's 0.24% prevalence, even perfect recall with a 1% false-positive rate returns a precision of 0.19, and no recalibration changes that. The remaining twelve endpoints already operate close to their own PR-AUC ceiling, with calibrated precision from 0.073 to 0.477 — two of them, *E. coli* MIC (0.477) and *S. aureus* MIC (0.469), within range of the general classifier's own 0.607 — so the 23 are not uniformly unreliable by this account. Sample size is not the discriminant throughout: *E. coli* IC50 holds the highest PR-AUC of all 24 endpoints on the fewest positives of any of them (126), and *C. neoformans* the second highest on 172, with Spearman $\rho$ of just 0.46 between positive count and PR-AUC.

All 23 were withdrawn together rather than served under a model-by-model judgment about which fraction of a pathogen-specific prediction to trust. A quality-gated ranking is not the same claim as a calibrated operating point, and only the latter is safe to serve as an accept/reject answer for a single organism; a table that reported five mis-thresholded, six prevalence-limited and twelve partially reliable endpoints side by side would still be read by a user as "sAMPle predicts *X*," which is not a claim we can defend uniformly today. On 2026-11-25 all 23 pathogen-specific classifiers were withdrawn from the web portal and REST API and moved to the retired-model tree; only the general antibacterial classifier (§3.7) remains served. This is the same standard FICI synergy prediction was held to and failed earlier in this project: passing the statistical quality gate is not automatically a license to serve. The analysis above is retained as the record of why, not as a description of the platform's current predictions; recalibrating the five mis-thresholded endpoints at the deployment prior is the concrete path back to service we have not yet taken.

### 3.10. Target-Centred Analysis and Structure–Activity Reporting

A peptide-centred database answers "what does this peptide do". The question a medicinal chemist
more often brings is the inverse — "what works against this organism, and what do the things that
work have in common" — and answering it requires the corpus to be addressable by target. sAMPle
exposes a target-centred view over the same measurements, covering the **2,049** organisms and
cell lines the corpus holds at least one measurement for.

That figure is a consolidation, not a count of strings. The activity table stores 7,663 distinct
`target_organism` values, because a named strain is recorded under its own name: listing them raw
put *Escherichia coli* ATCC 25922 (9,065 measurements) above *Escherichia coli* itself (4,432),
so the strain outranked the species it belongs to. Named strains are folded into the organism
they extend. Of the 7,663 stored names, 7,335 carry at least one measurement whose assay metric is
recorded rather than a placeholder; the rest are excluded from the target views, exports and SAR
cohorts. Those 7,335 resolve into 2,049 targets — *E. coli* covering 523 of them.
The fold is by name rather than by taxon deliberately: every human cell line shares taxon 9606,
so a taxonomic rollup would collapse HeLa, MCF-7 and A549 into a single *Homo sapiens* row and
destroy exactly the distinction an anticancer query depends on.

For any target, the peptides measured against it are ranked by potency, reported concentration,
length or assay type and exported whole as JSON, CSV or FASTA. On that cohort the platform
computes a structure–activity report: each descriptor is rank-correlated (Spearman) against
activity, Benjamini–Hochberg adjusted across the descriptor set, and reported with its median
value in each activity quartile — the quartiles being what exposes a relationship that holds only
at one end of the range. Each descriptor plots as a scatter with a least-squares trend, marginal
histograms of both distributions, and a standardized (*z*-score) axis, downloadable as PNG, TIFF,
SVG or PDF.

**Two filters are mandatory, for a reason that is a finding in itself.** A report is computed
only once an assay metric *and* a reported unit are chosen. Pooling assay types correlates an MIC
against an IC50; pooling units is worse, because the obvious remedy — normalising to molar
potency — divides a mass concentration by molecular weight, itself one of the descriptors under
test. The artifact is measurable: the ratio between molar and reported value is exactly 1 for µM
measurements but spans 0.048 to 13.3 across µg/mL ones, and molecular weight's correlation with
antibacterial activity against *E. coli* accordingly reads $\rho = +0.200$ on the µg/mL cohort
against $\rho = +0.072$ on the µM one. Nearly two thirds of the apparent molecular-weight effect
is the unit conversion rather than the chemistry.

![**Figure 18.** Structure–activity relationships recovered by the target-centred module are
specific to the target, not to the corpus. Each panel plots one physicochemical descriptor
against measured activity (−log10 of the MIC in µM, so higher is more potent) for every released
peptide with a comparable measurement, with a least-squares trend (dashed) and the median
descriptor value within each activity quartile (points). Rows cross two descriptors with two
organisms, which is what makes the contrast visible: net charge at pH 7.4 tracks activity against
the Gram-negative *E. coli* (**A**, $\rho$ = +0.331) but barely moves against the Gram-positive
*S. aureus* (**B**, +0.085), while logP does the opposite (**C**, +0.075; **D**, +0.250). The
pattern is the one the two cell envelopes predict — long-range electrostatic attraction to an
anionic outer leaflet for the Gram-negative, partition into the membrane through a thick
peptidoglycan wall for the Gram-positive — and it is recovered from the curated corpus without
any mechanistic input. Figures of this kind are produced for any target and descriptor by the
platform itself.](figures/18_sar_by_pathogen.png)

What survives that control is interpretable and target-specific:

| Target (assay, unit) | Leading descriptor | $\rho$ | Peptides |
|---|---|---|---|
| *E. coli* (MIC, µM) | Net charge (pH 7.4) | +0.331 | 6,211 |
| | Isoelectric point | +0.286 | |
| | Cationic residue fraction | +0.260 | |
| *S. aureus* (MIC, µM) | Anionic residue fraction | −0.265 | 5,618 |
| | logP | +0.250 | |
| | Hydrophobic residue fraction | +0.208 | |
| HeLa (IC50, µM) | Hydrophobicity (Kyte–Doolittle) | +0.272 | 262 |
| | Boman index | −0.236 | |
| | Hydrophobic residue fraction | +0.171 | |

All values shown satisfy *q* ≤ 0.05 after Benjamini–Hochberg adjustment across the 15 descriptors
tested. Against *E. coli*, cationic character dominates, consistent with electrostatic attraction
to the anionic lipopolysaccharide outer leaflet. Against *S. aureus* the ordering changes —
hydrophobicity and partition lead while net charge recedes — consistent with a thick Gram-positive
peptidoglycan wall in which partition into the membrane matters more than long-range attraction
to it. Against HeLa, hydrophobicity leads with the Boman index negative, the signature of lytic
rather than receptor-mediated cytotoxicity. That the same pipeline recovers three different and
mechanistically coherent orderings from one corpus is the strongest evidence that the
target-centred view reports biology rather than curation artifacts.

These are correlations across a curated literature cohort, not a causal model, and the interface
says so where it reports them: the peptides measured against any one target are whatever was
published. The reader also chooses how repeats collapse into the one row per peptide a
correlation requires — by sequence, merging records holding the same peptide under different
identifiers, or by released record — because which is the right unit of analysis depends on the
question rather than on the database's internal keys.

### 3.11. Web Platform, Interactive Visualizations, and Usability
The sAMPle knowledgebase is freely accessible at https://sample-database.com.br, with no software installation required.

Peptides are reached either by searching or by target. The Explore dashboard combines free-text, identifier and sequence queries with faceted filters over activity class, target organism, assay type and reported unit, alongside four sequence-search modes: regular-expression motif search, local NCBI BLAST+, HMMER3 scans against the derived sAMPle family HMM profiles, and ESM-2 embedding similarity search. Results are paginated, and any result set can be downloaded whole as JSON or FASTA rather than copied a page at a time. The complementary Biological Targets view inverts the query: it lists the 2,081 organisms and cell lines the corpus holds a measurement for, each carrying its named strains, and for any one of them ranks every peptide tested against it by potency, reported concentration, length or assay type, exportable as JSON, CSV or FASTA. On that cohort the portal computes a structure–activity summary on request: each peptide's descriptors ranked against its mean activity by Spearman correlation — repeats averaged on the activity scale, which for a concentration is their geometric mean, over a cohort the reader collapses either by sequence or by released record —, Benjamini–Hochberg adjusted across the descriptor set, with per-quartile medians and a downloadable plot per descriptor (PNG, TIFF, SVG or PDF). As established in §3.10, both an assay metric and a reported unit are required before computing a report to eliminate mass-to-molar molecular-weight conversion artifacts.

A peptide's own page carries its sequence and modifications, the descriptor set, its measured activities with normalized potencies, its family and Pfam assignment, and a Mol* viewer rendering the ColabFold model coloured by per-residue pLDDT confidence beside the structure-derived secondary structure, Ramachandran geometry and disorder estimates. Provenance resolves outward: literature citations link to publisher DOIs and patents to Google Patents, never to an internal identifier.

Prediction is served asynchronously. A sequence submitted through the web form or the REST API is validated, queued, and scored by a background worker (`sample.worker`), the browser polling a status endpoint from `PENDING` to `SUCCESS` until the calibrated probability and conformal interval are ready. The one served bioactivity endpoint is the general antibacterial classifier, for the calibration reasons in §3.9. Bulk access needs no scraping: a Datasets portal offers the tabular releases, the SQLite knowledgebase, FASTA catalogues and the 584.13 MB multi-modal archive as direct downloads, and a versioned, OpenAPI-documented REST API (`/api/v1`) exposes the same collections programmatically. The interface is responsive to phone width and follows the reader's light or dark colour-scheme preference, including the embedded API documentation. The authors commit to maintaining the platform for a minimum of five years.


---

## 4. Discussion
Automated extraction of biomedical data has reached a pivotal juncture. While large language models present unprecedented natural-language fluency, their unconstrained deployment in biocuration carries substantial risks of error propagation — as our independent 147-document source-PDF audit confirms. By pairing deterministic candidate discovery, Docling table reconstruction, and LangExtract character-offset grounding with deterministic unit-coherence rules, conservative per-field review, and an evidence-first human curation workflow reporting verification per record, sAMPle establishes a transparent, auditable paradigm for continuous biocuration.

A second central contribution is exposing shortcut learning in peptide machine learning: ESM-2 embeddings achieve an ROC-AUC of 0.9999 when classifying authentic peptides against shuffled decoys, revealing that language models detect grammatical regularities of synthetic generators rather than functional antimicrobial motifs. By introducing adversarial hard negatives and experimentally measured sub-threshold potency controls under strict 40% sequence-identity partitioning, sAMPle provides a benchmark that measures authentic therapeutic generalization.

Finally, while sAMPle currently incorporates 830 newly mined peptides not present in precursor databases, its primary scientific value lies not merely in sequence aggregation, but in providing an open, reproducible biocuration infrastructure that bridges literature text-mining, structural modeling, and multi-activity prediction. The inclusion of a unified multi-modal archive (`sample_records_json_pdb_sdf.zip`) containing individual JSON records alongside AlphaFold2 PDB coordinates and RDKit SDF conformers empowers offline machine-learning workflows without external dependencies, while the asynchronous worker engine ensures reliable online execution.

---

## 5. Conclusion
sAMPle provides a continuously extensible, transparent, and statistically validated knowledgebase bridging the divide between literature mining and predictive peptide engineering. By aggregating 55,879 curated peptides, 225,858 bioactivity measurements, patent dark data, and structural confidence profiles into an open platform, sAMPle establishes a new benchmark for biocuration integrity in the era of automated biomedical text mining.

---
*Funding: This work was supported by the Coordenação de Aperfeiçoamento de Pessoal de Nível Superior (CAPES), the Conselho Nacional de Desenvolvimento Científico e Tecnológico (CNPq), and the Fundação de Amparo à Pesquisa do Estado do Rio Grande do Sul (FAPERGS). This work was carried out with support from Lacuna Fund and Wellcome.*

*Conflict of interest statement: None declared.*

*Code and Data Availability: The entire sAMPle codebase, web server, and extraction scripts are freely available on GitHub (https://github.com/firas-bioinfo/sAMPle). The source code of the extraction pipeline is available at https://github.com/omixlab/sample-database/. The release is permanently archived on Zenodo (https://doi.org/10.5281/zenodo.14885834) as a single versioned artifact: release **v1.0.0** holds 105,044 files totalling 12.53 GB (7.20 GB compressed) across thirteen declared entries — the SQLite knowledgebase, the raw, enriched and final release trees (harmonized activity tables, physicochemical descriptors, 320-dimensional ESM-2 embeddings, 104,538 PDB and SDF structure files, and the trained models), the matched decoy databases, the unified serialized multi-modal archive (`sample_records_json_pdb_sdf.zip`, 584.13 MB), and the complete source tree with its pinned Conda environment specifications and pipeline Makefile. Each release carries a `VERSION` file, a `MANIFEST.json` enumerating per-entry file and byte counts together with every path removed since the previous build, and a SHA-256 checksum of the tarball; models retired from service are excluded from the published archive rather than shipped unadvertised. All datasets are also accessible via the web portal Datasets tab (https://sample-database.com.br/datasets).*

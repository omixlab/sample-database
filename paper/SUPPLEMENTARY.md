# Supplementary Information

This document supplies the complete methodological, statistical, and architectural specifications referenced in the main manuscript. Every threshold, transformation, resampling schedule, statistical gate, and software parameter documented below matches the executable release pipeline verbatim; module and symbol names are included to support line-level auditing and computational reproducibility across releases.

---

# Supplementary Methods

## Method M1. Sequence canonicalization, deduplication and identifier assignment

Primary amino-acid strings gathered from DBAASP v3 (1), DRAMP 5.0 (2), APD3 (3), dbAMP 3.0 (4), CAMPR4 (5), and automated PDF/literature extraction undergo deterministic whitespace trimming, upper-casing, and validation against the 20 standard proteinogenic IUPAC single-letter residues ($\Sigma = \{\mathrm{A}, \mathrm{C}, \mathrm{D}, \mathrm{E}, \mathrm{F}, \mathrm{G}, \mathrm{H}, \mathrm{I}, \mathrm{K}, \mathrm{L}, \mathrm{M}, \mathrm{N}, \mathrm{P}, \mathrm{Q}, \mathrm{R}, \mathrm{S}, \mathrm{T}, \mathrm{V}, \mathrm{W}, \mathrm{Y}\}$). Sequence deduplication hashes directly on this canonical string so that chemically identical sequences reported across multiple primary repositories collapse into a single canonical peptide entity while preserving full multi-source provenance (database accessions, synonyms, PubMed/DOI bibliographic keys, and activity-level references). Immutable, contiguous primary accessions are assigned across `SAMPLE0000000001`–`SAMPLE0000055879` and preserved across incremental database updates so external DOIs, API URIs, and downstream benchmark splits remain invariant.

Peptides harboring non-canonical monomers (e.g., D-enantiomers, $\beta$-amino acids, ornithine, norleucine), backbone cyclization, lipidic tails, or terminal protecting caps are excluded from sequence-only protein language model parameterization (ESM-2 (6)) and relational regression tables because fixed-alphabet transformers and linear sequence descriptors cannot uniquely encode non-standard stereochemistry or covalent modifications without graph-level atomization. Filtering these records explains the exact numerical partition between the 204,370 canonical measurements modeled downstream and the 225,858 total curated measurements. All excluded records—predominantly contributed by DBAASP v3 (1) and DRAMP (2)—remain distributed intact in the unconstrained release CSV archive (21,488 additional measurements). When structural metadata record terminal amidation, head-to-tail cyclization, or disulfide bridges, explicit valence and mass corrections ($-0.984\,\mathrm{Da}$ for C-terminal amide formation and $-2.016\,\mathrm{Da}$ with concomitant thiol deprotonation shift per disulfide bond) are applied dynamically at inference time (see Method M8).

## Method M2. Assay-metric and reported-unit harmonization

Empirical antimicrobial and cytotoxic concentrations exhibit heterogeneous unit reporting across medicinal chemistry and microbiology literature (`M`, `mM`, `uM`, `nM`, `pM` vs. `mg/mL`, `ug/mL`, `ng/mL`). Before quantitative aggregation or potency transformation, concentrations are harmonized without implicitly bridging the mass/molar dimensional divide (`sample.concentration`). Molar quantities convert strictly within molar space to $\mu\mathrm{M}$ using powers of $10^3$ ($\mathrm{pM} \times 10^{-6}$, $\mathrm{nM} \times 10^{-3}$, $\mu\mathrm{M} \times 1$, $\mathrm{mM} \times 10^{3}$, $\mathrm{M} \times 10^{6}$). Mass-per-volume concentrations convert within mass space to $\mu\mathrm{g/mL}$ ($\mathrm{ng/mL} \times 10^{-3}$, $\mu\mathrm{g/mL} \times 1$, $\mathrm{mg/mL} \times 10^{3}$), and molar equivalence is computed only explicitly downstream as

$$C_{\mu\mathrm{M}} = \frac{10^{3}\, C_{\mu\mathrm{g/mL}}}{\mathrm{MW}}$$

where $\mathrm{MW}$ denotes the peptide molecular weight in $\mathrm{g}\cdot\mathrm{mol}^{-1}$ ($	ext{Da}$). Because $\mathrm{MW}$ enters directly into this denominator, pooling mass-converted measurements with native molar measurements injects negative $\log_{10}(\mathrm{MW})$ variance into the target potency response $p\mathrm{Activity} = -\log_{10}(C_\mathrm{M})$ and generates spurious descriptor correlations (see Method M9). For this reason, both the Biological Targets structure–activity module and all per-organism quantitative XGBoost regression pipelines enforce strict metric purity and unit purity, consistent with established QSAR curation standards (7).

Metric–unit coherence is validated asymmetrically (`sample.strict_schema`). Units dimensionally incompatible with concentration (mass tokens: `Da`, `kDa`, `g/mol`, `amu`; temporal tokens: `s`, `min`, `h`; energetic tokens: `kcal/mol`, `kJ/mol`; sequence lengths: `bp`, `aa`, `residues`, `nt`) are rejected whenever attached to concentration metrics (`MIC`, `MBC`, `IC50`, `LC`, `EC50`). Conversely, valid concentration units attached to open-ended specialized assay descriptors extracted from primary papers (such as `"ATP-based assay for amebic viability"`) are retained to prevent systematic attrition of valid literature measurements. Right- and left-censored inequality bounds (`>`, `>=`, `<`, `<=`) frequently reported at maximum tested concentrations are retained natively as explicit relational operators rather than truncated or replaced with unverified midpoint heuristics.

## Method M3. Aggregation of replicate measurements

When independent experiments yield multiple concentration measurements for a single `(peptide, target_organism, assay_metric, reported_unit)` stratum, replicate reduction is computed on the logarithmic potency scale ($-\log_{10} C$) rather than on raw concentration units (`sample.sar`). Because potency follows a geometric relationship to chemical potential and free energy of membrane partitioning/binding, the arithmetic mean in $-\log_{10}$ space equals the negative decadic logarithm of the geometric mean concentration:

$$\bar{y} = \frac{1}{n}\sum_{i=1}^{n} \left(-\log_{10} C_i\right) = -\log_{10}\left(\prod_{i=1}^{n} C_i\right)^{1/n}.$$

Arithmetic averaging of raw concentrations would disproportionately penalize potent peptides accompanied by a single high-concentration or poorly soluble outlier replicate (e.g., averaging $1\,\mu\mathrm{M}$ and $128\,\mu\mathrm{M}$ gives $64.5\,\mu\mathrm{M}$ rather than the geometric center $11.3\,\mu\mathrm{M}$). Both sequence-level collapse (merging redundant identifiers mapping to an identical amino-acid polymer) and release-record-level collapse are exposed interactively to the researcher so replicate variance across repositories remains transparent.

## Method M4. Negative-class construction

Evaluating antimicrobial peptide classifiers solely against random or trivially distinct protein fragments inflates generalization metrics through composition and length confounding. The sAMPle negative decoy pool (`sample.decoys`) therefore implements three hierarchically graded contrast regimes matching curated UniProtKB/Swiss-Prot reviewed sequences (8):

1. *Composition-matched shuffled sequences*: Uniform random permutations of empirically active AMP sequences that conserve exact residue counts, net formal charge, amino-acid frequencies, and molecular weight while disrupting secondary-structure periodicity (amphipathicity and $\alpha$-helical hydrophobic moments).
2. *Filtered Swiss-Prot fragments*: Length-matched non-AMP proteolytic fragments sampled from UniProtKB/Swiss-Prot reviewed entries (8) after dual exclusion by both controlled keyword identifiers (e.g., `KW-0044 Antimicrobial`, `KW-0800 Toxin`, cytolytic, defense) and free-text nomenclature filters, preventing unannotated defensin-like sequences lacking controlled ontology tags from contaminating the negative class.
3. *Adversarial hard negatives*: Filtered Swiss-Prot fragments constrained to occupy the physicochemical region characteristic of cationic AMPs, enforcing formal net charge $Q_{\mathrm{pH}\,7.4} \ge +2$ counted strictly over Lys and Arg (`AMP_LIKE_MIN_NET_CHARGE`, treating His as uncharged at physiological pH 7.4) and hydrophobic fraction $f_{\mathrm{hydrophobic}} \ge 0.30$ over $\{\mathrm{A},\mathrm{V},\mathrm{I},\mathrm{L},\mathrm{M},\mathrm{F},\mathrm{W},\mathrm{Y},\mathrm{C}\}$ (`AMP_LIKE_MIN_HYDROPHOBIC_FRACTION`).

To guard against false-negative contamination across all three bands, any decoy sharing $\ge 70\%$ global sequence identity with any cataloged active peptide is discarded (`DECOY_POSITIVE_IDENTITY = 0.70`). This near-duplicate removal threshold ($0.70$) is intentionally stricter for negative purging than the $0.40$ homology clustering cutoff used for train/holdout partitioning (Method M5): the former prevents active paralogs from entering the negative class, whereas the latter prevents family-level signal leakage between training and evaluation partitions.

## Method M5. Homology isolation

Sequence-based machine learning models readily memorize peptide scaffolds and close point mutants across random k-fold splits, yielding optimistic holdout accuracy that collapses on novel natural families (7). All cross-validation and holdout splits in sAMPle enforce $40\%$ sequence-identity homology clustering via CD-HIT (9, 10) (`cdhit_40`). Following CD-HIT's exact algorithmic constraints, the *k*-mer word length parameter is matched strictly to the identity band ($w = 5$ for $>0.70$, $w = 4$ for $>0.60$, $w = 3$ for $>0.50$, and $w = 2$ at $0.40$) to guarantee index sensitivity without pruning true homologs. Critically, the minimum clusterable sequence length threshold was reduced from CD-HIT's default of $10$ residues down to $4$ residues, preventing short bioactive motifs (`4–9` aa, which represent a dense clinically relevant sector of the corpus) from bypassing clustering and leaking trivially identical siblings across folds.

CD-HIT clustering was selected over fixed-budget mismatch graphs available elsewhere in the pipeline because finite mismatch budgets fail scale-invariance across broad peptide length distributions: capping mismatches at $m = 6$ causes an effective identity limit of $60\%$ on a 15-mer, $76\%$ on a 25-mer, and $88\%$ on a 50-mer, systematically under-clustering longer host-defense peptides and inflating validation scores through family leakage.

## Method M6. Supervised model training, resampling and statistical gates

Gradient-boosted decision tree namespaces are explored using FLAML (`Fast and Lightweight AutoML` (11)) over `XGBoost` estimators (12) orchestrated in reproducible `scikit-learn` workflows (13) with a fixed deterministic random seed (`42`) and a per-namespace optimization budget of $600\,\mathrm{s}$ (`TIME_BUDGET_SECONDS`), optimizing ROC-AUC (classification) or $R^2$ (regression). Binary activity labels partition quantitative potency cleanly to sharpen boundary supervision: measurements $\le 10\,\mu\mathrm{M}$ constitute high-potency positives (`ACTIVITY_THRESHOLD_UM`), measurements $> 100\,\mu\mathrm{M}$ constitute inactives (`INACTIVE_THRESHOLD_UM`), and intermediate equivocal assays in $(10, 100]\,\mu\mathrm{M}$ are excluded from binary training alongside extreme measurements $> 500\,\mu\mathrm{M}$. Class namespaces require $\ge 25$ positives and task namespaces $\ge 60$ positives (`MIN_POSITIVES_PER_TASK`).

To address severe class imbalance within training folds without contaminating holdout priors, Tomek-link boundary under-sampling (14) removes ambiguous borderline majority instances inside each training split followed by stochastic majority undersampling down to a 10:1 majority-to-minority ratio (`UNDERSAMPLE_MAJORITY_RATIO`). Crucially, stacking an additional `scale_pos_weight` multiplier on top of this already-undersampled training cohort shifts the posterior probability odds away from the natural base rate—the Bayesian prior-shift miscalibration mechanism diagnosed in Section 3.4 of the main manuscript and responsible for withdrawing 23 pathogen-specific classifiers from production service.

All published models undergo multi-stage QSAR statistical gating (7): held-out ROC-AUC $\ge 0.75$ (with 100-resample bootstrap lower $95\%$ CI bound $\ge 0.65$), 20-repeat *y*-randomization null control mean ROC-AUC $\le 0.60$ (15), and normality-selected null-difference hypothesis testing ($p \le 0.05$) using Welch's unequal-variance *t*-test (16) when Shapiro–Wilk normality holds and the rank-based Kruskal–Wallis test (17) otherwise. Quantitative regression tasks additionally require holdout $R^2 \ge 0.30$ (or $R^2 \ge 0.50$, bootstrap CI lower bound $\ge 0.10$, *y*-randomization $R^2 \le 0.10$, and $p < 0.05$ for the stricter per-organism potency benchmark). Chemical applicability domain distance uses standardized 5-nearest-neighbor Euclidean distances in embedding space (`AD_K_NEIGHBORS = 5`), adhering to OECD QSAR validation principles (18).

## Method M7. Uncertainty-gated conformal kNN

To furnish calibrated multi-endpoint functional annotation and quantitative potency estimates without overfitting parametric decision boundaries on sparse taxa, the Annotation Suite employs an exact cosine *k*-nearest-neighbor (`kNN`) predictor operating directly over $L_2$-normalized 320-dimensional `ESM-2` (`esm2_t6_8M_UR50D` (6)) mean-pooled sequence embeddings (`k = 15`, exponential similarity temperature $\tau = 0.05$, minimum neighbor similarity floor $s_{\min} = 0.70$; `DEFAULT_K`, `DEFAULT_TAU`, `DEFAULT_MIN_SIM`). For a query embedding $x$, neighbor weights decay exponentially with cosine distance from the best retrieved match $s_{\max}$:

$$w_i = \exp\!\left(\frac{s_i - s_{\max}}{\tau}\right), \qquad s_i = x^{\top}x_i, \qquad p_i = \frac{w_i}{\sum_{j=1}^{k} w_j}.$$

Epistemic neighborhood support is quantified jointly by weighted mean similarity and Kish's effective sample size (19),

$$n_{\mathrm{eff}} = \frac{\left(\sum_{i=1}^{k} w_i\right)^2}{\sum_{i=1}^{k} w_i^2},$$

allowing the model to abstain explicitly (`out_of_domain` or `abstained_low_support`) whenever similarity or effective neighbor count falls below calibrated reliability tiers, exposing only uncertainty-gated high-trust subsets when full-coverage regression exhibits high dispersion. Aleatoric uncertainty combines locally weighted target dispersion around the neighborhood mean with an explicit minimum floor $\sigma_{\min} = 0.15\,\log_{10}$ units to avoid collapsed intervals in small dense clusters. Distribution-free 90% prediction intervals are generated via split conformal prediction (20, 21) using nonconformity residuals calibrated strictly out-of-fold across 5-fold 40% CD-HIT grouped cross-validation, validated against 20 *y*-randomization permutations (`sample.knn_validation` (15)).

## Method M8. Descriptors, embeddings and three-dimensional structures

Biophysical characterization combines standardized sequence thermodynamics, RDKit topological descriptors, and pretrained language-model representations (`sample.descriptors`, `sample.chem`):

* *Sequence descriptors*: Molecular weight, formal net charge at pH 7.4, Henderson–Hasselbalch isoelectric point, Kyte–Doolittle mean hydropathy (24), Eisenberg $\alpha$-helical hydrophobic moment (25), Boman protein-binding potential index (26), Guruprasad dipeptide instability index (27), Ikai aliphatic index (28), and cationic/anionic/hydrophobic residue fractions following reproducible community conventions (`Peptides` (22), `Biopython` (23)).
* *RDKit physicochemical descriptors & 3D conformers*: Atomistic SMILES graphs yield Wildman–Crippen octanol–water partition coefficients (`MolLogP` (29)), Lipinski H-bond donor/acceptor counts, and 3D atomic coordinates built in RDKit (30) via Experimental-Torsion Knowledge Distance Geometry v3 (`ETKDGv3` (31), seed 42), followed by energy minimization (`OPTIMIZE_MAX_ITERATIONS = 2000`) under the Merck Molecular Force Field (`MMFF94` (32)) where fully parameterized and the Universal Force Field (`UFF` (33)) otherwise.
* *Language-model embeddings & manifold projection*: Mean-pooled hidden states across residues from `facebook/esm2_t6_8M_UR50D` (6) yield 320-dimensional vectors computed in half precision on GPU; two-dimensional manifold coordinates for interactive exploration are generated with UMAP (34) (`n_neighbors = min(15, n - 1)`, `min_dist = 0.1`, `random_state = 42`).
* *Structural modeling, domain annotation & visualization*: De novo 3D structures for uncharacterized and submitted sequences use AlphaFold2 (35) via ColabFold (36), protein family classification scans Pfam-A (37) and sAMPle derived profile HMMs with `HMMER3` (`hmmsearch` (38)), local sequence similarity runs `BLAST+` (39), and interactive portal rendering embeds `Mol*` (40) colored by per-residue pLDDT structural confidence.

## Method M9. Target-centered structure–activity reports

Quantitative structure–activity relationships (`sample.sar`) evaluate monotonic rank associations (Spearman's $\rho$) between each of 15 canonical physicochemical descriptors and $-\log_{10}$ biological potency within single `(target_organism, assay_metric, reported_unit)` cohorts. Multiple-hypothesis false discovery rate across the 15 tested descriptors is controlled using the Benjamini–Hochberg step-up procedure at $q \le 0.05$ (41). To reveal thresholded or biphasic bioactivity regimes obscured by global rank statistics, every correlation reports descriptor medians stratified across activity quartiles alongside standardized $z$-score axes. Enforcing mandatory assay-metric and reported-unit selection before computation prevents cross-assay pooling and isolates true physical trends from the $\mathrm{MW}$-injection artifact analyzed in Section 3.6 of the main manuscript and in Method M2.

---

# Supplementary Notes

## Note S2. Sequence embeddings: ESM-2 vs. ProtBERT and hand-crafted features

Comparative feature-block benchmarks reported in Section 2.8 and quantified in **Table S5** evaluated composition vectors, physicochemical descriptors, their concatenated union, 320-dimensional `ESM-2` embeddings (`esm2_t6_8M_UR50D` (6)), and `ProtBERT` representations from the `ProtTrans` family (42). Against composition-matched shuffled decoys (Method M4), hand-crafted descriptors and amino-acid composition collapsed to near-chance discrimination (ROC-AUC 0.58–0.66), whereas sequence-order-aware `ESM-2` embeddings separated natural antimicrobial conformations from shuffled isomers at ROC-AUC 0.9999. `ESM-2` was ultimately adopted as the sole deep representation in production because `ProtBERT` checkpoints distributed upstream ship only in legacy serialized PyTorch `.bin` archives (lacking memory-safe `safetensors` weights), triggering deserialization blocks under PyTorch/CUDA 12.2 security policies alongside markedly slower inference latency per sequence.

## Note S3. AMPlify: benchmarking-only status

The interactive Annotation Suite orchestrates profile HMM searches (37, 38), biophysical descriptors, and conformal kNN inference (Method M7), while comparative literature benchmarks (`Section 2.10`) contrast sAMPle against external predictors including `Macrel` (44), `AntiCP 2.0` (45), `HemoPI 2.0` (46), `AlgPred 2.0` (47), and `AMPlify` (43). `AMPlify` was excluded from real-time multi-sequence web annotation after double-digit batch failure rates traced to fixed padding/input-tensor shape constraints in its distributed Keras/TensorFlow model weights. It remains included in offline comparative evaluation, where exceptions are trapped per peptide and retried individually so failures on boundary sequence lengths do not drop neighboring peptides from the benchmark.

## Note S4. Near-identity clustering: the length-ratio constraint

Sequence clustering implemented for structural and novelty deduplication pairs peptides via pairwise identity (`PepMatch` / `CD-HIT` (9, 10)). Unconstrained local-identity thresholds without reciprocal alignment-coverage bounds permit short motifs (e.g., an 8-residue cationic core) to match windows inside much longer defensins (`40–60` residues) at high local identity, inducing transitive "chaining" that collapses heterogeneous peptide families into one spuriously connected mega-cluster. Enforcing both $\ge 80\%$ sequence identity and $\ge 80\%$ aligned-length coverage ratio eliminates motif-induced percolation while accurately grouping genuine length variants and single-site analogs.

## Note S5. Anticancer database integration: sources considered but not included

Systematic integration of anticancer peptides incorporated `DBAASP v3` (1), `DRAMP` (2), `dbAMP 3.0` (4), and `AntiCP 2.0` (45) reference cohorts. Three legacy anticancer peptide repositories (`CancerPPD`, `ApInAPDB`, `DCTPep`) were evaluated during corpus assembly but excluded from automated harvesting because their public bulk download endpoints were offline or unresponsive at harvest time. Following an explicit data-integrity policy against constructing brittle HTML scrapers over unverified schemas, registry metadata document these sources cleanly without fabricating partial ingestion paths.

## Note S6. Cell-line disease classification: a caught hand-curation error

In sAMPle (`Section 2.7` and `Section 3.6`), eukaryotic cytotoxicity assays (`IC50`, `CC50`, `HC50`) keep individual mammalian cell lines distinct rather than collapsing heterogeneous tissues under `Homo sapiens` (`TaxID 9606`). Initial dictionary heuristics mapping cell-line strings to tumor origin misassigned **BGC-823** (nominally gastric carcinoma) and **Bel-7402** (nominally hepatocellular carcinoma) according to legacy naming; both lines were later proven via short tandem repeat (STR) profiling to be HeLa cervical adenocarcinoma cross-contaminants. Migrating all cell-line taxonomy normalization directly to the curated `Cellosaurus` knowledgebase (48) guarantees up-to-date STR authentication and eliminates historical cell-line nomenclature errors across eukaryotic cytotoxicity cohorts.

## Note S7. Per-organism, unit-pure, metric-pure XGBoost potency regression benchmark (135 cohorts)

To test whether continuous quantitative potency ($-\log_{10} C$) generalizes across unseen 40% CD-HIT sequence families without mass-to-molar or inter-metric confounding, untuned default `XGBoost` regressors (`xgboost.XGBRegressor` (12)) were trained across **all 135** `(target_organism, assay_metric, reported_unit)` cohorts containing $\ge 80$ canonical peptides (spanning 14,325 unique peptides across 2,157 40%-identity CD-HIT clusters; 80/20 `GroupKFold` holdout with zero inter-cluster overlap). Assays (`MIC`, `MBC`, `IC50`, `MFC`, `MIC50`, `EC50`, `LC`) and units (`uM`, `ug/mL`, `mg/mL`) remained strictly separated. Model validation combined holdout $R^2$, Lin's Concordance Correlation Coefficient (CCC (49)), Spearman $\rho$, Pearson $r$, RMSE, MAE, 500-resample bootstrap $95\%$ CIs, 20-repeat *y*-randomization (15) tested via Welch's *t*-test / Kruskal–Wallis (16, 17), 5-fold cluster CV diagnostics, and standardized 5-NN OECD Applicability Domain checks (18).

Across all 135 cohorts (**Table S1**, **Figure S9**), median holdout $R^2$ reached **0.064** (IQR $-0.313$ to $+0.241$; range $-12.975$ to $+0.817$), median Spearman $\rho$ reached **0.419** (IQR $0.197$ to $0.513$), and *y*-randomization null $R^2$ collapsed to a median of **−0.425**. Applying the strict reliability gate ($R^2 \ge 0.50$, 95% bootstrap lower bound $\ge 0.10$, *y*-randomization $R^2 \le 0.10$, and null $p < 0.05$), **4 of 135 cohorts** passed validation and are served interactively in Target Potency Models (noting that 5-fold grouped cross-validation on the smaller subsets shows substantial fold-to-fold variance, underscoring the importance of reporting explicit domain-of-applicability metrics alongside point predictions):

| Organism / Target | Metric | Unit | $n$ (40% Clusters) | Holdout $R^2$ [95% CI] | Spearman $\rho$ | RMSE ($\log_{10}$) | y-Rand $R^2$ | Null $p$-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Candida albicans* | IC50 | ug/mL | 85 (40) | **0.817** [0.253, 0.941] | 0.637 | 0.226 | −0.789 | $5.67 \times 10^{-14}$ |
| *Streptococcus pyogenes* | MIC | ug/mL | 124 (87) | **0.681** [0.302, 0.849] | 0.798 | 0.505 | −0.343 | $7.23 \times 10^{-14}$ |
| *Stenotrophomonas maltophilia* | MIC | ug/mL | 156 (109) | **0.595** [0.182, 0.819] | 0.797 | 0.515 | −0.312 | $3.60 \times 10^{-14}$ |
| *Acinetobacter baumannii* | MIC | ug/mL | 1,102 (433) | **0.513** [0.404, 0.615] | 0.631 | 0.570 | −0.174 | $1.36 \times 10^{-14}$ |

Complete metrics for all 135 cohorts appear in **Table S1**, and distributions are summarized in **Figure S9**.

## Note S8. sample-cleaver v3.0: proteolytic half-life validation

The portal ADMET utility (`sample-cleaver` v3.0) complements primary antimicrobial annotation by estimating serum/plasma proteolytic half-life ($\log_{10} t_{1/2}$ in seconds) using a radial-basis-function Support Vector Regressor (`scikit-learn` (13)) trained on experimentally measured peptide half-lives curated from `PEPlife` (50) across seven physiological matrices (human and mammalian plasma/serum, whole blood, simulated intestinal fluid, and tissue homogenates). Proteolytic cleavage liabilities are mapped orthogonally with 38 `ExPASy PeptideCutter` specificity rules (51) and 8 `MEROPS` protease position-weight matrices (trypsin, chymotrypsin, pepsin, elastase, neprilysin, kallikrein, DPP-IV, and carboxypeptidase A (52)).

| Validation protocol | $n$ | $R^2$ | Lin's CCC | RMSE ($\log_{10}$ s) | MAE ($\log_{10}$ s) | Fold error | Conformal PICP95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| External hold-out (all unseen clusters) | 147 | 0.9307 | 0.9616 | 0.770 | 0.611 | 4.09$\times$ | 99.3% |
| Same hold-out, inside the applicability domain (93.9%) | 138 | 0.9407 | — | — | — | — | — |

Applicability domain membership evaluates both hat-matrix leverage and Mahalanobis distance ratios in descriptor space (`OECD QSAR principles` (18)) and explicitly flags out-of-domain peptides alongside split-conformal 95% coverage (`PICP95 = 99.3%`) and Lin's Concordance Correlation Coefficient (`0.9616` (49)). This auxiliary proteolytic module reports enzymatic stability only and does not claim full pharmacokinetic ADMET profiling.

## Note S9. Platform implementation

The web resource runs on `FastAPI` and `SQLAlchemy` over SQLite in Write-Ahead Logging (WAL) mode with versioned startup schema migrations and asynchronous `Celery`/`Redis` background workers. An isolated Redis cache database (`sample:cache:*`) keyed on SHA-256 sequence/parameter checksums accelerates repeat ADMET evaluation, batch annotation, interactive regression inference, and multi-stage PDF extraction (preserving live database sequence matching and offering an explicit bypass toggle).

Community submission and curation enforce Cloudflare Turnstile verification, case-insensitive username/email uniqueness across contributor and administrator accounts, single-use 24-hour email activation links, STARTTLS-authenticated one-time password recovery, and mandatory post-OTP password rotation. Uploaded manuscripts traverse multi-stage PDF text parsing, 2D table reconstruction (`Docling` / `pdfplumber`), regex/NLP peptide recognition, `LangExtract` structured extraction, and schema-enforced LLM revision producing M peptides $\times$ N biological activities linked at the individual activity level to verified DOI/PMID bibliography records (`bibliography`, `peptide_bibliography`, `activity_references`), followed by post-approval RDKit descriptor calculation, AlphaFold2/ColabFold 3D generation, and Pfam HMM annotation. Programmatic access is exposed via OpenAPI-documented REST endpoints (`/docs`, `/api/v1/...`) and versioned Zenodo/portal downloads.

# Supplementary Figures

Figures produced by the release pipeline that characterize the corpus and supplementary benchmarks. All are available as both raster and vector files under `paper/figures/`.

## Figure S1. Family assignment: Pfam-anchored versus derived clusters

![](figures/03_family_vs_cluster_counts.png)

`03_family_vs_cluster_counts.png` (`.pdf`) — Counts of curated peptides anchored to a Pfam-A family against those resolved only into derived CD-HIT clusters, with the 3,271 peptides that join neither. Complements Section 3.2, which reports the totals without the breakdown.

## Figure S2. Composition of the family assignment

![](figures/05_family_assignment_pizza.png)

`05_family_assignment_pizza.png` (`.pdf`) — Proportional view of the same partition: 14,544 Pfam-anchored peptides, 38,064 across 20,763 derived clusters (18,335 singleton clusters, 2,428 multi-member, largest 3,841 members) and 3,271 unassigned singletons.

## Figure S3. Most frequent Gene Ontology terms

![](figures/06_top_go_terms.png)

`06_top_go_terms.png` (`.pdf`) — GO term frequencies across the 6,461 curated peptides carrying GO annotation, led by extracellular region (GO:0005576), defense response to bacterium (GO:0042742) and innate immune response (GO:0045087). The main text does not use GO annotation in any model; it is reported here as corpus description only.

## Figure S4. Most frequently assayed antibacterial targets

![](figures/07_top_antibacterial_targets.png)

`07_top_antibacterial_targets.png` (`.pdf`) — Measurement counts for the twenty most frequently assayed bacterial targets, led by *Staphylococcus aureus* (33,075), *Escherichia coli* (32,022) and *Pseudomonas aeruginosa* (20,889). These counts are what make the per-target SAR cohorts of Section 3.6 and the kNN target endpoints of Section 3.5 feasible for some organisms and not others.

## Figure S5. Most frequently assayed cancer cell lines and types

![](figures/08_top_cancer_targets.png)

`08_top_cancer_targets.png` (`.pdf`) — Equivalent breakdown for anticancer measurements. Cell lines are kept distinct from their organism of origin rather than collapsed to TaxID 9606, for the reason given in Section 3.6.

## Figure S6. Amino-acid composition by activity class

![](figures/09_aa_composition_by_category.png)

`09_aa_composition_by_category.png` (`.pdf`) — Per-residue composition across antibacterial, anticancer, antifungal, antiviral and antiparasitic peptides. This is the composition that the shuffled-decoy band of Section 2.3 preserves exactly, and therefore the axis along which a composition-only classifier cannot separate actives from those decoys (Table 1, Table S5).

## Figure S7. Source organisms of natural peptides

![](figures/10_source_organism_synthetic.png)

`10_source_organism_synthetic.png` (`.pdf`) — Distribution of source organisms across the 3,025 peptides carrying a named source, against the 39,272 whose source is unrecorded or synthetic. The long tail is dominated by amphibian skin secretions (*Odorrana* species) alongside *Homo sapiens* and *Bos taurus*.

## Figure S8. Provenance and novelty adjudication

![](figures/11_provenance_and_novelty.png)

`11_provenance_and_novelty.png` (`.pdf`) — Provenance of all 55,879 curated peptides: 50,744 third-party repository imports, 3,915 mined peptides confirmed as already described, 830 adjudicated novel and 390 unverifiable. Note that this is a corpus-wide partition and is not the same split as the 830 / 605 / 264 adjudication reported in Section 3.1, which is scored only within the 1,699 string-absent candidates; the 830 novel peptides are common to both.

## Figure S9. Per-organism XGBoost potency regression benchmark across 135 cohorts

![](figures/18_organism_regression_metrics.png)

`18_organism_regression_metrics.png` (`.pdf`) — Distribution of cluster-isolated holdout $R^2$, Spearman $\rho$, RMSE ($\log_{10}$ units), and y-randomization null $R^2$ across all 135 `(target_organism, metric, unit)` cohorts with $\ge 80$ unique standard sequences, highlighting the four models passing the reliability gate ($R^2 \ge 0.50$).

## Figure S10. Representative AlphaFold2 structures of adjudicated novel peptides

![](figures/20_novel_peptide_structures.png)

`20_novel_peptide_structures.png` (`.pdf`) — Ray-traced AlphaFold2 structures for four representative adjudicated-novel peptides (`SAMPLE0000055512`, `SAMPLE0000055818`, `SAMPLE0000055849`, `SAMPLE0000055032`), coloured by per-residue pLDDT confidence.

---

# Supplementary Tables

All tables below are rendered directly from the release evaluation artifacts in `paper/supplementary/` (regenerated by `paper/generate_si_tables.py`).

\begingroup\tiny\setlength{\tabcolsep}{2.5pt}

## Table S1. Per-organism, unit-pure, metric-pure XGBoost potency regression (135 cohorts)

`Table_S1_organism_regression_135_cohorts.csv` — 135 `(organism, metric, unit)` cohorts with $\ge 80$ unique standard sequences under 40% CD-HIT cluster-aware 80/20 splitting, 500 bootstrap resamples, and 20-repeat y-randomization.

| Organism / Target | Metric | Unit | n (Clust.) | Holdout $R^2$ [95% CI] | $\rho$ | RMSE | y-Rand $R^2$ | Null p | Gate |
| :--------- | :---: | :---: | :---: | :----------: | :---: | :---: | :---: | :---: | :---: |
| *Candida albicans* | IC50 | ug/mL | 85 (40) | 0.817 [0.253, 0.941] | 0.637 | 0.226 | -0.789 | 5.67e-14 | Pass |
| *Streptococcus pyogenes* | MIC | ug/mL | 124 (87) | 0.681 [0.302, 0.849] | 0.798 | 0.505 | -0.343 | 7.23e-14 | Pass |
| *Stenotrophomonas maltophilia* | MIC | ug/mL | 156 (109) | 0.595 [0.182, 0.819] | 0.797 | 0.515 | -0.312 | 3.60e-14 | Pass |
| *Acinetobacter baumannii* | MIC | ug/mL | 1102 (433) | 0.513 [0.404, 0.615] | 0.631 | 0.570 | -0.174 | 1.36e-14 | Pass |
| *Pseudomonas fluorescens* | MIC | uM | 118 (53) | 0.525 [-0.103, 0.727] | 0.709 | 0.554 | -1.534 | 3.53e-13 | Fail |
| *Aspergillus flavus* | MIC | uM | 95 (68) | 0.463 [-0.099, 0.748] | 0.775 | 0.366 | -1.061 | 9.22e-14 | Fail |
| *Pseudomonas syringae* | MIC | ug/mL | 85 (48) | 0.456 [0.097, 0.673] | 0.706 | 0.589 | -0.385 | 2.91e-13 | Fail |
| *Klebsiella pneumoniae* | MBC | ug/mL | 140 (92) | 0.429 [0.089, 0.562] | 0.646 | 0.586 | -0.210 | 7.75e-14 | Fail |
| *Listeria monocytogenes* | MIC | uM | 396 (208) | 0.396 [0.146, 0.563] | 0.609 | 0.598 | -0.292 | 3.44e-14 | Fail |
| *Acinetobacter baumannii* | MIC | uM | 1390 (527) | 0.396 [0.287, 0.475] | 0.582 | 0.616 | -0.239 | 3.24e-14 | Fail |
| *Erwinia amylovora* | MIC | uM | 157 (47) | 0.383 [-0.675, 0.759] | 0.625 | 0.290 | -0.632 | 2.01e-11 | Fail |
| *Enterococcus faecalis* | MIC | uM | 1280 (479) | 0.365 [0.182, 0.497] | 0.548 | 0.675 | -0.231 | 3.24e-14 | Fail |
| *Staphylococcus epidermidis* | MIC | uM | 1569 (458) | 0.346 [0.253, 0.429] | 0.554 | 0.602 | -0.236 | 2.55e-17 | Fail |
| *Fusarium oxysporum* | MIC | uM | 148 (94) | 0.343 [-0.064, 0.529] | 0.646 | 0.719 | -0.420 | 2.68e-12 | Fail |
| *Proteus vulgaris* | MIC | ug/mL | 96 (80) | 0.340 [-0.508, 0.706] | 0.595 | 0.481 | -0.972 | 7.29e-13 | Fail |
| *Salmonella enterica* | MIC | uM | 1112 (422) | 0.338 [0.219, 0.456] | 0.629 | 0.737 | -0.225 | 7.03e-11 | Fail |
| *Bacillus megaterium* | MIC | uM | 298 (142) | 0.336 [0.021, 0.536] | 0.543 | 0.617 | -0.452 | 3.56e-14 | Fail |
| *Enterococcus faecium* | MIC | ug/mL | 304 (191) | 0.313 [0.042, 0.490] | 0.440 | 0.589 | -0.303 | 3.96e-14 | Fail |
| *Pseudomonas aeruginosa* | MBC | uM | 701 (336) | 0.311 [0.125, 0.470] | 0.534 | 0.540 | -0.300 | 5.90e-15 | Fail |
| *Candida glabrata* | MIC | ug/mL | 108 (90) | 0.296 [-0.201, 0.555] | 0.586 | 0.574 | -0.165 | 3.19e-10 | Fail |
| *Bacillus subtilis* | MIC | ug/mL | 1344 (521) | 0.285 [0.181, 0.380] | 0.556 | 0.580 | -0.479 | 3.24e-14 | Fail |
| *Cryptococcus neoformans* | MIC | ug/mL | 259 (140) | 0.285 [-0.106, 0.516] | 0.570 | 0.770 | -0.387 | 6.30e-14 | Fail |
| *Micrococcus luteus* | MIC | uM | 749 (352) | 0.269 [0.101, 0.412] | 0.533 | 0.736 | -0.311 | 1.94e-15 | Fail |
| *Staphylococcus aureus* | MIC | uM | 5617 (1171) | 0.265 [0.201, 0.320] | 0.510 | 0.613 | -0.170 | 3.58e-20 | Fail |
| *Staphylococcus aureus* | MBC | uM | 890 (387) | 0.264 [0.110, 0.424] | 0.519 | 0.630 | -0.208 | 3.40e-14 | Fail |
| *Escherichia coli* | IC50 | uM | 280 (137) | 0.260 [0.037, 0.461] | 0.503 | 0.698 | -0.446 | 1.01e-08 | Fail |
| *Streptococcus pyogenes* | MIC | uM | 231 (104) | 0.260 [-0.097, 0.479] | 0.489 | 0.628 | -0.471 | 5.81e-14 | Fail |
| *Enterococcus faecalis* | MBC | uM | 276 (139) | 0.255 [-0.103, 0.475] | 0.545 | 0.582 | -0.393 | 1.44e-13 | Fail |
| *Candida krusei* | MIC | uM | 122 (89) | 0.254 [-0.721, 0.574] | 0.221 | 0.676 | -0.258 | 1.96e-06 | Fail |
| *Escherichia coli* | MIC | uM | 6210 (1275) | 0.252 [0.195, 0.307] | 0.506 | 0.599 | -0.218 | 9.66e-22 | Fail |
| *Salmonella enterica* | MBC | uM | 191 (95) | 0.246 [-0.073, 0.510] | 0.570 | 0.536 | -0.207 | 1.00e-12 | Fail |
| *Klebsiella pneumoniae* | MIC | uM | 1850 (599) | 0.245 [0.148, 0.330] | 0.497 | 0.533 | -0.361 | 2.79e-15 | Fail |
| *Candida tropicalis* | MIC | uM | 265 (155) | 0.244 [-0.112, 0.462] | 0.612 | 0.545 | -0.688 | 3.96e-14 | Fail |
| *Candida albicans* | MFC | ug/mL | 166 (77) | 0.242 [-0.654, 0.511] | 0.498 | 0.401 | -0.436 | 1.29e-10 | Fail |
| *Salmonella enterica* | MIC | ug/mL | 863 (383) | 0.241 [0.100, 0.376] | 0.560 | 0.551 | -0.357 | 5.69e-17 | Fail |
| *Acinetobacter baumannii* | MBC | uM | 278 (151) | 0.238 [-0.050, 0.424] | 0.450 | 0.500 | -0.347 | 1.03e-13 | Fail |
| *Human breast adenocarcinoma MCF-7* | IC50 | uM | 251 (113) | 0.233 [-0.051, 0.433] | 0.429 | 0.625 | -0.306 | 2.34e-08 | Fail |
| *Xanthomonas vesicatoria* | MIC | uM | 88 (21) | 0.227 [-0.626, 0.601] | 0.563 | 0.303 | -0.493 | 1.74e-09 | Fail |
| *Klebsiella pneumoniae* | MBC | uM | 349 (169) | 0.224 [-0.075, 0.438] | 0.500 | 0.559 | -0.362 | 7.32e-14 | Fail |
| *Human lung carcinoma A549* | IC50 | uM | 195 (97) | 0.224 [-0.293, 0.479] | 0.282 | 0.664 | -0.272 | 9.08e-12 | Fail |
| *Pseudomonas aeruginosa* | MIC | uM | 4043 (986) | 0.221 [0.147, 0.290] | 0.515 | 0.542 | -0.249 | 8.63e-20 | Fail |
| *Shigella dysenteriae* | MIC | ug/mL | 212 (91) | 0.220 [-0.168, 0.459] | 0.487 | 0.665 | -0.522 | 1.11e-13 | Fail |
| *Candida albicans* | MIC | ug/mL | 1542 (670) | 0.220 [0.092, 0.336] | 0.447 | 0.643 | -0.295 | 3.24e-14 | Fail |
| *Pseudomonas aeruginosa* | MIC | ug/mL | 3269 (884) | 0.211 [0.142, 0.267] | 0.502 | 0.698 | -0.197 | 2.36e-15 | Fail |
| *Vibrio parahaemolyticus* | MIC | uM | 96 (65) | 0.207 [-0.356, 0.450] | 0.505 | 0.617 | -0.307 | 4.98e-11 | Fail |
| *Enterobacter cloacae* | MIC | uM | 344 (155) | 0.201 [-0.210, 0.498] | 0.527 | 0.490 | -0.620 | 1.30e-13 | Fail |
| *Pseudomonas aeruginosa* | MBC | ug/mL | 503 (232) | 0.199 [0.037, 0.332] | 0.418 | 0.679 | -0.236 | 3.40e-14 | Fail |
| *Streptococcus agalactiae* | MIC | uM | 109 (66) | 0.189 [-0.566, 0.451] | 0.296 | 0.608 | -0.726 | 6.45e-13 | Fail |
| *Bacillus cereus* | MIC | ug/mL | 432 (215) | 0.183 [-0.219, 0.448] | 0.597 | 0.509 | -0.341 | 2.35e-13 | Fail |
| *Enterobacter cloacae* | MIC | ug/mL | 189 (114) | 0.182 [-0.202, 0.466] | 0.567 | 0.618 | -0.413 | 5.04e-10 | Fail |
| *Bacillus subtilis* | MIC | uM | 1924 (661) | 0.176 [0.019, 0.303] | 0.417 | 0.647 | -0.251 | 3.24e-14 | Fail |
| *Serratia marcescens* | MIC | ug/mL | 116 (74) | 0.173 [-0.760, 0.710] | 0.500 | 0.555 | -0.469 | 8.30e-06 | Fail |
| *Candida albicans* | MIC | uM | 1841 (635) | 0.169 [0.045, 0.270] | 0.484 | 0.544 | -0.364 | 3.21e-17 | Fail |
| *Trichosporon beigelii* | MIC | uM | 109 (53) | 0.161 [-0.504, 0.456] | 0.499 | 0.502 | -0.348 | 5.35e-08 | Fail |
| *Serratia marcescens* | MIC | uM | 103 (54) | 0.158 [-0.257, 0.480] | 0.478 | 0.677 | -3.397 | 3.24e-14 | Fail |
| *Human acute monocytic leukemia THP-1* | IC50 | uM | 85 (42) | 0.152 [-1.792, 0.399] | 0.181 | 0.269 | -1.081 | 8.07e-09 | Fail |
| *Staphylococcus aureus* | MIC | ug/mL | 4475 (1182) | 0.150 [0.079, 0.218] | 0.430 | 0.609 | -0.257 | 1.46e-18 | Fail |
| *Enterococcus faecalis* | MIC | ug/mL | 863 (418) | 0.142 [-0.158, 0.343] | 0.305 | 0.641 | -0.522 | 1.11e-13 | Fail |
| *Listeria monocytogenes* | MBC | uM | 88 (49) | 0.116 [-0.264, 0.386] | 0.419 | 0.847 | -0.293 | 1.02e-08 | Fail |
| *Escherichia coli* | IC50 | ug/mL | 117 (55) | 0.111 [-1.286, 0.677] | 0.474 | 0.717 | -0.381 | 4.38e-06 | Fail |
| *Pseudomonas syringae* | MIC | uM | 216 (78) | 0.109 [-0.310, 0.350] | 0.603 | 0.351 | -0.452 | 1.08e-11 | Fail |
| *Bacillus cereus* | MIC | uM | 288 (158) | 0.105 [-0.417, 0.406] | 0.268 | 0.730 | -0.296 | 1.52e-10 | Fail |
| *Escherichia coli* | MIC50 | uM | 111 (71) | 0.101 [-0.422, 0.479] | 0.357 | 0.963 | -0.282 | 4.68e-06 | Fail |
| *Human cervical carcinoma HeLa* | IC50 | uM | 262 (131) | 0.083 [-0.198, 0.310] | 0.362 | 0.507 | -0.370 | 3.32e-09 | Fail |
| *Enterococcus faecium* | MIC | uM | 530 (283) | 0.082 [-0.164, 0.268] | 0.311 | 0.689 | -0.211 | 1.74e-11 | Fail |
| *Listeria innocua* | MIC | ug/mL | 96 (35) | 0.076 [-1.774, 0.257] | 0.185 | 0.540 | -0.452 | 8.19e-04 | Fail |
| *Enterococcus faecalis* | MBC | ug/mL | 84 (64) | 0.076 [-0.867, 0.574] | 0.351 | 0.709 | -0.523 | 9.58e-08 | Fail |
| *Pectobacterium carotovorum* | MIC | ug/mL | 83 (44) | 0.064 [-1.201, 0.591] | 0.291 | 0.380 | -1.254 | 1.82e-09 | Fail |
| *Escherichia coli* | MBC | uM | 995 (428) | 0.063 [-0.245, 0.281] | 0.487 | 0.677 | -0.261 | 1.50e-11 | Fail |
| *Candida glabrata* | MIC | uM | 149 (116) | 0.052 [-0.696, 0.374] | 0.332 | 0.669 | -0.207 | 3.17e-03 | Fail |
| *Aspergillus fumigatus* | MIC | uM | 129 (96) | 0.045 [-0.522, 0.403] | 0.474 | 0.573 | -0.294 | 7.28e-07 | Fail |
| *Streptococcus mutans* | MIC | ug/mL | 256 (132) | 0.044 [-0.466, 0.387] | 0.475 | 0.700 | -0.381 | 1.55e-08 | Fail |
| *Salmonella typhimurium* | MIC | uM | 549 (226) | 0.043 [-0.364, 0.306] | 0.420 | 0.737 | -0.391 | 1.38e-11 | Fail |
| *Klebsiella aerogenes* | MIC | uM | 124 (61) | 0.043 [-0.363, 0.296] | 0.162 | 0.567 | -0.519 | 9.53e-11 | Fail |
| *Staphylococcus xylosus* | MIC | ug/mL | 82 (44) | 0.035 [-1.382, 0.487] | 0.461 | 0.701 | -0.953 | 1.81e-08 | Fail |
| *Mycobacterium tuberculosis* | MIC | ug/mL | 104 (73) | 0.035 [-0.534, 0.400] | 0.427 | 0.793 | -0.253 | 2.68e-05 | Fail |
| *Escherichia coli* | MBC | ug/mL | 580 (283) | 0.030 [-0.160, 0.178] | 0.176 | 0.693 | -0.239 | 1.31e-12 | Fail |
| *Acinetobacter baumannii* | MBC | ug/mL | 149 (78) | 0.021 [-0.949, 0.400] | 0.591 | 0.692 | -0.451 | 9.78e-07 | Fail |
| *Xanthomonas campestris* | MIC | uM | 110 (58) | 0.017 [-0.965, 0.615] | 0.414 | 0.434 | -1.106 | 7.85e-09 | Fail |
| *Proteus vulgaris* | MIC | uM | 102 (57) | 0.001 [-1.235, 0.483] | 0.502 | 0.614 | -1.184 | 6.23e-10 | Fail |
| *Vibrio parahaemolyticus* | MIC | ug/mL | 116 (70) | -0.002 [-0.495, 0.231] | 0.219 | 0.628 | -0.215 | 6.02e-03 | Fail |
| *Aspergillus niger* | MIC | ug/mL | 86 (73) | -0.008 [-0.940, 0.374] | 0.450 | 0.790 | -0.423 | 4.71e-04 | Fail |
| *Bacillus anthracis* | MIC | uM | 97 (76) | -0.012 [-0.651, 0.300] | 0.256 | 1.045 | -0.010 | 9.27e-02 | Fail |
| *Corynebacterium glutamicum* | MIC | uM | 88 (51) | -0.018 [-1.201, 0.562] | 0.488 | 0.728 | -1.306 | 7.20e-12 | Fail |
| *Candida albicans* | MFC | uM | 210 (121) | -0.028 [-0.616, 0.283] | 0.441 | 0.538 | -0.431 | 3.01e-09 | Fail |
| *Saccharomyces cerevisiae* | MIC | uM | 167 (102) | -0.051 [-0.564, 0.295] | 0.262 | 0.611 | -0.372 | 5.94e-07 | Fail |
| *Micrococcus luteus* | MIC | ug/mL | 490 (203) | -0.057 [-0.301, 0.171] | 0.369 | 0.818 | -0.388 | 2.56e-06 | Fail |
| *Staphylococcus epidermidis* | MIC | ug/mL | 978 (426) | -0.058 [-0.302, 0.134] | 0.412 | 0.664 | -0.557 | 1.65e-10 | Fail |
| *Human prostate adenocarcinoma PC-3* | IC50 | uM | 109 (59) | -0.081 [-2.730, 0.347] | -0.156 | 0.789 | -0.657 | 1.17e-01 | Fail |
| *Streptococcus sanguinis* | MIC | ug/mL | 107 (56) | -0.083 [-1.264, 0.467] | 0.241 | 0.573 | -0.482 | 9.92e-03 | Fail |
| *Salmonella typhimurium* | MIC | ug/mL | 340 (160) | -0.098 [-0.601, 0.262] | 0.328 | 0.799 | -0.462 | 4.47e-09 | Fail |
| *Proteus mirabilis* | MIC | ug/mL | 173 (117) | -0.107 [-1.338, 0.356] | 0.431 | 0.478 | -0.537 | 9.73e-05 | Fail |
| *Klebsiella pneumoniae* | MIC | ug/mL | 1193 (518) | -0.117 [-0.269, 0.035] | 0.271 | 0.712 | -0.355 | 4.18e-12 | Fail |
| *Escherichia coli* | LC | uM | 138 (79) | -0.123 [-0.973, 0.235] | 0.213 | 0.440 | -1.596 | 2.22e-13 | Fail |
| *Bacillus subtilis* | IC50 | uM | 92 (62) | -0.163 [-1.016, 0.313] | 0.389 | 0.928 | -0.342 | 1.14e-01 | Fail |
| *Vibrio cholerae* | MIC | ug/mL | 93 (75) | -0.168 [-1.053, 0.292] | 0.164 | 0.405 | -1.125 | 3.77e-10 | Fail |
| *Candida parapsilosis* | MIC | uM | 268 (156) | -0.200 [-0.714, 0.123] | 0.162 | 0.678 | -0.471 | 8.63e-05 | Fail |
| *Staphylococcus aureus* | IC50 | ug/mL | 99 (48) | -0.202 [-2.475, 0.132] | 0.133 | 0.610 | -1.125 | 1.00e-01 | Fail |
| *Escherichia coli* | MIC | ug/mL | 4600 (1184) | -0.241 [-0.347, -0.139] | 0.152 | 0.796 | -0.247 | 7.53e-01 | Fail |
| *Staphylococcus aureus* | MBC | ug/mL | 723 (323) | -0.282 [-0.620, -0.036] | 0.202 | 0.803 | -0.275 | 7.13e-01 | Fail |
| *Cryptococcus neoformans* | MIC | uM | 248 (174) | -0.305 [-0.806, 0.064] | 0.184 | 0.858 | -0.250 | 9.75e-02 | Fail |
| *Streptococcus pneumoniae* | MIC | ug/mL | 224 (133) | -0.320 [-0.910, 0.045] | 0.200 | 0.804 | -0.710 | 2.22e-07 | Fail |
| *Human glioblastoma U251-MG* | IC50 | uM | 95 (52) | -0.331 [-1.829, 0.151] | 0.102 | 0.805 | -0.425 | 6.23e-01 | Fail |
| *Aeromonas hydrophila* | MIC | uM | 108 (62) | -0.348 [-1.714, 0.133] | -0.016 | 0.762 | -0.378 | 2.76e-01 | Fail |
| *Saccharomyces cerevisiae* | MIC | ug/mL | 144 (89) | -0.353 [-1.092, 0.024] | 0.026 | 1.114 | -0.314 | 4.91e-01 | Fail |
| *Fusarium oxysporum* | IC50 | uM | 81 (43) | -0.381 [-1.137, 0.010] | 0.260 | 0.970 | -0.330 | 1.41e-02 | Fail |
| *Vibrio alginolyticus* | MIC | uM | 81 (47) | -0.392 [-1.825, 0.049] | 0.168 | 0.736 | -0.430 | 7.43e-01 | Fail |
| *Human myelogenous leukemia K562* | IC50 | uM | 135 (60) | -0.394 [-1.463, 0.070] | 0.427 | 0.506 | -0.876 | 5.17e-02 | Fail |
| *Candida albicans* | MBC | ug/mL | 80 (57) | -0.436 [-1.509, -0.179] | -0.289 | 0.682 | -0.523 | 2.61e-01 | Fail |
| *Staphylococcus epidermidis* | MBC | uM | 172 (100) | -0.520 [-1.371, 0.108] | 0.193 | 0.622 | -0.589 | 6.05e-01 | Fail |
| *Aeromonas salmonicida* | MIC | ug/mL | 92 (32) | -0.530 [-2.162, 0.241] | -0.063 | 0.879 | -0.220 | 9.60e-05 | Fail |
| *Proteus mirabilis* | MIC | uM | 127 (66) | -0.537 [-1.887, -0.093] | 0.039 | 0.858 | -0.817 | 4.78e-02 | Fail |
| *Cutibacterium acnes* | MIC | ug/mL | 83 (73) | -0.541 [-2.326, 0.210] | -0.072 | 1.137 | -0.932 | 9.27e-01 | Fail |
| *Listeria monocytogenes* | MIC | ug/mL | 349 (193) | -0.585 [-1.247, -0.193] | 0.084 | 0.757 | -0.507 | 1.06e-01 | Fail |
| *Human hepatocellular carcinoma HepG2* | IC50 | uM | 140 (94) | -0.605 [-2.088, 0.470] | 0.320 | 0.713 | -0.622 | 9.73e-01 | Fail |
| *Lacticaseibacillus rhamnosus* | MIC | uM | 102 (47) | -0.719 [-4.618, 0.289] | 0.080 | 0.310 | -1.385 | 4.53e-02 | Fail |
| *Escherichia coli* | MIC | mg/mL | 119 (91) | -0.729 [-1.870, -0.204] | -0.116 | 1.037 | -0.567 | 2.06e-03 | Fail |
| *Candida tropicalis* | MIC | ug/mL | 109 (94) | -0.768 [-2.379, -0.056] | -0.272 | 1.076 | -0.141 | 3.35e-10 | Fail |
| *Candida parapsilosis* | MIC | ug/mL | 133 (82) | -0.790 [-3.572, 0.137] | 0.493 | 0.555 | -1.242 | 3.31e-01 | Fail |
| *Bacillus subtilis* | MBC | uM | 165 (94) | -0.884 [-1.975, -0.292] | 0.144 | 0.719 | -0.542 | 4.46e-05 | Fail |
| *Botrytis cinerea* | MIC | uM | 105 (63) | -0.946 [-3.681, 0.074] | 0.391 | 0.445 | -2.871 | 1.09e-06 | Fail |
| *Human breast adenocarcinoma MCF-7* | EC50 | uM | 82 (61) | -1.020 [-4.483, -0.229] | -0.174 | 0.632 | -0.934 | 4.92e-02 | Fail |
| *Lactococcus lactis* | MIC | uM | 91 (44) | -1.099 [-4.836, -0.047] | 0.049 | 1.176 | -1.497 | 1.60e-01 | Fail |
| *Pasteurella multocida* | MIC | ug/mL | 109 (42) | -1.193 [-2.698, -0.539] | 0.067 | 0.379 | -2.008 | 4.88e-01 | Fail |
| *Candida albicans* | MBC | uM | 157 (86) | -1.249 [-3.417, -0.333] | 0.371 | 0.736 | -1.807 | 2.36e-02 | Fail |
| *Staphylococcus epidermidis* | MBC | ug/mL | 98 (72) | -1.285 [-4.029, -0.505] | -0.259 | 0.821 | -0.684 | 6.28e-07 | Fail |
| *Staphylococcus aureus* | MIC | mg/mL | 103 (82) | -1.335 [-6.009, 0.394] | 0.342 | 1.027 | -0.596 | 2.09e-04 | Fail |
| *Aspergillus niger* | MIC | uM | 82 (58) | -1.514 [-6.276, -0.719] | -0.528 | 0.758 | -0.532 | 8.99e-12 | Fail |
| *Candida albicans* | IC50 | uM | 97 (49) | -1.529 [-3.928, -0.552] | 0.054 | 1.000 | -1.618 | 9.55e-01 | Fail |
| *Staphylococcus aureus* | LC | uM | 169 (79) | -1.808 [-8.844, -0.469] | 0.363 | 0.781 | -1.040 | 1.88e-06 | Fail |
| *Klebsiella aerogenes* | MIC | ug/mL | 128 (100) | -1.861 [-7.727, -0.355] | 0.211 | 0.501 | -3.333 | 1.05e-03 | Fail |
| *Pseudomonas aeruginosa* | IC50 | uM | 89 (46) | -2.448 [-7.351, -1.197] | -0.265 | 1.547 | -0.963 | 5.12e-12 | Fail |
| *Salmonella enterica* | MBC | ug/mL | 107 (69) | -4.256 [-12.611, -1.501] | -0.125 | 0.927 | -1.067 | 2.30e-13 | Fail |
| *Staphylococcus aureus* | IC50 | uM | 89 (63) | -5.645 [-87.191, -1.875] | -0.156 | 1.314 | -3.484 | 8.18e-06 | Fail |
| *Cronobacter sakazakii* | MIC | uM | 106 (34) | -12.975 [-145.726, -4.832] | -0.249 | 1.337 | -7.746 | 3.54e-06 | Fail |

## Table S2. Supervised FLAML/XGBoost model rollout across all 33 namespaces

`Table_S2_supervised_model_rollout_33_namespaces.csv` — 33 namespaces from the supervised rollout (1 served, 23 withdrawn for prior-shift miscalibration, 9 failed statistical gates).

| Namespace | Outcome | Thr. | ROC-AUC [95% CI] | PR-AUC | Prec. [95% CI] | Rec. | F1 | MCC | Gate |
| :----------- | :-------- | :---: | :----------: | :---: | :---------: | :---: | :---: | :---: | :---: |
| antibacterial/ general/ any/ classification | served | 0.500 | 0.907 [0.901, 0.913] | 0.651 | 0.607 [0.585, 0.629] | 0.623 | 0.615 | 0.552 | Pass |
| anticancer/ general/ any/ classification | failed gate | 0.755 | 0.609 [0.598, 0.618] | 0.378 | 0.000 [0.000, 0.000] | 0.000 | 0.000 | 0.000 | Fail |
| general/ organism_specific/ acinetobacter_baumannii/ mbc/ classification | withdrawn (prior-shift) | 0.746 | 0.898 [0.840, 0.952] | 0.021 | 0.018 [0.011, 0.029] | 0.500 | 0.036 | 0.087 | Pass |
| general/ organism_specific/ acinetobacter_baumannii/ mbc/ regression | failed gate | — | — | — | — | — | — | — | Fail |
| general/ organism_specific/ acinetobacter_baumannii/ mic/ classification | withdrawn (prior-shift) | 0.457 | 0.946 [0.931, 0.958] | 0.355 | 0.195 [0.153, 0.232] | 0.642 | 0.299 | 0.339 | Pass |
| general/ organism_specific/ acinetobacter_baumannii/ mic/ regression | failed gate | — | — | — | — | — | — | — | Fail |
| general/ organism_specific/ bacillus_cereus/ mic/ classification | withdrawn (prior-shift) | 0.678 | 0.909 [0.860, 0.954] | 0.222 | 0.073 [0.051, 0.095] | 0.622 | 0.131 | 0.206 | Pass |
| general/ organism_specific/ bacillus_cereus/ mic/ regression | failed gate | — | — | — | — | — | — | — | Fail |
| general/ organism_specific/ bacillus_subtilis/ mbc/ regression | failed gate | — | — | — | — | — | — | — | Fail |
| general/ organism_specific/ bacillus_subtilis/ mic/ classification | withdrawn (prior-shift) | 0.507 | 0.957 [0.946, 0.967] | 0.492 | 0.303 [0.267, 0.338] | 0.782 | 0.437 | 0.470 | Pass |
| general/ organism_specific/ bacillus_subtilis/ mic/ regression | failed gate | — | — | — | — | — | — | — | Fail |
| general/ organism_specific/ candida/ mic/ regression | failed gate | — | — | — | — | — | — | — | Fail |
| general/ organism_specific/ candida_albicans/ mfc/ regression | failed gate | — | — | — | — | — | — | — | Fail |
| general/ organism_specific/ candida_albicans/ mic/ classification | withdrawn (prior-shift) | 0.581 | 0.908 [0.883, 0.927] | 0.115 | 0.094 [0.078, 0.117] | 0.715 | 0.166 | 0.235 | Pass |
| general/ organism_specific/ candida_albicans/ mic/ regression | failed gate | — | — | — | — | — | — | — | Fail |
| general/ organism_specific/ cryptococcus_neoformans/ mic/ classification | withdrawn (prior-shift) | 0.443 | 0.975 [0.957, 0.993] | 0.733 | 0.039 [0.028, 0.052] | 0.857 | 0.074 | 0.174 | Pass |
| general/ organism_specific/ enterobacter_cloacae/ mic/ classification | withdrawn (prior-shift) | 0.582 | 0.913 [0.830, 0.966] | 0.073 | 0.026 [0.015, 0.042] | 0.538 | 0.050 | 0.111 | Pass |
| general/ organism_specific/ enterococcus_faecalis/ mic/ classification | withdrawn (prior-shift) | 0.688 | 0.942 [0.921, 0.965] | 0.252 | 0.121 [0.100, 0.148] | 0.745 | 0.208 | 0.287 | Pass |
| general/ organism_specific/ enterococcus_faecium/ mic/ classification | withdrawn (prior-shift) | 0.641 | 0.895 [0.851, 0.936] | 0.075 | 0.036 [0.024, 0.050] | 0.646 | 0.069 | 0.141 | Pass |
| general/ organism_specific/ escherichia_coli/ ic50/ classification | withdrawn (prior-shift) | 0.414 | 0.968 [0.937, 0.999] | 0.780 | 0.034 [0.023, 0.046] | 0.840 | 0.065 | 0.161 | Pass |
| general/ organism_specific/ escherichia_coli/ mbc/ classification | withdrawn (prior-shift) | 0.582 | 0.930 [0.891, 0.960] | 0.334 | 0.061 [0.047, 0.078] | 0.766 | 0.114 | 0.202 | Pass |
| general/ organism_specific/ escherichia_coli/ mic/ classification | withdrawn (prior-shift) | 0.610 | 0.949 [0.939, 0.955] | 0.633 | 0.477 [0.443, 0.504] | 0.709 | 0.571 | 0.553 | Pass |
| general/ organism_specific/ klebsiella_pneumoniae/ mic/ classification | withdrawn (prior-shift) | 0.489 | 0.956 [0.943, 0.970] | 0.340 | 0.151 [0.121, 0.191] | 0.729 | 0.250 | 0.318 | Pass |
| general/ organism_specific/ listeria_monocytogenes/ mic/ classification | withdrawn (prior-shift) | 0.577 | 0.888 [0.842, 0.920] | 0.099 | 0.066 [0.039, 0.099] | 0.290 | 0.108 | 0.129 | Pass |
| general/ organism_specific/ micrococcus_luteus/ mic/ classification | withdrawn (prior-shift) | 0.657 | 0.907 [0.879, 0.942] | 0.271 | 0.152 [0.112, 0.186] | 0.595 | 0.242 | 0.287 | Pass |
| general/ organism_specific/ priestia_megaterium/ mic/ classification | withdrawn (prior-shift) | 0.574 | 0.943 [0.921, 0.960] | 0.367 | 0.051 [0.036, 0.067] | 0.625 | 0.095 | 0.169 | Pass |
| general/ organism_specific/ pseudomonas_aeruginosa/ mbc/ classification | withdrawn (prior-shift) | 0.745 | 0.874 [0.820, 0.922] | 0.046 | 0.036 [0.023, 0.051] | 0.692 | 0.069 | 0.148 | Pass |
| general/ organism_specific/ pseudomonas_aeruginosa/ mic/ classification | withdrawn (prior-shift) | 0.757 | 0.946 [0.933, 0.955] | 0.437 | 0.339 [0.299, 0.376] | 0.586 | 0.429 | 0.425 | Pass |
| general/ organism_specific/ salmonella_enterica/ mic/ classification | withdrawn (prior-shift) | 0.600 | 0.942 [0.919, 0.959] | 0.420 | 0.279 [0.239, 0.312] | 0.700 | 0.399 | 0.429 | Pass |
| general/ organism_specific/ staphylococcus_aureus/ mbc/ classification | withdrawn (prior-shift) | 0.506 | 0.926 [0.895, 0.953] | 0.072 | 0.052 [0.037, 0.065] | 0.688 | 0.096 | 0.175 | Pass |
| general/ organism_specific/ staphylococcus_aureus/ mic/ classification | withdrawn (prior-shift) | 0.784 | 0.939 [0.929, 0.947] | 0.547 | 0.469 [0.434, 0.499] | 0.603 | 0.528 | 0.506 | Pass |
| general/ organism_specific/ staphylococcus_epidermidis/ mic/ classification | withdrawn (prior-shift) | 0.524 | 0.973 [0.965, 0.980] | 0.495 | 0.309 [0.267, 0.349] | 0.754 | 0.439 | 0.470 | Pass |
| general/ organism_specific/ streptococcus_pyogenes/ mic/ classification | withdrawn (prior-shift) | 0.590 | 0.932 [0.876, 0.978] | 0.236 | 0.040 [0.026, 0.054] | 0.844 | 0.077 | 0.176 | Pass |

## Table S3. Out-of-fold kNN classification validation (all served and withheld endpoints)

`Table_S3_knn_classification_validation.csv` — 20 endpoints (5 activity classes and 15 biological targets) under 5-fold 40% CD-HIT grouped cross-validation.

| Kind | Endpoint | n (Pos.) | ROC-AUC [95% CI] | PR-AUC [95% CI] | Brier | ECE | Unif. ROC | Null p |
| :---: | :--------- | :-----: | :----------: | :----------: | :---: | :---: | :---: | :---: |
| Class | antibacterial | 23646 (18526) | 0.819 [0.814, 0.826] | 0.938 [0.935, 0.941] | 0.196 | 0.223 | 0.810 | <1e-16 |
| Class | antifungal | 23646 (5404) | 0.760 [0.753, 0.766] | 0.497 [0.484, 0.511] | 0.153 | 0.072 | 0.747 | <1e-16 |
| Class | anticancer | 23646 (3717) | 0.737 [0.728, 0.748] | 0.425 [0.408, 0.442] | 0.116 | 0.050 | 0.724 | <1e-16 |
| Class | antiviral | 23646 (1979) | 0.818 [0.807, 0.828] | 0.536 [0.515, 0.558] | 0.056 | 0.034 | 0.809 | <1e-16 |
| Class | antiparasitic | 23646 (349) | 0.711 [0.685, 0.736] | 0.129 [0.095, 0.166] | 0.014 | 0.006 | 0.706 | <1e-16 |
| Target | Escherichia coli | 23646 (10128) | 0.795 [0.790, 0.801] | 0.739 [0.731, 0.749] | 0.195 | 0.107 | 0.785 | <1e-16 |
| Target | Staphylococcus aureus | 23646 (9083) | 0.797 [0.791, 0.803] | 0.706 [0.696, 0.715] | 0.187 | 0.098 | 0.786 | <1e-16 |
| Target | Pseudomonas aeruginosa | 23646 (6528) | 0.799 [0.792, 0.805] | 0.629 [0.619, 0.641] | 0.156 | 0.066 | 0.788 | <1e-16 |
| Target | Candida albicans | 23646 (3434) | 0.771 [0.761, 0.779] | 0.405 [0.387, 0.422] | 0.107 | 0.038 | 0.759 | <1e-16 |
| Target | Bacillus subtilis | 23646 (3286) | 0.794 [0.784, 0.803] | 0.476 [0.457, 0.495] | 0.097 | 0.035 | 0.781 | <1e-16 |
| Target | Klebsiella pneumoniae | 23646 (2455) | 0.773 [0.763, 0.782] | 0.369 [0.349, 0.389] | 0.080 | 0.030 | 0.760 | <1e-16 |
| Target | Staphylococcus epidermidis | 23646 (2359) | 0.818 [0.808, 0.828] | 0.436 [0.416, 0.455] | 0.072 | 0.026 | 0.808 | <1e-16 |
| Target | Acinetobacter baumannii | 23646 (2226) | 0.818 [0.809, 0.828] | 0.428 [0.408, 0.450] | 0.069 | 0.026 | 0.806 | <1e-16 |
| Target | Enterococcus faecalis | 23646 (1864) | 0.771 [0.761, 0.783] | 0.315 [0.294, 0.336] | 0.064 | 0.024 | 0.758 | <1e-16 |
| Target | Salmonella enterica | 23646 (1858) | 0.793 [0.782, 0.805] | 0.375 [0.353, 0.401] | 0.060 | 0.025 | 0.780 | <1e-16 |
| Target | Micrococcus luteus | 23646 (1322) | 0.793 [0.779, 0.805] | 0.346 [0.319, 0.372] | 0.044 | 0.020 | 0.784 | <1e-16 |
| Target | Salmonella typhimurium | 23646 (930) | 0.791 [0.774, 0.807] | 0.311 [0.281, 0.339] | 0.032 | 0.011 | 0.785 | <1e-16 |
| Target | Listeria monocytogenes | 23646 (829) | 0.769 [0.752, 0.786] | 0.257 [0.230, 0.289] | 0.030 | 0.014 | 0.762 | <1e-16 |
| Target | Enterococcus faecium | 23646 (746) | 0.748 [0.729, 0.768] | 0.227 [0.194, 0.261] | 0.028 | 0.014 | 0.739 | <1e-16 |
| Target | Bacillus cereus | 23646 (703) | 0.769 [0.750, 0.790] | 0.315 [0.278, 0.355] | 0.024 | 0.011 | 0.764 | <1e-16 |

## Table S4. Out-of-fold kNN quantitative potency with conformal intervals (12 endpoints)

`Table_S4_knn_quantitative_potency.csv` — 12 quantitative potency endpoints comparing full coverage against the uncertainty-gated high-trust subset (HT).

| Endpoint | n (Eval.) | MAE | RMSE | $R^2$ | $\rho$ | PI90 Cov (W) | Served | HT n (Cov) | HT MAE | HT $R^2$ | MAE $\Delta$\% |
| :--------- | :-----: | :---: | :---: | :---: | :---: | :-------: | :---: | :------: | :---: | :---: | :---: |
| Escherichia coli / MIC | 10456 (9616) | 0.457 | 0.606 | 0.356 | 0.574 | 0.900 (2.06) | Yes | 6697 (0.70) | 0.402 | 0.413 | 12.1% |
| Staphylococcus aureus / MIC | 9780 (8971) | 0.481 | 0.624 | 0.283 | 0.524 | 0.900 (2.15) | Yes | 6003 (0.67) | 0.425 | 0.357 | 11.6% |
| Pseudomonas aeruginosa / MIC | 7095 (6277) | 0.421 | 0.567 | 0.361 | 0.584 | 0.901 (1.88) | Yes | 4439 (0.71) | 0.370 | 0.409 | 12.1% |
| Candida albicans / MIC | 3314 (2419) | 0.485 | 0.656 | 0.252 | 0.506 | 0.899 (2.50) | Yes | 1133 (0.47) | 0.379 | 0.410 | 21.9% |
| Bacillus subtilis / MIC | 3216 (2369) | 0.427 | 0.587 | 0.420 | 0.622 | 0.899 (2.16) | Yes | 1307 (0.55) | 0.347 | 0.548 | 18.7% |
| Klebsiella pneumoniae / MIC | 2983 (2191) | 0.399 | 0.549 | 0.465 | 0.656 | 0.901 (1.88) | Yes | 1164 (0.53) | 0.337 | 0.576 | 15.5% |
| Staphylococcus epidermidis / MIC | 2506 (1758) | 0.394 | 0.531 | 0.422 | 0.633 | 0.900 (2.08) | Yes | 952 (0.54) | 0.341 | 0.472 | 13.4% |
| Acinetobacter baumannii / MIC | 2452 (1756) | 0.420 | 0.549 | 0.459 | 0.650 | 0.900 (2.02) | Yes | 901 (0.51) | 0.350 | 0.585 | 16.6% |
| Enterococcus faecalis / MIC | 2115 (1306) | 0.413 | 0.557 | 0.383 | 0.635 | 0.900 (2.08) | Yes | 597 (0.46) | 0.354 | 0.521 | 14.3% |
| Salmonella enterica / MIC | 1947 (1210) | 0.425 | 0.587 | 0.520 | 0.686 | 0.900 (2.07) | Yes | 542 (0.45) | 0.331 | 0.708 | 22.1% |
| Staphylococcus aureus / MBC | 1590 (932) | 0.440 | 0.586 | 0.301 | 0.569 | 0.898 (2.48) | Yes | 463 (0.50) | 0.382 | 0.340 | 13.1% |
| Escherichia coli / MBC | 1553 (851) | 0.417 | 0.566 | 0.306 | 0.557 | 0.901 (2.02) | Yes | 419 (0.49) | 0.352 | 0.390 | 15.6% |

## Table S5. Feature-block ablation behind the shuffled-decoy shortcut

`Table_S5_feature_block_shortcut_learning.csv` — 8 evaluations comparing physicochemical descriptors, amino-acid composition, their union, and 320-dimensional ESM-2 embeddings against composition-matched shuffled decoys.

| Task | Feature Block | Thr. | ROC-AUC [95% CI] | PR-AUC | Acc. | Bal. Acc. | Prec. | Rec. | F1 | MCC |
| :-------------- | :------------------------ | :---: | :---------------------: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| antibacterial | composition | 0.143 | 0.5839 [0.5738, 0.5946] | 0.2124 | 0.4810 | 0.6180 | 0.256 | 0.845 | 0.393 | 0.198 |
| antibacterial | descriptors | 0.339 | 0.6597 [0.6481, 0.6692] | 0.2708 | 0.5733 | 0.6429 | 0.284 | 0.758 | 0.413 | 0.228 |
| antibacterial | descriptors_composition | 0.172 | 0.6224 [0.6131, 0.6315] | 0.2390 | 0.5328 | 0.6320 | 0.270 | 0.796 | 0.403 | 0.214 |
| antibacterial | esm2 | 0.434 | 0.9999 [0.9998, 0.9999] | 0.9995 | 0.9944 | 0.9934 | 0.980 | 0.992 | 0.986 | 0.983 |
| anticancer | composition | 0.172 | 0.5774 [0.5626, 0.5952] | 0.1150 | 0.4777 | 0.5600 | 0.117 | 0.662 | 0.199 | 0.072 |
| anticancer | descriptors | 0.404 | 0.6153 [0.5969, 0.6348] | 0.1580 | 0.6239 | 0.5643 | 0.128 | 0.490 | 0.203 | 0.079 |
| anticancer | descriptors_composition | 0.208 | 0.6166 [0.5986, 0.6343] | 0.1488 | 0.5631 | 0.5926 | 0.133 | 0.629 | 0.220 | 0.111 |
| anticancer | esm2 | 0.259 | 0.9999 [0.9998, 0.9999] | 0.9987 | 0.9958 | 0.9922 | 0.970 | 0.988 | 0.979 | 0.976 |

\endgroup

---

# References

(1) Pirtskhalava, M.; Amstrong, A. A.; Grigolava, M.; Chubinidze, M.; Alimbarashvili, E.; Vishnepolsky, B.; Gabrielian, A.; Rosenthal, A.; Hurt, D. E.; Tartakovsky, M. DBAASP v3: Database of Antimicrobial/Cytotoxic Activity and Structure of Peptides as a Resource for Development of New Therapeutics. *Nucleic Acids Res.* **2021**, *49* (D1), D288–D297. DOI: 10.1093/nar/gkaa991.

(2) Ma, T.; Huang, Y.; Liu, H.; Wu, W.; Ren, L.; Akhtar, F.; Nawaz, M.; Hua, Z.; Zheng, H.; Lao, X. DRAMP 5.0: An Update Integrating Sequence and Structure in a Novel FASTS Format for AI-Driven Design of Antimicrobial Peptides. *Nucleic Acids Res.* **2026**, *54* (D1), advance article. DOI: 10.1093/nar/gkag989.

(3) Wang, G.; Li, X.; Wang, Z. APD3: The Antimicrobial Peptide Database as a Tool for Research and Education. *Nucleic Acids Res.* **2016**, *44* (D1), D1087–D1093. DOI: 10.1093/nar/gkv1278.

(4) Yao, L.; Guan, J.; Xie, P.; Chung, C. R.; Zhao, Z.; Dong, D.; Guo, Y.; Zhang, W.; Deng, J.; Pang, Y.; Liu, Y.; Peng, Y.; Horng, J. T.; Chiang, Y. C.; Lee, T. Y. dbAMP 3.0: Updated Resource of Antimicrobial Activity and Structural Annotation of Peptides in the Post-Pandemic Era. *Nucleic Acids Res.* **2025**, *53* (D1), D364–D376. DOI: 10.1093/nar/gkae1019.

(5) Gawde, U.; Chakraborty, S.; Waghu, F. H.; Barai, R. S.; Khanderkar, A.; Indraguru, R.; Shirsat, T.; Idicula-Thomas, S. CAMPR4: A Database of Natural and Synthetic Antimicrobial Peptides. *Nucleic Acids Res.* **2023**, *51* (D1), D377–D384. DOI: 10.1093/nar/gkac933.

(6) Lin, Z.; Akin, H.; Rao, R.; Hie, B.; Zhu, Z.; Lu, W.; Smetanin, N.; Verkuil, R.; Kabeli, O.; Shmueli, Y.; dos Santos Costa, A.; Fazel-Zarandi, M.; Sercu, T.; Candido, S.; Rives, A. Evolutionary-Scale Prediction of Atomic-Level Protein Structure with a Language Model. *Science* **2023**, *379* (6637), 1123–1130. DOI: 10.1126/science.ade2574.

(7) Tropsha, A. Best Practices for QSAR Model Development, Validation, and Exploitation. *Mol. Inf.* **2010**, *29* (6–7), 476–488. DOI: 10.1002/minf.201000061.

(8) The UniProt Consortium. UniProt: The Universal Protein Knowledgebase in 2025. *Nucleic Acids Res.* **2025**, *53* (D1), D609–D617. DOI: 10.1093/nar/gkae1010.

(9) Li, W.; Godzik, A. Cd-hit: A Fast Program for Clustering and Comparing Large Sets of Protein or Nucleotide Sequences. *Bioinformatics* **2006**, *22* (13), 1658–1659. DOI: 10.1093/bioinformatics/btl158.

(10) Fu, L.; Niu, B.; Zhu, Z.; Wu, S.; Li, W. CD-HIT: Accelerated for Clustering the Next-Generation Sequencing Data. *Bioinformatics* **2012**, *28* (23), 3150–3152. DOI: 10.1093/bioinformatics/bts565.

(11) Wang, C.; Wu, Q.; Weimer, M.; Zhu, E. FLAML: A Fast and Lightweight AutoML Library. *Proc. Mach. Learn. Syst. (MLSys)* **2021**, *3*, 434–447. DOI: 10.48550/arXiv.1911.04706.

(12) Chen, T.; Guestrin, C. XGBoost: A Scalable Tree Boosting System. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*; ACM: New York, 2016; pp 785–794. DOI: 10.1145/2939672.2939785.

(13) Pedregosa, F.; Varoquaux, G.; Gramfort, A.; Michel, V.; Thirion, B.; Grisel, O.; Blondel, M.; Prettenhofer, P.; Weiss, R.; Dubourg, V.; Vanderplas, J.; Passos, A.; Cournapeau, D.; Brucher, M.; Perrot, M.; Duchesnay, É. Scikit-learn: Machine Learning in Python. *J. Mach. Learn. Res.* **2011**, *12*, 2825–2830. DOI: 10.48550/arXiv.1201.0490.

(14) Tomek, I. Two Modifications of CNN. *IEEE Trans. Syst., Man, Cybern.* **1976**, *SMC-6* (11), 769–772. DOI: 10.1109/TSMC.1976.4309452.

(15) Rücker, C.; Rücker, G.; Meringer, M. *y*-Randomization and Its Variants in QSPR/QSAR. *J. Chem. Inf. Model.* **2007**, *47* (6), 2345–2357. DOI: 10.1021/ci700157b.

(16) Welch, B. L. The Generalization of 'Student's' Problem When Several Different Population Variances Are Involved. *Biometrika* **1947**, *34* (1–2), 28–35. DOI: 10.1093/biomet/34.1-2.28.

(17) Kruskal, W. H.; Wallis, W. A. Use of Ranks in One-Criterion Variance Analysis. *J. Am. Stat. Assoc.* **1952**, *47* (260), 583–621. DOI: 10.1080/01621459.1952.10483441.

(18) Netzeva, T. I.; Worth, A. P.; Aldenberg, T.; Benigni, R.; Cronin, M. T. D.; Gramatica, P.; Jaworska, J. S.; Kahn, S.; Klopman, G.; Marchant, C. A.; Myatt, G.; Nikolova-Jeliazkova, N.; Patlewicz, G. Y.; Perkins, R.; Roberts, D. W.; Schultz, T. W.; Stanton, D. T.; van de Sandt, J. J. M.; Tong, W.; Veith, G.; Yang, C. Current Status of Methods for Defining the Applicability Domain of (Quantitative) Structure-Activity Relationships. *Altern. Lab. Anim.* **2005**, *33* (2), 155–173. DOI: 10.1177/026119290503300209.

(19) Kish, L. *Survey Sampling*; John Wiley & Sons: New York, 1965.

(20) Vovk, V.; Gammerman, A.; Shafer, G. *Algorithmic Learning in a Random World*; Springer: New York, 2005. DOI: 10.1007/b106715.

(21) Lei, J.; G'Sell, M.; Rinaldo, A.; Tibshirani, R. J.; Wasserman, L. Distribution-Free Predictive Inference for Regression. *J. Am. Stat. Assoc.* **2018**, *113* (523), 1094–1111. DOI: 10.1080/01621459.2017.1307116.

(22) Osorio, D.; Rondón-Villarreal, P.; Torres, R. Peptides: A Package for Data Mining of Antimicrobial Peptides. *R J.* **2015**, *7* (1), 4–14. DOI: 10.32614/RJ-2015-001.

(23) Cock, P. J. A.; Antao, T.; Chang, J. T.; Chapman, B. A.; Cox, C. J.; Dalke, A.; Friedberg, I.; Hamelryck, T.; Kauff, F.; Wilczynski, B.; de Hoon, M. J. L. Biopython: Freely Available Python Tools for Computational Molecular Biology and Bioinformatics. *Bioinformatics* **2009**, *25* (11), 1422–1423. DOI: 10.1093/bioinformatics/btp163.

(24) Kyte, J.; Doolittle, R. F. A Simple Method for Displaying the Hydropathic Character of a Protein. *J. Mol. Biol.* **1982**, *157* (1), 105–132. DOI: 10.1016/0022-2836(82)90515-0.

(25) Eisenberg, D.; Weiss, R. M.; Terwilliger, T. C. The Helical Hydrophobic Moment: A Measure of the Amphiphilicity of a Helix. *Nature* **1982**, *299* (5881), 371–374. DOI: 10.1038/299371a0.

(26) Boman, H. G. Antibacterial Peptides: Basic Facts and Emerging Concepts. *J. Intern. Med.* **2003**, *254* (3), 197–215. DOI: 10.1046/j.1365-2796.2003.01228.x.

(27) Guruprasad, K.; Reddy, B. V. B.; Pandit, M. W. Correlation between Stability of a Protein and Its Dipeptide Composition: A Novel Approach for Predicting *In Vivo* Stability of a Protein from Its Primary Sequence. *Protein Eng., Des. Sel.* **1990**, *4* (2), 155–161. DOI: 10.1093/protein/4.2.155.

(28) Ikai, A. Thermostability and Aliphatic Index of Globular Proteins. *J. Biochem.* **1980**, *88* (6), 1895–1898. DOI: 10.1093/oxfordjournals.jbchem.a133168.

(29) Wildman, S. A.; Crippen, G. M. Prediction of Physicochemical Parameters by Atomic Contributions. *J. Chem. Inf. Comput. Sci.* **1999**, *39* (5), 868–873. DOI: 10.1021/ci990307l.

(30) Landrum, G. RDKit: Open-Source Cheminformatics Software. https://www.rdkit.org. DOI: 10.5281/zenodo.591637.

(31) Riniker, S.; Landrum, G. A. Better Informed Distance Geometry: Using What We Know To Improve Conformation Generation. *J. Chem. Inf. Model.* **2015**, *55* (12), 2562–2574. DOI: 10.1021/acs.jcim.5b00654.

(32) Halgren, T. A. Merck Molecular Force Field. I. Basis, Form, Scope, Parameterization, and Performance of MMFF94. *J. Comput. Chem.* **1996**, *17* (5–6), 490–519. DOI: 10.1002/(SICI)1096-987X(199604)17:5/6<490::AID-JCC1>3.0.CO;2-P.

(33) Rappé, A. K.; Casewit, C. J.; Colwell, K. S.; Goddard, W. A., III; Skiff, W. M. UFF, a Full Periodic Table Force Field for Molecular Mechanics and Molecular Dynamics Simulations. *J. Am. Chem. Soc.* **1992**, *114* (25), 10024–10035. DOI: 10.1021/ja00051a040.

(34) McInnes, L.; Healy, J.; Melville, J. UMAP: Uniform Manifold Approximation and Projection. *J. Open Source Software* **2018**, *3* (29), 861. DOI: 10.21105/joss.00861.

(35) Jumper, J.; Evans, R.; Pritzel, A.; Green, T.; Figurnov, M.; Ronneberger, O.; Tunyasuvunakool, K.; Bates, R.; Žídek, A.; Potapenko, A.; Bridgland, A.; Meyer, C.; Kohl, S. A. A.; Ballard, A. J.; Cowie, A.; Romera-Paredes, B.; Nikolov, S.; Jain, R.; Adler, J.; Back, T.; Petersen, S.; Reiman, D.; Clancy, E.; Zielinski, M.; Steinegger, M.; Pacholska, M.; Berghammer, T.; Bodenstein, S.; Silver, D.; Vinyals, O.; Senior, A. W.; Kavukcuoglu, K.; Kohli, P.; Hassabis, D. Highly Accurate Protein Structure Prediction with AlphaFold. *Nature* **2021**, *596* (7873), 583–589. DOI: 10.1038/s41586-021-03819-2.

(36) Mirdita, M.; Schütze, K.; Moriwaki, Y.; Heo, L.; Ovchinnikov, S.; Steinegger, M. ColabFold: Making Protein Folding Accessible to All. *Nat. Methods* **2022**, *19* (6), 679–682. DOI: 10.1038/s41592-022-01488-1.

(37) Mistry, J.; Chuguransky, S.; Williams, L.; Qureshi, M.; Salazar, G. A.; Sonnhammer, E. L. L.; Tosatto, S. C. E.; Paladin, L.; Raj, S.; Richardson, L. J.; Finn, R. D.; Bateman, A. Pfam: The Protein Families Database in 2021. *Nucleic Acids Res.* **2021**, *49* (D1), D412–D419. DOI: 10.1093/nar/gkaa913.

(38) Eddy, S. R. Accelerated Profile HMM Searches. *PLoS Comput. Biol.* **2011**, *7* (10), e1002195. DOI: 10.1371/journal.pcbi.1002195.

(39) Camacho, C.; Coulouris, G.; Avagyan, V.; Ma, N.; Papadopoulos, J.; Bealer, K.; Madden, T. L. BLAST+: Architecture and Applications. *BMC Bioinf.* **2009**, *10*, 421. DOI: 10.1186/1471-2105-10-421.

(40) Sehnal, D.; Bittrich, S.; Deshpande, M.; Svobodová, R.; Berka, K.; Bazgier, V.; Velankar, S.; Burley, S. K.; Koča, J.; Rose, A. S. Mol* Viewer: Modern Web App for 3D Visualization and Analysis of Large Biomolecular Structures. *Nucleic Acids Res.* **2021**, *49* (W1), W431–W437. DOI: 10.1093/nar/gkab314.

(41) Benjamini, Y.; Hochberg, Y. Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing. *J. R. Stat. Soc., Ser. B* **1995**, *57* (1), 289–300. DOI: 10.1111/j.2517-6161.1995.tb02031.x.

(42) Elnaggar, A.; Heinzinger, M.; Dallago, C.; Rehawi, G.; Wang, Y.; Jones, L.; Gibbs, T.; Feher, T.; Angerer, C.; Steinegger, M.; Bhowmik, D.; Rost, B. ProtTrans: Toward Understanding the Language of Life Through Self-Supervised Learning. *IEEE Trans. Pattern Anal. Mach. Intell.* **2022**, *44* (10), 7112–7127. DOI: 10.1109/TPAMI.2021.3095381.

(43) Li, C.; Sutherland, D.; Hammond, S. A.; Yang, C.; Taho, F.; Bergman, L.; Houston, S.; Warren, R. L.; Wong, T.; Hoang, L. M. N.; Cameron, C. E.; Helbing, C. C.; Birol, I. AMPlify: Attentive Deep Learning Model for Discovery of Novel Antimicrobial Peptides Effective against WHO Priority Pathogens. *BMC Genomics* **2022**, *23*, 77. DOI: 10.1186/s12864-022-08310-4.

(44) Santos-Júnior, C. D.; Pan, S.; Zhao, X.-M.; Coelho, L. P. Macrel: Antimicrobial Peptide Screening in Genomes and Metagenomes. *PeerJ* **2020**, *8*, e10555. DOI: 10.7717/peerj.10555.

(45) Agrawal, P.; Bhagat, D.; Mahalwal, M.; Sharma, N.; Raghava, G. P. S. AntiCP 2.0: An Updated Model for Predicting Anticancer Peptides. *Briefings Bioinf.* **2021**, *22* (3), bbaa153. DOI: 10.1093/bib/bbaa153.

(46) Rathore, A. S.; Kumar, N.; Choudhury, S.; et al.; Raghava, G. P. S. Prediction of Hemolytic Peptides and Their Hemolytic Concentration. *Commun. Biol.* **2025**, *8*, 161. DOI: 10.1038/s42003-025-07615-w.

(47) Sharma, N.; Patiyal, S.; Dhall, A.; Pande, A.; Arora, C.; Raghava, G. P. S. AlgPred 2.0: An Improved Method for Predicting Allergenic Proteins and Mapping of IgE Epitopes. *Briefings Bioinf.* **2021**, *22* (4), bbaa294. DOI: 10.1093/bib/bbaa294.

(48) Bairoch, A. The Cellosaurus, a Cell-Line Knowledge Resource. *J. Biomol. Tech.* **2018**, *29* (2), 25–38. DOI: 10.7171/jbt.18-2902-002.

(49) Lin, L. I. A Concordance Correlation Coefficient to Evaluate Reproducibility. *Biometrics* **1989**, *45* (1), 255–268. DOI: 10.2307/2532051.

(50) Mathur, D.; Prakash, S.; Anand, P.; Kaur, H.; Agrawal, P.; Mehta, A.; Kumar, R.; Singh, S.; Raghava, G. P. S. PEPlife: A Repository of the Half-Life of Peptides. *Sci. Rep.* **2016**, *6*, 36617. DOI: 10.1038/srep36617.

(51) Gasteiger, E.; Hoogland, C.; Gattiker, A.; Duvaud, S.; Wilkins, M. R.; Appel, R. D.; Bairoch, A. Protein Identification and Analysis Tools on the ExPASy Server. In *The Proteomics Protocols Handbook*; Walker, J. M., Ed.; Humana Press: Totowa, NJ, 2005; pp 571–607. DOI: 10.1385/1-59259-890-0:571.

(52) Rawlings, N. D.; Barrett, A. J.; Thomas, P. D.; Huang, X.; Bateman, A.; Finn, R. D. The MEROPS Database of Proteolytic Enzymes, Their Substrates and Inhibitors in 2017 and a Comparison with Peptidases in the PANTHER Database. *Nucleic Acids Res.* **2018**, *46* (D1), D624–D632. DOI: 10.1093/nar/gkx1134.

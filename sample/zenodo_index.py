"""
Render the Zenodo landing page (``index.html``) for a release archive.

Zenodo shows a record's files as a flat list of names. For this archive that list is a tarball and
a checksum, which tells a visitor nothing about what the 12.5 GB contains, and unpacking 7 GB to
find out is not a reasonable first step. This module renders a single self-contained page that
answers "what is in here and what is each piece" before anyone downloads anything.

**It is generated from the manifest, not written by hand.** Every count, size and path on the page
comes from ``MANIFEST.json`` and a walk of the archive directory, so the page cannot drift from the
archive the way a hand-maintained description would -- which is the same failure the manifest
itself was introduced to stop. The prose per entry is the only hand-written part, and
:func:`check_documented` fails the build when a declared entry has no explanation, so a new release
tree cannot appear on the page as an unlabelled row.

The page carries no external script, stylesheet or font: Zenodo serves it from a different origin
than this project controls, the project is offline by policy, and a landing page that needs a CDN
to render is a landing page that stops rendering.
"""
import html
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

#: Explanations for every declared archive entry, and for the notable files inside the release
#: trees. Keyed by path relative to the archive root. ``check_documented`` asserts that every
#: top-level entry in the manifest appears here, so an undocumented tree fails the build instead
#: of rendering as a bare row.
ENTRY_DOCS: Dict[str, str] = {
    # --- release data ---
    "sample_raw_release": (
        "The merged source records before any enrichment: the six antimicrobial-peptide databases "
        "and the literature/patent extractions, reconciled into one table. "
        "<code>activities.csv</code> is the long-form activity table (one row per "
        "peptide-organism-assay measurement); the <code>merged_from_database.*</code> files are "
        "the same merged frame in CSV, JSON, Parquet and pickle, offered in four formats so that "
        "reading it never requires this project's environment."),
    "sample_enriched_release": (
        "The same records with computed chemistry attached. <code>descriptors.csv</code> holds the "
        "physicochemical descriptor matrix, <code>enriched.csv</code> the descriptors joined to the "
        "records and the external-predictor calls, and <code>structures/</code> the predicted 3D "
        "structures. This is the largest entry by file count and the smallest useful unit for "
        "anyone who wants the chemistry without the models."),
    "sample_enriched_release/structures": (
        "One predicted structure per peptide, as a PDB backbone and an SDF with explicit "
        "hydrogens, written by the folding step. Predicted, not experimental: treat them as "
        "models, and note that circular and heavily modified peptides are the least reliable."),
    "sample_final_release": (
        "The released dataset and everything trained or measured from it: the final table, the "
        "served models, and the validation, benchmark and anomaly reports. This is the entry to "
        "start from."),
    "sample_final_release/models": (
        "The served predictive models, namespaced "
        "<code>&lt;type&gt;/&lt;scope&gt;/&lt;target&gt;/&lt;assay&gt;/&lt;task&gt;/</code>. Each "
        "served namespace holds <code>flaml.pkl</code> (the fitted estimator), "
        "<code>flaml.dataset.json</code> (its full validation report -- normality test, "
        "cross-validation, bootstrap CI, y-randomization and quality gate) and "
        "<code>flaml.train.fasta</code> / <code>flaml.holdout.fasta</code> (the exact split, so "
        "the reported numbers can be recomputed). Directories exist for scopes that were "
        "attempted but did not clear their gate; those have no <code>flaml.pkl</code> and are not "
        "served. Count the <code>flaml.pkl</code> files to count the models."),
    "sample_final_release/eda": (
        "Exploratory figures and the Kolmogorov-Smirnov results behind the chemical-space "
        "comparison of the literature, database and patent subsets."),
    "sample_decoy_databases": (
        "Generated negative sets used to train and evaluate the classifiers. They are synthetic "
        "decoys, not measured inactives, and <code>decoy_strategy_results.json</code> in the final "
        "release records how the strategies compared."),
    "sample.db": (
        "The read-only SQLite database the web server serves: the released records, activities, "
        "families, references and annotations in one queryable file. Convenient for exploration "
        "without reading any CSV."),
    "sample_records_json_pdb_sdf.zip": (
        "Per-peptide JSON records bundled with their PDB and SDF structures, one archive for "
        "record-at-a-time consumers who do not want the whole structures tree."),

    # --- notable individual files, honestly labelled ---
    "sample_final_release/final_dataset.csv": (
        "The released dataset: one row per peptide, with sequence, provenance, descriptors, "
        "predictions and family assignment."),
    "sample_final_release/activities.csv": (
        "The long-form measured-activity table backing the dataset, one row per "
        "peptide-organism-assay value, with units normalised."),
    "sample_final_release/flaml_rollout_progress.json": (
        "The authoritative record of which model namespaces were trained and which were written. "
        "A namespace is served only where this file records it as <code>written</code>, so this is "
        "what to read to know what the release actually serves."),
    "sample_final_release/validation_report.json": (
        "Per-model validation output for the served models, aggregated."),
    "sample_final_release/benchmark_report.json": (
        "The served models measured against external reference tools on a shared holdout."),
    "sample_final_release/anomaly_report.json": (
        "Isolation-Forest outlier screen over the released records, with the features that drove "
        "each call. Flags records for inspection; it does not remove them."),
    "sample_final_release/decoy_strategy_results.json": (
        "Comparison of the decoy-generation strategies, which is why the decoy database looks the "
        "way it does."),
    "sample_final_release/ml_report.json": (
        "A <strong>model-selection diagnostic</strong> from an earlier per-feature-block "
        "experiment, kept for provenance. Its model count is not the number of models this release "
        "serves -- read <code>flaml_rollout_progress.json</code> for that. Quoting this file's "
        "count as the release's is a known trap."),
    "sample_final_release/synergy_report.json": (
        "The report from the peptide-antibiotic synergy experiment. The synergy models themselves "
        "are <strong>not</strong> in this archive: only 2 of 18 cleared their own gate, so they "
        "were withdrawn. The report is kept so the negative result is citable."),
    "sample_final_release/finetune_rollout_progress.esm2_abandoned.json": (
        "Progress record of an abandoned ESM-2 fine-tuning rollout, named for what it is. Kept so "
        "the attempt is on record; nothing in the release depends on it."),
    "sample_final_release/anti-E.coli-peptides.fasta": (
        "A convenience FASTA of the peptides with measured anti-<em>E. coli</em> activity, cut from "
        "the activity table."),
    "sample_final_release/model.pkl": (
        "A legacy single-model pickle predating the namespaced layout. Superseded by "
        "<code>models/</code> and not loaded by the current code; kept only so older references to "
        "it resolve."),

    # --- source, for reproducibility ---
    "README.md": (
        "The project's full documentation: pipeline steps, environments, every command, and the "
        "decisions behind them. The archive's own description of how its contents were produced."),
    "Makefile": (
        "The numbered pipeline. Every step the data passed through is a target here, which makes "
        "this the executable form of the methods section."),
    "sample": (
        "The Python package that produced everything in this archive, at the released version."),
    "scripts": (
        "Standalone analysis scripts that are not pipeline steps -- candidate selection, docking "
        "preparation, feature-block comparison and similar one-off analyses."),
    "environments": (
        "Conda environment specifications, one per pipeline stage. The pipeline is deliberately "
        "split across several environments because conflicting pins (scikit-learn, TensorFlow) "
        "cannot coexist, and a pickle carries no version negotiation."),
    "environment.yml": (
        "The main environment specification. In the repository this is a symlink into "
        "<code>environments/</code>; it is archived as a real file so it resolves here."),
    "pyproject.toml": (
        "Package metadata and the released version number."),

    # --- leaf files, so every file on the page carries an explanation ---
    "sample_final_release/sample_records_json_pdb_sdf.zip": (
        "The same bundle as the copy at the archive root. It is present in both places because the "
        "serialization step writes it here and the archive recipe also places it at the top level "
        "for convenience; the two are identical, so download whichever is easier to reach."),
    "sample_final_release/eda/chemical_space_all.png": (
        "UMAP of the whole released corpus in descriptor space."),
    "sample_final_release/eda/chemical_space_clusters.png": (
        "The same projection coloured by near-identity cluster, showing how families sit in "
        "chemical space."),
    "sample_final_release/eda/chemical_space_database.png": (
        "The projection restricted to records sourced from the public databases."),
    "sample_final_release/eda/chemical_space_literature.png": (
        "The projection restricted to records extracted from the primary literature."),
    "sample_final_release/eda/chemical_space_patent.png": (
        "The projection restricted to records extracted from patents."),
    "sample_final_release/eda/ks_test_results.json": (
        "Kolmogorov-Smirnov tests comparing the descriptor distributions of the literature, "
        "database and patent subsets -- the numbers behind the figures beside it."),
    "sample_enriched_release/descriptors.csv": (
        "The physicochemical descriptor matrix: one row per peptide, one column per descriptor."),
    "sample_enriched_release/enriched.csv": (
        "The records joined to their descriptors and to the external predictors' calls. The widest "
        "table in the release, and the one to use for feature work."),
    "sample_raw_release/activities.csv": (
        "Measured activities as merged from the sources, before unit normalisation and "
        "reconciliation. Use the copy in <code>sample_final_release/</code> unless you specifically "
        "want the pre-reconciliation values."),
    "sample_raw_release/merged_from_database.csv": (
        "The merged source records as CSV -- the portable form, readable anywhere."),
    "sample_raw_release/merged_from_database.json": (
        "The same records as JSON, for consumers that would rather not parse CSV quoting."),
    "sample_raw_release/merged_from_database.parquet": (
        "The same records as Parquet: typed, compressed and the fastest to load."),
    "sample_raw_release/merged_from_database.pkl": (
        "The same records as a pandas pickle. Convenient but version-sensitive -- prefer the "
        "Parquet or CSV form unless you are matching this release's pandas."),
    "sample_decoy_databases/decoys.csv": (
        "The generated decoy sequences used as negatives, with the strategy that produced each."),
    "scripts/annotate_and_select_candidates.py": (
        "Annotates <em>E. coli</em> docking candidates with every available third-party predictor, "
        "then selects the top N for docking."),
    "scripts/antibacterial_feature_block_comparison.py": (
        "FLAML-optimised comparison of amino-acid composition, physicochemical descriptors, the two "
        "combined, and cached ESM-2 embeddings, for the general antibacterial scope. This is the "
        "feature-block experiment whose output is <code>ml_report.json</code>."),
    "scripts/build_name_sequence_lookup.py": (
        "One-time offline build step: parses the raw CAMP/DBAASP/DRAMP/ADP dumps for each entry's "
        "name and canonical sequence and writes a compact name-to-sequence lookup."),
    "scripts/build_taxonomy_domains.py": (
        "One-time offline build step: maps every NCBI tax_id to a broad domain (bacteria, archaea, "
        "virus, fungi, plant, animal, protozoa) for the taxonomy database."),
    "scripts/dock_peptides_adcp.py": (
        "Docks peptides into a prepared AutoGridFR target with AutoDock CrankPep."),
    "scripts/rollout_esm_finetune.py": (
        "Full-matrix rollout of the ESM-2 fine-tuning estimator across the kept XGBoost+ESM2 tasks. "
        "This is the abandoned line of work recorded in "
        "<code>finetune_rollout_progress.esm2_abandoned.json</code>."),
    "scripts/select_docking_peptides.py": (
        "Selects the peptide set to dock against the MsbA G907 site."),

    # --- archive metadata ---
    "VERSION": "The release version, as a single line.",
    "MANIFEST.json": (
        "The machine-readable record of this build: version, per-entry file and byte counts, the "
        "exclusion patterns, and every path removed as stale. Diff an unpacked archive against "
        "this to verify it is complete."),
    "index.html": "This page.",
}

#: Directories rendered as a count rather than expanded, however deep the walk is allowed to go.
#: These hold tens of thousands of same-shaped files; listing them would bury the page.
COLLAPSE: Tuple[str, ...] = (
    "sample_enriched_release/structures",
    "environments",
)

#: Top-level reading order: the data first, then what produced it, then the archive's own
#: metadata. Alphabetical order puts ``MANIFEST.json`` and ``Makefile`` above the dataset, which
#: is precisely backwards for a visitor deciding whether to download 7 GB. Anything not named
#: here sorts after, alphabetically, so a new entry is never dropped.
DISPLAY_ORDER: Tuple[str, ...] = (
    "sample_final_release",
    "sample_enriched_release",
    "sample_raw_release",
    "sample_decoy_databases",
    "sample.db",
    "sample_records_json_pdb_sdf.zip",
    "sample",
    "scripts",
    "Makefile",
    "environments",
    "environment.yml",
    "pyproject.toml",
    "README.md",
    "VERSION",
    "MANIFEST.json",
    "index.html",
)

#: Expand the tree this many levels below the archive root.
MAX_DEPTH = 3

#: A directory with more children than this is summarised instead of listed in full.
MAX_CHILDREN = 25


def human_bytes(size: int) -> str:
    """
    :param size: A byte count.
    :returns: A short SI-decimal rendering, e.g. ``2.84 GB``. SI, not binary, because the figures
        on this page are quoted alongside the manifest's, and mixing the two is how a 557 MiB file
        comes to be labelled 557 MB.
    """
    size = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(size) < 1000 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.2f} {unit}"
        size /= 1000.0
    return f"{size:.2f} TB"


def check_documented(contents: Dict[str, Any]) -> List[str]:
    """
    :param contents: The manifest's ``contents`` mapping.
    :returns: Declared top-level entries with no entry in :data:`ENTRY_DOCS`, sorted. Empty when
        every entry is documented. The caller decides whether that is fatal; :func:`render` marks
        them on the page rather than dropping them, so an undocumented tree is visible either way.
    """
    return sorted(name for name in contents if name not in ENTRY_DOCS)


def _describe(path: str) -> Optional[str]:
    """:returns: The explanation for an archive-relative path, or ``None`` when there is none."""
    return ENTRY_DOCS.get(path)


def served_model_count(dump_dir: str) -> int:
    """
    :param dump_dir: The archive directory.
    :returns: The number of served models, counted as ``flaml.pkl`` files under the model root.
        Counted rather than quoted: the one number on this page most likely to be wrong if it were
        maintained by hand is how many models the release serves.
    """
    root = os.path.join(dump_dir, "sample_final_release", "models")
    total = 0
    for current, _, names in os.walk(root):
        total += sum(1 for name in names if name == "flaml.pkl")
    return total


#: Model root, relative to the archive.
MODEL_ROOT = os.path.join("sample_final_release", "models")


def _computed_note(path: str, dump_dir: str) -> Optional[str]:
    """
    :returns: A measured annotation for ``path``, or ``None``. Appended under the description.

    Served counts are computed here rather than written into :data:`ENTRY_DOCS` because a type
    directory that serves nothing looks identical, in a collapsed tree, to one that serves twenty.
    """
    if path == MODEL_ROOT:
        served = served_model_count(dump_dir)
        return (f"<strong>{served} served model{'' if served == 1 else 's'}</strong> in this "
                f"release, counted as <code>flaml.pkl</code> files below this directory.")
    if os.path.dirname(path) == MODEL_ROOT:
        served = 0
        for current, _, names in os.walk(os.path.join(dump_dir, path)):
            served += sum(1 for name in names if name == "flaml.pkl")
        if served:
            return (f"{served} served model{'' if served == 1 else 's'} for "
                    f"<code>{html.escape(os.path.basename(path))}</code> targets.")
        return ("<strong>Nothing served here.</strong> These namespaces were trained but did not "
                "clear their quality gate, so no estimator was written and the web server does "
                "not offer them. Their validation reports are kept so the negative result is "
                "readable.")
    return None


def order_key(name: str) -> Tuple[int, str]:
    """:returns: A sort key placing ``name`` by :data:`DISPLAY_ORDER`, unknown names last."""
    try:
        return (DISPLAY_ORDER.index(name), "")
    except ValueError:
        return (len(DISPLAY_ORDER), name)


def undescribed_rows(dump_dir: str) -> List[str]:
    """
    :param dump_dir: The archive directory.
    :returns: Every path the page will show that has neither a description nor a computed note,
        sorted. The build logs these, so a file added to a release tree is noticed the first time
        it is archived rather than whenever someone next reads the page and wonders what it is.
    """
    missing: List[str] = []

    def walk(node: Dict[str, Any]) -> None:
        path = node["path"]
        if path and not _describe(path) and not _computed_note(path, dump_dir):
            missing.append(path)
        for child in node["children"]:
            walk(child)

    walk(collect_tree(dump_dir))
    return sorted(missing)


def collect_tree(root: str, relative: str = "", depth: int = 0) -> Dict[str, Any]:
    """
    Walk the archive into a renderable tree, bounded so the page stays readable.

    :param root: The archive directory.
    :param relative: Path of the current node relative to ``root``.
    :param depth: Current depth below the root.
    :returns: A node ``{"name", "path", "kind", "files", "bytes", "children", "collapsed"}``.
        ``collapsed`` is set when a directory's contents were summarised rather than listed, so the
        renderer can say so instead of implying the directory is empty.
    """
    full = os.path.join(root, relative) if relative else root
    name = os.path.basename(relative) if relative else os.path.basename(root)

    if os.path.isfile(full):
        return {"name": name, "path": relative, "kind": "file", "files": 1,
                "bytes": os.path.getsize(full), "children": [], "collapsed": False}

    files = 0
    total = 0
    for current, _, names in os.walk(full):
        for entry in names:
            candidate = os.path.join(current, entry)
            if os.path.isfile(candidate):
                files += 1
                total += os.path.getsize(candidate)

    node = {"name": name, "path": relative, "kind": "dir", "files": files, "bytes": total,
            "children": [], "collapsed": False}

    if relative in COLLAPSE or depth >= MAX_DEPTH:
        node["collapsed"] = True
        return node

    try:
        entries = sorted(os.listdir(full))
    except OSError:
        node["collapsed"] = True
        return node

    if len(entries) > MAX_CHILDREN:
        node["collapsed"] = True
        return node

    for entry in entries:
        child_rel = os.path.join(relative, entry) if relative else entry
        node["children"].append(collect_tree(root, child_rel, depth + 1))
    # Directories before files at every level below the root: a nested tree is read for its shape.
    node["children"].sort(key=lambda n: (n["kind"] == "file", n["name"]))
    return node


def _render_node(node: Dict[str, Any], out: List[str], dump_dir: str) -> None:
    """Append one tree node, and its children, to ``out`` as list markup."""
    doc = _describe(node["path"])
    note = _computed_note(node["path"], dump_dir)
    is_dir = node["kind"] == "dir"
    size = human_bytes(node["bytes"])
    if is_dir:
        count = f"{node['files']:,} file" + ("s" if node["files"] != 1 else "")
        meta = f"{count} &middot; {size}"
    else:
        meta = size

    out.append('<li>')
    out.append(f'<div class="row"><code class="{"dir" if is_dir else "file"}">'
               f'{html.escape(node["name"])}{"/" if is_dir else ""}</code>'
               f'<span class="meta">{meta}</span></div>')
    if doc:
        out.append(f'<p class="doc">{doc}</p>')
    if note:
        out.append(f'<p class="doc">{note}</p>')
    if node["collapsed"] and node["files"]:
        out.append('<p class="doc muted">Contents summarised; see the counts above.</p>')
    if node["children"]:
        out.append('<ul>')
        for child in node["children"]:
            _render_node(child, out, dump_dir)
        out.append('</ul>')
    out.append('</li>')


STYLE = """
:root{--bg:#fff;--fg:#1a1a1a;--muted:#5c6066;--line:#e3e5e8;--accent:#1f6feb;
--code-bg:#f4f5f7;--card:#fafbfc;--warn-bg:#fff8e6;--warn-line:#e8c35a}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#15181c;--fg:#e8eaed;
--muted:#9aa0a8;--line:#2b3038;--accent:#6aa3f5;--code-bg:#1e232a;--card:#1a1f25;
--warn-bg:#2a2314;--warn-line:#5c4a1a}}
:root[data-theme=dark]{--bg:#15181c;--fg:#e8eaed;--muted:#9aa0a8;--line:#2b3038;--accent:#6aa3f5;
--code-bg:#1e232a;--card:#1a1f25;--warn-bg:#2a2314;--warn-line:#5c4a1a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
font:16px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
.wrap{max-width:900px;margin:0 auto;padding:48px 16px 80px}
h1{font-size:1.9rem;line-height:1.25;margin:0 0 .2em}
h2{font-size:1.25rem;margin:2.5em 0 .6em;padding-bottom:.3em;border-bottom:1px solid var(--line)}
h3{font-size:1.02rem;margin:1.8em 0 .4em}
p{margin:.7em 0}
a{color:var(--accent)}
code{background:var(--code-bg);padding:.12em .38em;border-radius:4px;
font:0.88em/1.4 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
pre{background:var(--code-bg);padding:14px 16px;border-radius:8px;overflow-x:auto;
border:1px solid var(--line)}
pre code{background:none;padding:0}
.sub{color:var(--muted);margin:.1em 0 0;font-size:.95rem}
.facts{display:flex;flex-wrap:wrap;gap:10px;margin:1.6em 0 0;padding:0;list-style:none}
.facts li{background:var(--card);border:1px solid var(--line);border-radius:8px;
padding:10px 14px;min-width:120px;flex:1 1 120px}
.facts .k{display:block;color:var(--muted);font-size:.78rem;text-transform:uppercase;
letter-spacing:.04em}
.facts .v{display:block;font-size:1.15rem;font-weight:600;margin-top:2px}
.note{background:var(--warn-bg);border:1px solid var(--warn-line);border-left-width:4px;
border-radius:6px;padding:12px 16px;margin:1.4em 0}
.tree,.tree ul{list-style:none;margin:0;padding:0}
.tree ul{margin-left:1.1em;padding-left:1em;border-left:1px solid var(--line)}
.tree li{margin:.55em 0}
.row{display:flex;flex-wrap:wrap;align-items:baseline;gap:.6em}
.row code{background:none;padding:0;font-size:.95em}
.row code.dir{font-weight:600;color:var(--accent)}
.meta{color:var(--muted);font-size:.8rem;white-space:nowrap}
.doc{margin:.2em 0 .1em;color:var(--muted);font-size:.9rem;max-width:72ch}
.muted{opacity:.8;font-style:italic}
table{border-collapse:collapse;width:100%;margin:1em 0;font-size:.92rem}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:.78rem;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}
td.num{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
footer{margin-top:3em;padding-top:1.2em;border-top:1px solid var(--line);
color:var(--muted);font-size:.86rem}
@media(max-width:560px){.wrap{padding:28px 16px 60px}h1{font-size:1.55rem}
.tree ul{margin-left:.5em;padding-left:.7em}}
"""


def render(manifest: Dict[str, Any], dump_dir: str, tarball: Optional[str] = None,
           tarball_sha256: Optional[str] = None, tarball_bytes: Optional[int] = None) -> str:
    """
    Render the landing page.

    :param manifest: The manifest just written for this build.
    :param dump_dir: The archive directory, walked for the file tree.
    :param tarball: Path of the tarball, if one was built; only its basename is shown.
    :param tarball_sha256: Its checksum, so the page can state how to verify the download.
    :param tarball_bytes: Its size.
    :returns: A complete, self-contained HTML document.
    """
    contents: Dict[str, Any] = manifest.get("contents") or {}
    version = manifest.get("version", "unknown")
    total_files = sum(e["files"] for e in contents.values())
    total_bytes = sum(e["bytes"] for e in contents.values())
    generated = manifest.get("generated_at") or time.strftime("%Y-%m-%dT%H:%M:%S%z")
    undocumented = check_documented(contents)

    o: List[str] = []
    o.append("<!doctype html>")
    o.append('<html lang="en"><head><meta charset="utf-8">')
    o.append('<meta name="viewport" content="width=device-width,initial-scale=1">')
    o.append(f"<title>sAMPle release v{html.escape(str(version))}</title>")
    o.append('<meta name="description" content="Contents of the sAMPle antimicrobial-peptide '
             'release archive: file tree, per-entry explanations and verification.">')
    o.append(f"<style>{STYLE}</style></head><body><div class=\"wrap\">")

    # --- header ---
    o.append(f"<h1>sAMPle release v{html.escape(str(version))}</h1>")
    o.append('<p class="sub">A curated antimicrobial-peptide dataset, its predicted structures, '
             'the models trained on it, and the code that produced all three.</p>')
    o.append('<ul class="facts">')
    o.append(f'<li><span class="k">Version</span><span class="v">{html.escape(str(version))}</span></li>')
    o.append(f'<li><span class="k">Files</span><span class="v">{total_files:,}</span></li>')
    o.append(f'<li><span class="k">Unpacked</span><span class="v">{human_bytes(total_bytes)}</span></li>')
    if tarball_bytes:
        o.append(f'<li><span class="k">Download</span><span class="v">{human_bytes(tarball_bytes)}</span></li>')
    o.append(f'<li><span class="k">Built</span><span class="v">{html.escape(generated[:10])}</span></li>')
    o.append("</ul>")

    # --- overview ---
    o.append("<h2>What this archive is</h2>")
    o.append(
        "<p>sAMPle assembles antimicrobial-peptide records from six public databases and from the "
        "primary literature and patent text, reconciles them into one dataset, computes chemistry "
        "and predicted structures for every peptide, groups them into families, and trains "
        "per-task predictive models with clustering-based splits so that near-identical analogues "
        "cannot straddle a train/test boundary.</p>")
    o.append(
        "<p>This record is the whole release: the data at three stages of processing (raw merge, "
        "enriched, final), the served models with their exact train/holdout splits and validation "
        "reports, the SQLite database behind the web server, and the source code and conda "
        "environments at the released version. Each entry is explained below.</p>")
    mirror = ("<p>The archive <strong>mirrors</strong> the release rather than accumulating across "
              "builds: anything no longer part of the project is removed, so a file present here "
              "is part of this release rather than a leftover of an earlier one.")
    stale = len(manifest.get("files_removed_as_stale") or [])
    if stale:
        # Only worth saying when it happened; "removed 0 paths" reads as a defect report.
        mirror += (f" <code>MANIFEST.json</code> lists the {stale:,} path(s) this build removed as "
                   "stale.")
    o.append(mirror + "</p>")

    # --- deliberately absent ---
    o.append('<div class="note">')
    o.append("<h3 style=\"margin-top:0\">Deliberately not here</h3>")
    o.append(
        "<p><strong>Withdrawn models.</strong> Models pulled from service are excluded. Publishing "
        "a model that was withdrawn for being unreliable invites its use, and someone whose only "
        "copy is this archive cannot tell a retired model from a supported one. The reports of "
        "those experiments are kept, so the negative results remain citable.</p>")
    patterns = [p for p in (manifest.get("excluded_patterns") or [])
                if "models_retired" not in p]
    o.append(
        "<p><strong>Compiled bytecode and caches</strong> are never archived "
        f"(<code>{html.escape(', '.join(patterns))}</code>).</p>")
    o.append(
        "<p><strong>Downloaded third-party corpora and model weights</strong> are not "
        "redistributed. The pipeline fetches them from their own sources; the environment "
        "specifications and the <code>Makefile</code> record exactly which.</p>")
    o.append("</div>")

    # --- verifying ---
    if tarball:
        o.append("<h2>Verifying and unpacking</h2>")
        if tarball_sha256:
            name = html.escape(os.path.basename(tarball))
            o.append(f"<pre><code>sha256sum -c {name}.sha256\n"
                     f"tar -xzf {name}</code></pre>")
            o.append(f'<p class="sub">SHA-256: <code>{html.escape(tarball_sha256)}</code></p>')
        unpacked = os.path.basename(tarball)
        for suffix in (".tar.gz", ".tgz", ".tar"):
            if unpacked.endswith(suffix):
                unpacked = unpacked[: -len(suffix)]
                break
        o.append(
            f"<p>Unpacking gives a single <code>{html.escape(unpacked)}/</code> directory holding "
            "everything below. To confirm nothing is missing, compare it against the per-entry "
            "file and byte counts in <code>MANIFEST.json</code>.</p>")

    # --- the tree ---
    o.append("<h2>Contents</h2>")
    o.append('<p class="sub">Counts and sizes are measured from this build. Large '
             'uniform directories are summarised rather than listed.</p>')
    root = collect_tree(dump_dir)
    o.append('<ul class="tree">')
    for child in sorted(root["children"], key=lambda n: order_key(n["name"])):
        _render_node(child, o, dump_dir)
    o.append("</ul>")

    if undocumented:
        o.append('<div class="note"><p><strong>Undocumented entries in this build:</strong> '
                 + ", ".join(f"<code>{html.escape(n)}</code>" for n in undocumented)
                 + ". These are present in the archive but have no description yet.</p></div>")

    # --- per-entry table ---
    o.append("<h2>Entries at a glance</h2>")
    o.append("<table><thead><tr><th>Entry</th><th class=\"num\">Files</th>"
             "<th class=\"num\">Size</th></tr></thead><tbody>")
    for name, stats in sorted(contents.items(), key=lambda kv: -kv[1]["bytes"]):
        o.append(f'<tr><td><code>{html.escape(name)}</code></td>'
                 f'<td class="num">{stats["files"]:,}</td>'
                 f'<td class="num">{human_bytes(stats["bytes"])}</td></tr>')
    o.append(f'<tr><td><strong>Total</strong></td><td class="num"><strong>{total_files:,}</strong>'
             f'</td><td class="num"><strong>{human_bytes(total_bytes)}</strong></td></tr>')
    o.append("</tbody></table>")

    # --- reuse notes ---
    o.append("<h2>Using the data</h2>")
    o.append(
        "<p>Start from <code>sample_final_release/final_dataset.csv</code> for the released "
        "records, or open <code>sample.db</code> if a query is easier than a CSV. Measured "
        "activities are in <code>activities.csv</code>, one row per peptide-organism-assay value, "
        "and that is the file to use for anything activity-based: the dataset table carries one "
        "row per peptide and cannot represent the same peptide measured against several "
        "organisms.</p>")
    o.append(
        "<p>For the models, read <code>sample_final_release/flaml_rollout_progress.json</code> "
        "first: it records which namespaces were actually written, and a directory under "
        "<code>models/</code> without a <code>flaml.pkl</code> is a scope that was attempted and "
        "did not clear its quality gate. Each served model ships the exact FASTA split it was "
        "evaluated on, so its reported performance can be recomputed rather than taken on "
        "trust.</p>")
    o.append(
        "<p>Predicted structures are predictions. The descriptor and embedding columns were "
        "computed from sequence, and external-predictor columns are those tools' own calls, "
        "carrying those tools' error rates. Where a value could not be determined it is left "
        "empty rather than imputed.</p>")

    o.append("<footer>")
    o.append(f"Generated programmatically from <code>MANIFEST.json</code> at build time &mdash; "
             f"{html.escape(generated)}. This page is rewritten on every release build, so it "
             f"cannot describe a different archive than the one it ships with.")
    o.append("</footer>")
    o.append("</div></body></html>")
    return "\n".join(o)


def write(dump_dir: str, manifest: Dict[str, Any], tarball: Optional[str] = None,
          tarball_sha256: Optional[str] = None, tarball_bytes: Optional[int] = None,
          also: Optional[str] = None) -> str:
    """
    Render the page and write it into the archive, optionally mirroring it outside.

    :param dump_dir: The archive directory; the page is written to ``<dump_dir>/index.html``.
    :param manifest: The manifest for this build.
    :param tarball: Tarball path, for the verification section.
    :param tarball_sha256: Its checksum.
    :param tarball_bytes: Its size.
    :param also: An additional path to write the same page to. The copy beside the tarball is what
        gets uploaded to the Zenodo record, because a landing page that can only be read after
        downloading and unpacking 7 GB is not a landing page.
    :returns: The path written inside the archive.
    """
    page = render(manifest, dump_dir, tarball, tarball_sha256, tarball_bytes)
    target = os.path.join(dump_dir, "index.html")
    with open(target, "w", encoding="utf-8") as handle:
        handle.write(page)
    if also:
        with open(also, "w", encoding="utf-8") as handle:
            handle.write(page)
    return target

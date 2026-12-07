"""
The HTML dashboard, ported from Flask to FastAPI.

Every URL path is preserved exactly. The templates already hard-code these paths
(``models.html`` posts to ``/predict``, ``prediction_job.html`` polls ``/predict/status/<id>``)
and the compose healthcheck hits ``/``, so the paths are the contract, not an implementation
detail free to change during a framework swap.

Data access goes through :mod:`sample.db`, which is what keeps decoys out of the pages -- the
previous inline SQL had no ``is_decoy`` filter and would return a generated decoy as a search hit.
"""
import io
import json
import logging
import os
import uuid
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from sample import db
from sample.api.common import (DATA_DIR, DATASET_LABELS, DATASET_PATHS, SOURCE_DATABASES,
                               SPONSORS, embedding_index_path, extraction_dir,
                               family_hmm_database_path, init_blast_database,
                               run_blast_search, run_embedding_search, run_hmm_search,
                               templates)

logger = logging.getLogger("sample.api.pages")

router = APIRouter(tags=["pages"], include_in_schema=False)


#: Search hits per page. The sequence-similarity, BLAST, HMMER and embedding modes are capped at
#: this instead of paged: each is a tool run whose own hit limit bounds the result, and re-running
#: an alignment to serve page two would cost the same as the first page for a slice of it.
SEARCH_PER_PAGE = 100

#: Hard cap on an exported query. The structured search can match tens of thousands of peptides,
#: and an export is built in memory before it is sent.
SEARCH_EXPORT_LIMIT = 10000


def _run_search(query: str, type: str, filters: Tuple[str, ...], limit: int,
                offset: int = 0) -> Tuple[List[Any], Optional[int], Optional[str]]:
    """
    Runs one search, whichever mode the form asked for.

    :param query: The free-text or sequence query, already stripped.
    :param type: Search mode, as the form's ``type`` select sets it.
    :param filters: ``(activity_group, target, metric, unit)``, already stripped.
    :param limit: Maximum rows.
    :param offset: Rows to skip. Ignored by the tool-backed modes, which are capped not paged.
    :returns: ``(results, total, error)``. ``total`` is ``None`` for the tool-backed modes, where
        the hit list is all there is and no count exists to page against.
    """
    if type == "blast" and query:
        blast_db = init_blast_database()
        return (run_blast_search(query, blast_db) if blast_db else []), None, None
    if type == "hmmer" and query:
        hmm_db = family_hmm_database_path()
        if not hmm_db:
            return [], None, ("Family HMM database unavailable; run "
                              "`sample-cli build-family-hmms --press`.")
        return run_hmm_search(query, hmm_db), None, None
    if type == "embedding" and query:
        index_path = embedding_index_path()
        if not index_path:
            return [], None, ("Embedding index unavailable; run "
                              "`sample-cli build-embedding-index`.")
        return run_embedding_search(query, index_path), None, None
    if type == "regex" and query:
        # A regex is written deliberately, so its errors are reported rather than swallowed --
        # unlike the full-text box, where a stray parenthesis is usually an accident.
        try:
            rows, total = db.regex_search(query, limit=limit, offset=offset)
        except (db.InvalidPattern, db.SearchTimeout) as e:
            return [], None, str(e)
        return rows, total, None
    if type == "fulltext" and query:
        rows, total = db.full_text_search(query, limit=limit, offset=offset)
        return rows, total, None
    rows, total = db.search_peptides(
        query_str=query, activity_group=filters[0], target=filters[1],
        metric=filters[2], unit=filters[3], limit=limit, offset=offset)
    return rows, total, None


@router.get("/", response_class=HTMLResponse)
def index(request: Request, q: str = "", type: str = "text", activity_group: str = "",
          target: str = "", metric: str = "", unit: str = "", page: int = 1) -> Any:
    """
    The Explore dashboard: corpus counters plus the search form and its results.

    :param request: Incoming request, required by the template engine.
    :param q: Free-text or sequence query.
    :param type: ``"text"``, ``"fulltext"``, ``"regex"``, ``"blast"``, ``"hmmer"``
        or ``"embedding"``.
    :param activity_group: Activity-class filter.
    :param target: Target-organism filter.
    :param metric: Assay-type filter.
    :param unit: Unit filter.
    :param page: 1-based page of results.
    :returns: The rendered ``index`` template.
    """
    query = q.strip()
    filters = (activity_group.strip(), target.strip(), metric.strip(), unit.strip())
    page = max(1, int(page))

    results: List[Any] = []
    total: Optional[int] = None
    search_error: Optional[str] = None
    if query or any(filters):
        results, total, search_error = _run_search(
            query, type, filters, limit=SEARCH_PER_PAGE,
            offset=(page - 1) * SEARCH_PER_PAGE)

    pages = max(1, (total + SEARCH_PER_PAGE - 1) // SEARCH_PER_PAGE) if total else 1
    model_path = os.path.join(DATA_DIR, "sample_final_release", "model.pkl")
    return templates.TemplateResponse(request, "index.html", {
        "active_tab": "home", "title": "Home",
        "stats": db.get_stats(),
        "model_status": "Available" if os.path.exists(model_path) else "Not Trained",
        "query": query, "search_type": type, "search_error": search_error,
        "activity_group": filters[0], "target": filters[1],
        "metric": filters[2], "unit": filters[3], "results": results,
        "total": total, "page": page, "pages": pages, "per_page": SEARCH_PER_PAGE,
        "query_string": _search_query_string(query, type, filters),
        "export_limit": SEARCH_EXPORT_LIMIT,
    })


def _search_query_string(query: str, type: str, filters: Tuple[str, ...]) -> str:
    """
    The search's own parameters as a query string, for the pagination and export links.

    :returns: ``"q=...&type=..."`` with no leading separator, each value percent-encoded.
    """
    from urllib.parse import urlencode

    pairs = [("q", query), ("type", type), ("activity_group", filters[0]),
             ("target", filters[1]), ("metric", filters[2]), ("unit", filters[3])]
    return urlencode([(k, v) for k, v in pairs if v])


@router.get("/search/export")
def export_search(q: str = "", type: str = "text", activity_group: str = "", target: str = "",
                  metric: str = "", unit: str = "", format: str = "json") -> Response:
    """
    The whole result set of one search, as JSON or FASTA.

    The page shows one hundred hits at a time; this is the same query without that window, so a
    filter worth reading on screen can be taken away whole rather than copied a page at a time.

    :param q: Same as the search form's.
    :param type: Same as the search form's.
    :param activity_group: Same as the search form's.
    :param target: Same as the search form's.
    :param metric: Same as the search form's.
    :param unit: Same as the search form's.
    :param format: ``"json"`` or ``"fasta"``.
    :returns: A file download.
    :raises HTTPException: 400 for an unknown format or a malformed regex, 404 when nothing
        matched.
    """
    if format not in ("json", "fasta"):
        raise HTTPException(status_code=400, detail="format must be json or fasta.")
    query = q.strip()
    filters = (activity_group.strip(), target.strip(), metric.strip(), unit.strip())
    if not query and not any(filters):
        raise HTTPException(status_code=400, detail="Nothing to export: the search is empty.")

    rows, _, error = _run_search(query, type, filters, limit=SEARCH_EXPORT_LIMIT)
    if error:
        raise HTTPException(status_code=400, detail=error)
    if not rows:
        raise HTTPException(status_code=404, detail="That search matched nothing.")

    # BLAST, HMMER and embedding hits name a peptide without carrying its full
    # sequence, so a FASTA of them has to be resolved back through the database.
    entry_key = "subject_id" if type == "blast" else "family_id" if type == "hmmer" else "entry_id"
    ids = [str(r.get(entry_key) or "") for r in rows if isinstance(r, dict)]
    sequences = db.sequences_for(ids) if type in ("blast", "embedding") else {}

    if format == "fasta":
        lines: List[str] = []
        for row in rows:
            entry_id = str(row.get(entry_key) or "")
            sequence = row.get("sequence") or sequences.get(entry_id) or ""
            if not entry_id or not sequence:
                continue
            lines.append(f">{entry_id}")
            lines.extend(sequence[i:i + 60] for i in range(0, len(sequence), 60))
        if not lines:
            raise HTTPException(
                status_code=404,
                detail="No sequences to write: these hits name families, not peptides.")
        body, media, ext = "\n".join(lines) + "\n", "text/x-fasta", "fasta"
    else:
        payload = [dict(r, sequence=r.get("sequence") or sequences.get(str(r.get(entry_key) or "")))
                   if type in ("blast", "embedding") else r for r in rows]
        body = json.dumps({"query": {"q": query, "type": type, "activity_group": filters[0],
                                     "target": filters[1], "metric": filters[2],
                                     "unit": filters[3]},
                           "count": len(payload), "results": payload}, indent=2, default=str)
        media, ext = "application/json", "json"

    return Response(content=body, media_type=media, headers={
        "Content-Disposition": f'attachment; filename="sample_search.{ext}"'})


#: Family members per page, matching the extraction browser.
FAMILY_MEMBERS_PER_PAGE = 100

#: Extraction directories that are working copies rather than pipeline output. A dataset built
#: before the merge applied `config.iter_extraction_files` carries tokens naming these, and they
#: must not be offered as source documents: the files are duplicates of the live ones, and the
#: link would point at a directory the extraction browser does not serve.
_STALE_SOURCE_DIRS = ("pubmed_old", "pubmed.bak", "scopus_old", "scopus.bak")


def _real_references(reference: Optional[str]) -> List[str]:
    """
    Keeps only reference entries that name a paper.

    ``peptides.Reference`` was built as ``File: <uuid>.json`` -- the name of the extraction file,
    rendered on the page as though it were a citation, for all 12,395 populated rows. The merge
    now resolves each extraction to its title, DOI and PMID, but a dataset built before that still
    holds the filenames, so they are dropped here rather than displayed.

    :param reference: The pipe-delimited cell, or ``None``.
    :returns: The entries worth showing, in order.
    """
    if not reference:
        return []
    return [part.strip() for part in str(reference).split(" | ")
            if part.strip() and not part.strip().startswith("File: ")]


def _charge_correction(modifications: List[dict]) -> float:
    """
    How far the displayed net charge is from the modified molecule's.

    :param modifications: The peptide's modification rows.
    :returns: The signed correction, or ``0.0`` when nothing charged was modified. Shown beside
        the descriptor rather than folded into it -- see :mod:`sample.modifications`.
    """
    try:
        from sample.modifications import charge_correction

        return charge_correction(modifications)
    except Exception:
        return 0.0


def _wikipedia_query(names: List[dict]) -> Optional[str]:
    """
    Picks the name most likely to find the right Wikipedia article.

    Some sources file several synonyms in one cell -- DBAASP records this peptide's primary name
    as ``Adenoregulin, Dermaseptin BII, Dermaseptin B2`` -- and searching for the joined string
    finds nothing. A single name is preferred over a list, and a shorter one over a longer.

    :param names: The peptide's names, primaries first.
    :returns: The chosen query, or ``None`` when there is no usable name.
    """
    candidates = [str(n.get("name") or "").strip() for n in names]
    single = [c for c in candidates if c and "," not in c]
    if single:
        return min(single, key=len)
    return candidates[0].split(",")[0].strip() if candidates else None


#: Terms shown per category before collapsing the rest into a "+N more" count. Some peptides
#: carry 100+ GO terms (CAMP's own UniProt-derived annotation, not this project's judgement of
#: relevance), and showing all of them would bury the rest of the page.
GO_TERMS_PER_CATEGORY = 8

#: Display order and label for each GO namespace, plus the CAMP-scrape rows missing a category.
_GO_CATEGORY_ORDER = (
    ("Biological process", "Biological Process"),
    ("Molecular function", "Molecular Function"),
    ("Cellular component", "Cellular Component"),
    (None, "Uncategorised"),
)


def _go_by_category(go_terms: List[dict]) -> List[dict]:
    """
    Groups GO terms by category for display, capping each group.

    :param go_terms: Rows from :func:`sample.db._go_terms_for`, in category order already.
    :returns: ``[{"label", "terms", "shown", "total"}, ...]`` for non-empty categories only.
    """
    by_category: Dict[Optional[str], List[dict]] = {}
    for term in go_terms:
        by_category.setdefault(term.get("category"), []).append(term)

    groups = []
    for key, label in _GO_CATEGORY_ORDER:
        terms = by_category.get(key)
        if not terms:
            continue
        groups.append({
            "label": label, "terms": terms[:GO_TERMS_PER_CATEGORY],
            "shown": min(len(terms), GO_TERMS_PER_CATEGORY), "total": len(terms),
        })
    return groups


def _link_admet_hemolysis_gap(admet: Optional[dict], annotation: Optional[dict]) -> None:
    """
    Cross-references the ADMET panel's ``hemolysis`` gap against this peptide's pre-computed
    annotation, in place.

    ``sample.admet`` is sequence-only and has no database access, so it cannot know whether
    HemoPI2/macrel have actually scored this peptide -- it can only describe *that* they would.
    This page has both pieces (the ADMET profile and the annotation) already, so it is the right
    place to turn "run the annotator for this peptide" into the peptide's real hemolysis numbers
    once `build-annotations` has produced them, rather than leaving a static pointer forever.

    :param admet: The peptide's ``admet_profile()`` result, mutated in place; a no-op if ``None``.
    :param annotation: The peptide's pre-computed annotation (``sample.peptide_annotations.get``),
        or ``None`` if the batch has not reached this peptide yet.
    """
    if not admet or not annotation:
        return
    predictors = annotation.get("predictors") or {}
    hemolysis_fields = [
        predictors[f] for f in ("hemopi2_score", "macrel_hemolytic_probability") if f in predictors
    ]
    if not hemolysis_fields:
        return
    for gap in admet.get("gaps") or []:
        if gap.get("property") != "hemolysis":
            continue
        values = ", ".join(f"{f['label']} = {f['value']:.3f}" for f in hemolysis_fields)
        gap["status"] = "computed"
        gap["note"] = f"Computed by the annotator: {values}. See the Annotation panel below."


def _secondary_structure(sequence: Optional[str]) -> Optional[dict]:
    """
    Per-residue secondary-structure propensity, for the sequence-strip panel.

    Replaces the RDKit 2D chemical-graph rendering: a full bond diagram of a 30-residue peptide is
    unreadable at any reasonable size and answers a question this page's readers do not have. This
    is what they do reach for -- is a stretch of this sequence likely helical, is it likely to
    form a strand -- and it needs nothing but the sequence, so it covers every peptide rather than
    only the ones ColabFold has folded.

    :param sequence: The peptide's one-letter sequence.
    :returns: ``{"residues": [(letter, state), ...], "summary": {...}}``, or ``None`` when there
        is no sequence to classify.
    """
    if not sequence:
        return None

    from sample.secondary_structure import residue_states, summarize

    states = residue_states(sequence)
    return {
        "residues": list(zip(str(sequence).upper().strip(), states)),
        "summary": summarize(sequence),
    }


def _identity_links(cross_references: Optional[str]) -> List[dict]:
    """
    UniProt and PDB links for one peptide.

    :param cross_references: The raw ``peptides.cross_references`` cell.
    :returns: Renderable link records, restricted to the identity namespaces -- PubChem and
        ChEMBL tokens in the same cell are the "Assay Archives" panel's concern, sourced there
        independently through step 37, and are excluded here so the same accession is not shown
        twice under two different sections.
    """
    if not cross_references:
        return []

    from sample.external_links import cross_reference_links
    from sample.identifiers import IDENTITY_NAMESPACES

    return [link for link in cross_reference_links(cross_references)
            if link.get("source_type") in IDENTITY_NAMESPACES]


_LIT_METADATA_INDEX: Optional[Dict[str, Dict[str, Optional[str]]]] = None
_LIT_METADATA_LOCK = threading.Lock()

_PATENT_METADATA_INDEX: Optional[Dict[str, str]] = None
_PATENT_METADATA_LOCK = threading.Lock()

_PATENT_CLEAN_RE = re.compile(r"\b([A-Z]{2}\d{4,}[A-Z]?\d*)\b")


def _literature_metadata_index() -> Dict[str, Dict[str, Optional[str]]]:
    """
    Cached mapping of internal document stem/UUID -> {doi, title}.
    Populated from pubmed_downloaded.csv and scopus_downloaded.csv.
    """
    global _LIT_METADATA_INDEX
    if _LIT_METADATA_INDEX is not None:
        return _LIT_METADATA_INDEX
    with _LIT_METADATA_LOCK:
        if _LIT_METADATA_INDEX is not None:
            return _LIT_METADATA_INDEX
        index: Dict[str, Dict[str, Optional[str]]] = {}
        sources = [
            os.path.join(DATA_DIR, "literature_data", "pubmed_downloaded.csv"),
            os.path.join(DATA_DIR, "literature_data", "scopus_downloaded.csv"),
        ]
        for path in sources:
            if not os.path.exists(path):
                continue
            try:
                frame = pd.read_csv(path, usecols=lambda c: c in ("internal_id", "doi", "title"), dtype=str)
            except Exception as e:
                logger.debug(f"Could not load literature metadata from {path}: {e}")
                continue
            for _, row in frame.iterrows():
                iid = row.get("internal_id")
                if isinstance(iid, str) and iid.strip():
                    iid = iid.strip()
                    if iid not in index:
                        doi = row.get("doi")
                        title = row.get("title")
                        index[iid] = {
                            "doi": doi.strip() if isinstance(doi, str) and doi.strip() else None,
                            "title": title.strip() if isinstance(title, str) and title.strip() else None,
                        }
        _LIT_METADATA_INDEX = index
        return _LIT_METADATA_INDEX


def _patent_metadata_index() -> Dict[str, str]:
    """
    Cached mapping of normalized patent number -> patent title.
    Populated from patent_data/google_patents.csv.
    """
    global _PATENT_METADATA_INDEX
    if _PATENT_METADATA_INDEX is not None:
        return _PATENT_METADATA_INDEX
    with _PATENT_METADATA_LOCK:
        if _PATENT_METADATA_INDEX is not None:
            return _PATENT_METADATA_INDEX
        index: Dict[str, str] = {}
        path = os.path.join(DATA_DIR, "patent_data", "google_patents.csv")
        if os.path.exists(path):
            try:
                frame = pd.read_csv(path, skiprows=1, usecols=lambda c: c in ("id", "title"), dtype=str)
                for _, row in frame.iterrows():
                    raw_id = row.get("id")
                    title = row.get("title")
                    if isinstance(raw_id, str) and raw_id.strip():
                        clean = re.sub(r"[^A-Za-z0-9]", "", raw_id).upper()
                        if clean and isinstance(title, str) and title.strip():
                            index[clean] = title.strip()
            except Exception as e:
                logger.debug(f"Could not load patent metadata from {path}: {e}")
        _PATENT_METADATA_INDEX = index
        return _PATENT_METADATA_INDEX


def _source_documents(literature: Optional[str], patent: Optional[str]) -> List[dict]:
    """
    Resolves the extraction tokens to public DOI / Google Patents links, skipping working copies.

    Rather than exposing internal extraction UUIDs (e.g. `pubmed:0002a4e1...`), resolves each
    literature item to its DOI (linking to https://doi.org/<doi>, which redirects to the journal
    page) and each patent to its patent number (linking to Google Patents).

    :param literature: The ``LITERATURE`` cell.
    :param patent: The ``PATENT`` cell.
    :returns: ``{kind, source, file_name, label, url, doi, patent_number, title, extraction_url}`` per usable token.
    """
    documents: List[dict] = []
    seen_urls = set()
    lit_meta = _literature_metadata_index()
    pat_titles = _patent_metadata_index()

    for cell, kind in ((literature, "literature"), (patent, "patent")):
        if not cell:
            continue
        # Historically written with either separator, depending on which merge produced the row.
        tokens = str(cell).replace(" | ", ";").split(";")
        for token in tokens:
            source, _, name = token.strip().partition(":")
            if not source or not name or source in _STALE_SOURCE_DIRS:
                continue

            stem = name[:-5] if name.endswith(".json") else name
            extraction_url = f"/extractions/view/{kind}/{source}/{name}"
            doi: Optional[str] = None
            patent_number: Optional[str] = None
            title: Optional[str] = None

            if kind == "patent":
                match = _PATENT_CLEAN_RE.search(stem)
                clean_patent = match.group(1) if match else stem
                patent_number = clean_patent
                url = f"https://patents.google.com/patent/{clean_patent}"
                label = f"Patent: {clean_patent}"
                clean_key = re.sub(r"[^A-Za-z0-9]", "", clean_patent).upper()
                title = pat_titles.get(clean_key) or f"Google Patents: {clean_patent}"
            else:
                meta = lit_meta.get(stem)
                if meta and meta.get("doi"):
                    doi = meta["doi"]
                    raw_title = meta.get("title")
                    title = raw_title.replace('"', '&quot;').replace('\n', ' ').strip() if raw_title else f"DOI: {doi}"
                    url = f"https://doi.org/{doi}"
                    label = f"DOI: {doi}"
                else:
                    # Fallback when DOI is not in metadata (e.g. in synthetic tests)
                    url = extraction_url
                    label = stem
                    title = f"{source}/{name}"

            if url in seen_urls:
                continue
            seen_urls.add(url)

            documents.append({
                "kind": kind,
                "source": source,
                "file_name": name,
                "label": label,
                "url": url,
                "doi": doi,
                "patent_number": patent_number,
                "title": title,
                "extraction_url": extraction_url,
            })
    return documents


@router.get("/search", response_class=HTMLResponse)
def search(request: Request, family: str = "", page: int = 1) -> Any:
    """
    Browses the members of one peptide family.

    The family panel on the peptide page has always linked here (``/search?family=PF12121``) and
    the route did not exist, so every "N members" link answered 404. Only ``/search/peptide/...``
    was defined, and a prefix match does not make ``/search`` itself routable.

    :param request: Incoming request.
    :param family: Pfam accession or SAMPLE cluster id. Empty falls back to the dashboard, since
        there is nothing to list.
    :param page: 1-based page number, clamped into range.
    :returns: The rendered ``family_members`` template.
    """
    family = family.strip()
    if not family:
        return RedirectResponse(url="/", status_code=303)

    total = db.family_members(family, limit=1, offset=0)[1]
    pages = max(1, (total + FAMILY_MEMBERS_PER_PAGE - 1) // FAMILY_MEMBERS_PER_PAGE)
    page = max(1, min(int(page or 1), pages))
    rows, _ = db.family_members(family, limit=FAMILY_MEMBERS_PER_PAGE,
                                offset=(page - 1) * FAMILY_MEMBERS_PER_PAGE)

    return templates.TemplateResponse(request, "family_members.html", {
        "active_tab": "dashboard", "title": f"Family {family}",
        "family_id": family, "members": rows, "total": total,
        "page": page, "pages": pages,
        # Pfam accessions are curated and resolve externally; a SAMPLE cluster id would collide
        # with an unrelated Pfam entry, so only the former is linked out.
        "pfam_url": (f"https://www.ebi.ac.uk/interpro/entry/pfam/{family}/"
                     if family.upper().startswith("PF") else None),
    })


@router.get("/search/peptide/{entry_id}", response_class=HTMLResponse)
def peptide_detail(request: Request, entry_id: str) -> Any:
    """
    Detail page for one peptide.

    :param request: Incoming request.
    :param entry_id: Release identifier.
    :returns: The rendered ``peptide_detail`` template.
    :raises HTTPException: 404 when no such real peptide exists.
    """
    peptide = db.get_peptide(entry_id)
    if peptide is None:
        raise HTTPException(status_code=404, detail=f"No peptide with id {entry_id}.")

    structures_dir = os.path.join(DATA_DIR, "sample_enriched_release", "structures")
    sdf_path = os.path.join(structures_dir, f"{entry_id}.sdf")
    sdf_content: Optional[str] = None
    if os.path.exists(sdf_path):
        try:
            with open(sdf_path, "r", encoding="utf-8") as fh:
                sdf_content = fh.read()
        except OSError as e:
            logger.debug(f"Could not read {sdf_path}: {e}")

    # Structure-derived analysis from the ColabFold PDB, when one exists: DSSP secondary structure,
    # Ramachandran phi/psi and pLDDT-based disorder. None for a peptide that was never folded.
    structure_analysis = None
    try:
        from sample.structure_analysis import analyze_structure
        structure_analysis = analyze_structure(os.path.join(structures_dir, f"{entry_id}.pdb"))
    except Exception as e:
        logger.debug(f"Structure analysis unavailable for {entry_id}: {e}")

    # Pre-computed comprehensive annotation: external predictors (macrel/hemopi2/amplify/anticp2/
    # toxinpred3), near-identity hits and family-HMM hits, with a circular caveat where it applies.
    # Populated by `build-annotations`; None until that batch has run for this peptide.
    annotation = None
    try:
        from sample import peptide_annotations
        annotation = peptide_annotations.get(entry_id)
    except Exception as e:
        logger.debug(f"Annotation unavailable for {entry_id}: {e}")

    # ADMET-lite: a sequence-only pharmacokinetics/toxicity summary. Computed from the sequence
    # (physicochemistry + rule flags), with the endpoints it will not fake -- permeability above all
    # -- listed in `gaps` rather than invented. None when there is no usable sequence.
    admet = None
    try:
        from sample.admet import admet_profile
        admet = admet_profile(peptide.get("sequence") or "") or None
        _link_admet_hemolysis_gap(admet, annotation)
    except Exception as e:
        logger.debug(f"ADMET profile unavailable for {entry_id}: {e}")

    # The template reads descriptors off the peptide object (`peptide.molecular_weight`), while
    # the old route passed them as a separate variable -- so the "no descriptors" branch always
    # won even when they existed. Merge them in, and keep passing `descriptors` for the table
    # that iterates it.
    merged = dict(peptide)
    merged.update(peptide.get("descriptors") or {})

    source_documents = _source_documents(peptide.get("LITERATURE"),
                                          peptide.get("PATENT"))
    from sample.external_links import enrich_extracted_activities
    enrich_extracted_activities(peptide, source_documents)

    # Committed review attribution, read from the release database so a published copy carries
    # it. Absent on a release built before any review was committed, which reads as "unverified"
    # rather than as an error.
    import sqlite3 as _sqlite3

    from sample import curation_review as _curation

    reviews: Dict[str, Any] = {}
    try:
        _conn = _sqlite3.connect(db.default_db_path())
        try:
            reviews = _curation.published_reviews(_conn, entry_id)
        finally:
            _conn.close()
    except Exception as error:
        logger.info("Could not read review attribution for %s: %s", entry_id, error)

    from sample import issues as _issues_mod

    return templates.TemplateResponse(request, "peptide_detail.html", {
        "active_tab": "dashboard", "title": f"Peptide {entry_id}",
        "reviews": reviews,
        "record_review": reviews.get(entry_id),
        "turnstile_site_key": _issues_mod.turnstile_site_key(),
        "turnstile_bypassed": _issues_mod.turnstile_bypassed(),
        "real_refs": _real_references(peptide.get("Reference")),
        "wiki_name": _wikipedia_query(peptide.get("names") or []),
        "charge_correction": _charge_correction(peptide.get("modifications") or []),
        "source_documents": source_documents,
        "identity_links": _identity_links(peptide.get("cross_references")),
        "go_terms": _go_by_category(peptide.get("go_terms") or []),
        "peptide": merged, "descriptors": peptide.get("descriptors") or {},
        "activities": [
            act for act in (peptide.get("activities") or [])
            if act.get("target_organism") and str(act.get("target_organism")).strip()
            and str(act.get("target_organism")).strip().lower() not in ("none", "nan", "n/a", "-")
        ],
        "bibliography": peptide.get("bibliography") or [],
        "family": peptide.get("family"),
        "bioactivity": peptide.get("bioactivity") or [],
        "sdf_content": sdf_content,
        "secondary_structure": _secondary_structure(peptide.get("sequence")),
        "structure_analysis": structure_analysis,
        # Whether a folded structure exists at all, so the page offers a PDB download only when
        # there is really one to serve rather than linking to a 404.
        "has_pdb": os.path.exists(os.path.join(structures_dir, f"{entry_id}.pdb")),
        "admet": admet,
        "annotation": annotation,
    })


@router.get("/search/peptide/{entry_id}/json")
def peptide_detail_json(entry_id: str) -> Any:
    """
    The peptide record as JSON.

    :param entry_id: Release identifier.
    :returns: Peptide with descriptors, activities and papers.
    :raises HTTPException: 404 when no such real peptide exists.
    """
    peptide = db.get_peptide(entry_id)
    if peptide is None:
        raise HTTPException(status_code=404, detail=f"No peptide with id {entry_id}.")
    return peptide


@router.post("/search/peptide/{entry_id}/report-issue")
async def report_peptide_issue(request: Request, entry_id: str) -> Any:
    """
    Accepts a user-submitted issue report for a peptide record, its metadata, or one of its
    biological activities.

    Supports both JSON (``fetch`` from the modal on ``peptide_detail.html``) and standard HTML
    form posts so the feature works with or without JavaScript.
    """
    from urllib.parse import quote_plus
    from fastapi.responses import JSONResponse
    from sample import issues as issues_mod
    from sample.engine import create_table, session_scope
    from sample.models import IssueReport

    content_type = (request.headers.get("content-type") or "").lower()
    accept = (request.headers.get("accept") or "").lower()
    wants_json = (
        "application/json" in accept
        or "application/json" in content_type
        or request.headers.get("x-requested-with", "").lower() == "fetch"
    )

    if "application/json" in content_type:
        try:
            payload = await request.json()
        except Exception:
            return JSONResponse({"detail": "Invalid JSON body."}, status_code=400)
        if not isinstance(payload, dict):
            return JSONResponse({"detail": "JSON body must be an object."}, status_code=400)
    else:
        form = await request.form()
        payload = {k: str(v) for k, v in form.items()}

    # Silent honeypot: automated form bots fill hidden fields; ignore without polluting the queue.
    if str(payload.get("website") or "").strip():
        if wants_json:
            return JSONResponse({"id": 0, "status": "open", "message": "Report received."})
        return RedirectResponse(url=f"/search/peptide/{entry_id}?issue_reported=1", status_code=303)

    # Verify Cloudflare Turnstile before touching the database.
    turnstile_token = str(
        payload.get("cf-turnstile-response") or payload.get("turnstile_token") or ""
    ).strip()
    forwarded_for = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    remote_ip = forwarded_for or (request.client.host if request.client else None)
    try:
        issues_mod.verify_turnstile(turnstile_token, remote_ip=remote_ip)
    except issues_mod.IssueError as exc:
        if wants_json:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        return RedirectResponse(
            url=f"/search/peptide/{entry_id}?issue_error={quote_plus(str(exc))}",
            status_code=303,
        )

    create_table(IssueReport)
    try:
        with session_scope() as session:
            report = issues_mod.create_issue(
                session,
                entry_id=entry_id,
                scope=str(payload.get("scope") or "record"),
                action_type=str(payload.get("action_type") or "update"),
                description=str(payload.get("description") or ""),
                activity_id=payload.get("activity_id"),
                field_name=str(payload.get("field_name") or ""),
                target_summary=str(payload.get("target_summary") or ""),
                suggested_value=str(payload.get("suggested_value") or ""),
                reporter_name=str(payload.get("reporter_name") or ""),
                reporter_email=str(payload.get("reporter_email") or ""),
            )
            issue_id = report.id
            status = report.status
            action_type = report.action_type
    except issues_mod.IssueError as exc:
        if wants_json:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        return RedirectResponse(
            url=f"/search/peptide/{entry_id}?issue_error={quote_plus(str(exc))}",
            status_code=303,
        )

    msg = f"Thank you — submission #{issue_id} has been sent to the administrators for review."
    if wants_json:
        return JSONResponse(
            {"id": issue_id, "status": status, "action_type": action_type, "message": msg},
            status_code=201,
        )
    return RedirectResponse(
        url=f"/search/peptide/{entry_id}?issue_reported={issue_id}",
        status_code=303,
    )


@router.get("/search/peptide/{entry_id}/pdb")
def peptide_pdb(entry_id: str) -> Response:
    """
    The ColabFold-predicted structure for one peptide, as a PDB download.

    Distinct from the ``/sdf`` route below, which serves the RDKit-embedded small-molecule
    conformer the 3D viewer draws: this is the *folded* structure (the one
    :func:`sample.structure_analysis.analyze_structure` reads for DSSP, Ramachandran and pLDDT),
    and it only exists for peptides the corpus fold has actually reached. Not generated on
    demand -- folding is GPU-minutes, not a request-time operation.

    :param entry_id: Release identifier.
    :returns: A PDB file response.
    :raises HTTPException: 404 when the peptide is unknown or has never been folded.
    """
    from fastapi.responses import FileResponse

    pdb_path = os.path.join(DATA_DIR, "sample_enriched_release", "structures", f"{entry_id}.pdb")
    if os.path.exists(pdb_path):
        return FileResponse(pdb_path, media_type="chemical/x-pdb",
                            filename=f"{entry_id}.pdb")

    if db.get_peptide(entry_id) is None:
        raise HTTPException(status_code=404, detail=f"No peptide with id {entry_id}.")
    raise HTTPException(
        status_code=404,
        detail=(f"No predicted structure for {entry_id}. Structure prediction (ColabFold) has not "
                f"reached this peptide; the SDF conformer at /search/peptide/{entry_id}/sdf is "
                f"still available."))


@router.get("/search/peptide/{entry_id}/sdf")
def peptide_sdf(entry_id: str) -> Response:
    """
    The 3D structure for one peptide, pre-computed when available and embedded on demand if not.

    :param entry_id: Release identifier.
    :returns: An SDF response.
    :raises HTTPException: 404 when the peptide is unknown, 400 when no structure can be built.
    """
    from fastapi.responses import FileResponse

    sdf_path = os.path.join(DATA_DIR, "sample_enriched_release", "structures", f"{entry_id}.sdf")
    if os.path.exists(sdf_path):
        return FileResponse(sdf_path, media_type="chemical/x-mdl-sdfile")

    peptide = db.get_peptide(entry_id)
    if peptide is None:
        raise HTTPException(status_code=404, detail=f"No peptide with id {entry_id}.")

    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from sample.sequence import sequence_to_1_letter

        mol = None
        if peptide.get("SMILES"):
            mol = Chem.MolFromSmiles(str(peptide["SMILES"]))
        if mol is None and peptide.get("sequence"):
            mol = Chem.MolFromSequence(sequence_to_1_letter(str(peptide["sequence"])))
        if mol is None:
            raise HTTPException(status_code=400,
                                detail="Could not build a molecule from SMILES or sequence.")

        mol = Chem.AddHs(mol)
        if AllChem.EmbedMolecule(mol, randomSeed=42) < 0:
            AllChem.EmbedMolecule(mol, useRandomCoords=True, randomSeed=42)
        AllChem.MMFFOptimizeMolecule(mol)
        return Response(content=Chem.MolToMolBlock(mol),
                        media_type="chemical/x-mdl-sdfile")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"SDF generation failed for {entry_id}: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate the structure.")


def sar_groupings() -> Dict[str, str]:
    """:returns: The SAR grouping options, as ``{key: label}`` for the form."""
    from sample import sar as sar_module

    return dict(sar_module.GROUPINGS)


#: Targets per page on the Biological Targets index, and activity rows per page on one target.
TARGETS_PER_PAGE = 100
TARGET_ACTIVITIES_PER_PAGE = 100

#: Hard cap on an exported target cohort, matching the search export.
TARGET_EXPORT_LIMIT = 10000


@router.get("/targets", response_class=HTMLResponse)
def targets(request: Request, q: str = "", sort: str = "activities",
            exclude_anomalies: int = 0, page: int = 1) -> Any:
    """
    The Biological Targets index: every organism, strain and cell line peptides were tested on.

    :param request: Incoming request, required by the template engine.
    :param q: Substring of the target name.
    :param sort: ``"activities"``, ``"peptides"`` or ``"name"``.
    :param exclude_anomalies: 1 to exclude sequences flagged as Isolation Forest anomalies.
    :param page: 1-based page.
    :returns: The rendered ``targets`` template.
    """
    from urllib.parse import urlencode
    from sample import model_registry

    page = max(1, int(page))
    hide_anomalies = bool(exclude_anomalies)
    rows, total = db.list_targets(
        query_str=q.strip(), sort=sort, limit=TARGETS_PER_PAGE,
        offset=(page - 1) * TARGETS_PER_PAGE, exclude_anomalies=hide_anomalies,
    )
    models_by_target = model_registry.organism_regression_models_by_target()
    pages = max(1, (total + TARGETS_PER_PAGE - 1) // TARGETS_PER_PAGE)
    params = [("q", q.strip()), ("sort", sort)]
    if hide_anomalies:
        params.append(("exclude_anomalies", "1"))
    return templates.TemplateResponse(request, "targets.html", {
        "active_tab": "targets", "title": "Biological Targets",
        "targets": rows, "total": total, "query": q.strip(), "sort": sort,
        "exclude_anomalies": hide_anomalies,
        "models_by_target": models_by_target,
        "page": page, "pages": pages, "per_page": TARGETS_PER_PAGE,
        "query_string": urlencode([(k, v) for k, v in params if v]),
    })


def _sequence_for_sample_id(sample_id: str) -> str:
    """Returns the peptide sequence for a released non-decoy ``SAMPLE_ID``, or ``''``."""
    clean_id = (sample_id or "").strip()
    if not clean_id:
        return ""
    try:
        pep = db.get_peptide(clean_id)
    except Exception:
        return ""
    if not pep:
        return ""
    return str(pep.get("sequence") or "").strip()


@router.get("/targets/models", response_class=HTMLResponse)
def target_models_page(
    request: Request,
    model_id: str = "",
    target: str = "",
    SAMPLE_ID: str = "",
    sample_id: str = "",
) -> Any:
    """
    Organism-specific potency regression models page under Analysis -> Target Potency Models.

    Only exposes reliable models passing R² >= 0.50, bootstrap CI, y-randomization, and
    normality-selected null significance gates, ordered with uM preferred.
    """
    from sample import model_registry

    models = model_registry.list_organism_regression_models()
    selected = None
    mid = model_id.strip()
    tgt = target.strip().lower()
    if mid:
        selected = next((m for m in models if m["model_id"] == mid), None)
    if selected is None and tgt:
        selected = next((m for m in models if str(m.get("target") or "").strip().lower() == tgt), None)
    if selected is None and models:
        selected = models[0]

    # Read optional overall report summary (useful even if 0 models pass R² >= 0.50).
    report_summary = None
    try:
        root = model_registry.default_model_dir()
        rep_path = os.path.join(
            os.path.dirname(root.rstrip(os.sep)),
            model_registry.ORGANISM_REGRESSION_REPORT_FILENAME,
        )
        if os.path.isfile(rep_path):
            with open(rep_path, "r", encoding="utf-8") as fh:
                rep = json.load(fh)
            r2s = [
                float((v.get("holdout") or {}).get("r2"))
                for v in (rep.get("models") or {}).values()
                if isinstance(v, dict) and (v.get("holdout") or {}).get("r2") is not None
            ]
            report_summary = {
                "trained": rep.get("trained", len(r2s)),
                "passed": rep.get("passed", 0),
                "grouping_mechanism": rep.get("grouping_mechanism", "cdhit_40"),
                "median_r2": float(pd.Series(r2s).median()) if r2s else None,
                "max_r2": float(max(r2s)) if r2s else None,
            }
    except Exception:
        report_summary = None

    serializable_models = [
        {k: v for k, v in m.items() if k != "path"} for m in models
    ]
    return templates.TemplateResponse(request, "target_models.html", {
        "active_tab": "target_models",
        "title": "Target Potency Models",
        "models": models,
        "selected_model": selected,
        "models_json": json.dumps(serializable_models, default=str),
        "report_summary": report_summary,
        "prefill_sequence": _sequence_for_sample_id(SAMPLE_ID or sample_id),
    })


@router.post("/targets/models/predict")
async def target_models_predict(request: Request) -> JSONResponse:
    """
    Runs synchronous, Redis-cached organism-specific XGBoost potency regression on up to 50
    submitted peptide sequences, returning raw value in the model's exact unit, standardized
    potency (-log10[M]), and standardized k-NN Domain of Applicability analysis.
    """
    from sample import inference, model_registry

    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON request body.")

    model_id = str(payload.get("model_id") or "").strip()
    raw_text = str(payload.get("sequences") or "").strip()
    if not model_id:
        raise HTTPException(status_code=400, detail="No model_id provided.")
    if not raw_text:
        raise HTTPException(status_code=400, detail="Provide at least one peptide sequence.")

    reg_models = {m["model_id"]: m for m in model_registry.list_organism_regression_models()}
    model_entry = reg_models.get(model_id)
    if model_entry is None:
        raise HTTPException(
            status_code=404,
            detail="Model not found or did not pass the reliability gate (R² >= 0.50).",
        )

    parsed = inference.parse_peptide_input(raw_text)
    if not parsed:
        raise HTTPException(status_code=400, detail="No valid peptide sequences parsed.")
    if len(parsed) > 50:
        raise HTTPException(status_code=400, detail="Maximum 50 sequences per interactive request.")

    valid_idx: List[int] = []
    valid_seqs: List[str] = []
    errors_by_idx: Dict[int, str] = {}
    for i, item in enumerate(parsed):
        err = inference.validate_sequence(item["sequence"])
        if err:
            errors_by_idx[i] = err
        else:
            valid_idx.append(i)
            valid_seqs.append(item["sequence"])

    scored_by_idx: Dict[int, Dict[str, Any]] = {}
    if valid_seqs:
        preds = inference.predict(valid_seqs, model_id)
        for orig_i, pred in zip(valid_idx, preds):
            scored_by_idx[orig_i] = pred

    out_rows: List[Dict[str, Any]] = []
    for i, item in enumerate(parsed):
        if i in errors_by_idx:
            out_rows.append({
                "position": i,
                "peptide_name": item["peptide_name"],
                "sequence": item["sequence"],
                "error": errors_by_idx[i],
            })
        else:
            p = scored_by_idx[i]
            out_rows.append({
                "position": i,
                "peptide_name": item["peptide_name"],
                "sequence": item["sequence"],
                "value": p.get("value"),
                "raw_value": p.get("raw_value"),
                "unit": p.get("unit") or model_entry.get("unit"),
                "potency": p.get("potency"),
                "potency_note": p.get("potency_note"),
                "in_domain": p.get("in_domain"),
                "ad_distance": p.get("ad_distance"),
                "ad_threshold": p.get("ad_threshold"),
                "error": None,
            })

    return JSONResponse({
        "model": {k: v for k, v in model_entry.items() if k != "path"},
        "results": out_rows,
    })


@router.get("/targets/detail", response_class=HTMLResponse)
def target_detail(request: Request, target: str = "", activity_group: str = "", metric: str = "",
                  unit: str = "", sort: str = db.DEFAULT_TARGET_SORT, direction: str = "desc",
                  strains: int = 1, exclude_anomalies: int = 0, page: int = 1, sar: int = 0,
                  group_by: str = "sequence") -> Any:
    """
    One target: every released peptide measured against it, and optionally its SAR report.

    :param request: Incoming request, required by the template engine.
    :param target: A ``target_organism`` value, exactly as the index lists it.
    :param activity_group: Restrict to one activity class.
    :param metric: Restrict to one assay type.
    :param unit: Restrict to one reported unit. Required, with ``metric``, for a SAR report.
    :param group_by: How the SAR report collapses repeats into one row per peptide --
        ``"sequence"`` or ``"entry"``; see :data:`sample.sar.GROUPINGS`.
    :param sort: A key of :data:`sample.db.TARGET_ACTIVITY_SORTS`.
    :param direction: ``"desc"`` or ``"asc"``.
    :param strains: 1 to include names extending ``target`` by a suffix, 0 for an exact match.
    :param exclude_anomalies: 1 to filter out sequences flagged as Isolation Forest anomalies.
    :param page: 1-based page of activity rows.
    :param sar: 1 to compute the structure-activity report, which costs a scan of the cohort's
        descriptors and so is opt-in rather than built on every page view.
    :returns: The rendered ``target_detail`` template.
    :raises HTTPException: 400 when no target is named.
    """
    from urllib.parse import urlencode

    target = target.strip()
    if not target:
        raise HTTPException(status_code=400, detail="No target named.")

    page = max(1, int(page))
    include_strains = bool(strains)
    hide_anomalies = bool(exclude_anomalies)
    descending = direction != "asc"
    rows, total, n_peptides = db.target_activities(
        target, include_strains=include_strains, activity_group=activity_group.strip(),
        metric=metric.strip(), unit=unit.strip(), sort=sort, descending=descending,
        limit=TARGET_ACTIVITIES_PER_PAGE, offset=(page - 1) * TARGET_ACTIVITIES_PER_PAGE,
        exclude_anomalies=hide_anomalies)
    facets = db.target_facets(target, include_strains=include_strains,
                              activity_group=activity_group.strip(), metric=metric.strip(),
                              exclude_anomalies=hide_anomalies)

    # Every filter is part of the report's cache key, so changing one recomputes rather than
    # returning the previous selection's numbers.
    report = None
    if sar:
        from sample import sar as sar_module
        report = sar_module.sar_report(target, include_strains=include_strains,
                                       activity_group=activity_group.strip(),
                                       metric=metric.strip(), unit=unit.strip(),
                                       group_by=group_by, exclude_anomalies=hide_anomalies)

    base = [("target", target), ("activity_group", activity_group.strip()),
            ("metric", metric.strip()), ("unit", unit.strip()),
            ("strains", "1" if include_strains else "0"),
            ("exclude_anomalies", "1" if hide_anomalies else ""),
            ("group_by", group_by)]
    from sample import model_registry
    target_models = model_registry.organism_regression_models_by_target().get(target.lower(), [])
    return templates.TemplateResponse(request, "target_detail.html", {
        "active_tab": "targets", "title": target,
        "target": target, "rows": rows, "total": total, "n_peptides": n_peptides,
        "target_models": target_models,
        "facets": facets, "activity_group": activity_group.strip(), "metric": metric.strip(),
        "unit": unit.strip(), "sort": sort, "direction": "desc" if descending else "asc",
        "group_by": group_by, "groupings": sar_groupings(),
        "include_strains": include_strains, "exclude_anomalies": hide_anomalies, "sar": report,
        "sortable": list(db.TARGET_ACTIVITY_SORTS),
        "page": page, "per_page": TARGET_ACTIVITIES_PER_PAGE,
        "pages": max(1, (total + TARGET_ACTIVITIES_PER_PAGE - 1) // TARGET_ACTIVITIES_PER_PAGE),
        "query_string": urlencode([(k, v) for k, v in base if v]),
        "sort_query": urlencode([(k, v) for k, v in base + [("sar", "1" if sar else "")] if v]),
        "export_limit": TARGET_EXPORT_LIMIT,
    })


@router.get("/targets/export")
def export_target(target: str = "", activity_group: str = "", metric: str = "", unit: str = "",
                  sort: str = db.DEFAULT_TARGET_SORT, direction: str = "desc", strains: int = 1,
                  exclude_anomalies: int = 0, format: str = "json") -> Response:
    """
    One target's whole cohort, as JSON, CSV or FASTA, in the ranking the page is showing.

    :param target: A ``target_organism`` value, exactly as the index lists it.
    :param activity_group: Restrict to one activity class.
    :param metric: Restrict to one assay type.
    :param unit: Restrict to one reported unit.
    :param sort: A key of :data:`sample.db.TARGET_ACTIVITY_SORTS`.
    :param direction: ``"desc"`` or ``"asc"``.
    :param strains: 1 to include names extending ``target`` by a suffix.
    :param exclude_anomalies: 1 to exclude sequences flagged as Isolation Forest anomalies.
    :param format: ``"json"``, ``"csv"`` or ``"fasta"``.
    :returns: A file download. FASTA carries one record per peptide, deduplicated, with its best
        measurement in the description; JSON and CSV carry one row per measurement.
    :raises HTTPException: 400 for an unknown format or a missing target, 404 when nothing matched.
    """
    if format not in ("json", "csv", "fasta"):
        raise HTTPException(status_code=400, detail="format must be json, csv or fasta.")
    target = target.strip()
    if not target:
        raise HTTPException(status_code=400, detail="No target named.")

    hide_anomalies = bool(exclude_anomalies)
    rows, total, n_peptides = db.target_activities(
        target, include_strains=bool(strains), activity_group=activity_group.strip(),
        metric=metric.strip(), unit=unit.strip(), sort=sort, descending=direction != "asc",
        limit=TARGET_EXPORT_LIMIT, exclude_anomalies=hide_anomalies)
    if not rows:
        raise HTTPException(status_code=404, detail="No measured activities for that target.")

    stem = re.sub(r"[^A-Za-z0-9]+", "_", target).strip("_").lower() or "target"
    if format == "fasta":
        lines: List[str] = []
        for row in rows:
            if not row.get("sequence"):
                continue
            potency = row.get("potency")
            note = f" potency={potency:.2f}" if isinstance(potency, (int, float)) else ""
            lines.append(f">{row['entry_id']} {row.get('activity_type') or '?'}"
                         f" {row.get('target_organism') or target}{note}")
            lines.extend(row["sequence"][i:i + 60] for i in range(0, len(row["sequence"]), 60))
        body, media, ext = "\n".join(lines) + "\n", "text/x-fasta", "fasta"
    elif format == "csv":
        frame = pd.DataFrame(rows)
        body, media, ext = frame.to_csv(index=False), "text/csv", "csv"
    else:
        body = json.dumps({
            "target": target, "activity_group": activity_group.strip(),
            "metric": metric.strip(), "unit": unit.strip(), "include_strains": bool(strains),
            "exclude_anomalies": hide_anomalies,
            "n_activities": total, "n_peptides": n_peptides,
            "exported": len(rows), "activities": rows}, indent=2, default=str)
        media, ext = "application/json", "json"

    return Response(content=body, media_type=media, headers={
        "Content-Disposition": f'attachment; filename="sample_{stem}.{ext}"'})


@router.get("/targets/sar.csv")
def export_target_sar(target: str = "", activity_group: str = "", metric: str = "",
                      unit: str = "", strains: int = 1, exclude_anomalies: int = 0,
                      group_by: str = "sequence") -> Response:
    """
    One target's structure-activity report as CSV: a row per descriptor.

    :param target: A ``target_organism`` value, exactly as the index lists it.
    :param activity_group: Restrict to one activity class.
    :param metric: Restrict to one assay type.
    :param strains: 1 to include names extending ``target`` by a suffix.
    :param exclude_anomalies: 1 to exclude sequences flagged as Isolation Forest anomalies.
    :returns: A CSV download.
    :raises HTTPException: 400 when no target is named, 404 when the cohort is too small for a
        report (the page states the same reason in prose).
    """
    from sample import sar as sar_module

    target = target.strip()
    if not target:
        raise HTTPException(status_code=400, detail="No target named.")
    report = sar_module.sar_report(target, include_strains=bool(strains),
                                   activity_group=activity_group.strip(), metric=metric.strip(),
                                   unit=unit.strip(), group_by=group_by,
                                   exclude_anomalies=bool(exclude_anomalies))
    if not report["rows"]:
        raise HTTPException(
            status_code=404,
            detail="; ".join(report["caveats"]) or "Not enough measured peptides for a report.")

    frame = pd.DataFrame([{
        "descriptor": r["label"],
        "spearman_rho": r["rho"],
        "p_value": r["p_value"],
        "q_value_bh": r["q_value"],
        "significant_q_0.05": r["significant"],
        "n_peptides": r["n"],
        "median": r["median"],
        **{f"median_{q['label']}": v
           for q, v in zip(report["quartiles"], r["by_quartile"])},
    } for r in report["rows"]])
    stem = re.sub(r"[^A-Za-z0-9]+", "_", target).strip("_").lower() or "target"
    return Response(content=frame.to_csv(index=False), media_type="text/csv", headers={
        "Content-Disposition": f'attachment; filename="sample_{stem}_sar.csv"'})


#: Formats the SAR correlation plot is offered in, mapped to their served media types. Raster and
#: vector both, because a figure headed for a manuscript needs the vector forms and one pasted
#: into a slide or an email needs the raster ones.
SAR_PLOT_FORMATS: Dict[str, str] = {
    "png": "image/png",
    "tiff": "image/tiff",
    "svg": "image/svg+xml",
    "pdf": "application/pdf",
}


def _render_sar_plot(series: Dict[str, Any], fmt: str) -> bytes:
    """
    Draws one descriptor against activity: the cohort as points, a dashed least-squares trend
    through them, the quartile medians the report's table prints, and a histogram on each axis.

    Built on ``matplotlib.figure.Figure`` with the Agg canvas rather than ``pyplot``, because
    pyplot keeps a global figure registry that is not safe to share between request threads and
    would leak a figure per view (the same reason :mod:`sample.structure_analysis` refuses to
    import it). The figure is drawn light-on-white in every format: these are downloads headed
    for a manuscript or a slide, where a baked-in dark theme is the wrong default, and the page
    shows the preview on a white panel to match.

    :param series: A :func:`sample.sar.descriptor_series` result.
    :param fmt: A key of :data:`SAR_PLOT_FORMATS`.
    :returns: The encoded figure.
    """
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    x = np.asarray(series["x"], dtype=float)
    y = np.asarray(series["y"], dtype=float)

    figure = Figure(figsize=(7.6, 5.6), dpi=200, facecolor="white")
    FigureCanvasAgg(figure)
    # A joint layout: the scatter carries the relationship, the marginals carry the
    # distributions it is drawn from. Reading a correlation without seeing that one variable is
    # bimodal, or that half the cohort sits in one bin, is how a coefficient misleads.
    grid = figure.add_gridspec(2, 2, width_ratios=(4.2, 1.0), height_ratios=(1.0, 4.2),
                               wspace=0.04, hspace=0.05)
    axes = figure.add_subplot(grid[1, 0])
    top = figure.add_subplot(grid[0, 0], sharex=axes)
    right = figure.add_subplot(grid[1, 1], sharey=axes)

    alpha = 0.5 if len(x) < 400 else (0.3 if len(x) < 3000 else 0.18)
    axes.scatter(x, y, s=14, alpha=alpha, color="#0284c7", linewidths=0,
                 label=f"{len(x):,} peptides", rasterized=len(x) > 5000)

    # The dashed trend line. Least squares, drawn across the observed range only so it never
    # implies the relationship holds where no peptide was measured.
    if series.get("slope") is not None:
        span = np.linspace(float(x.min()), float(x.max()), 100)
        axes.plot(span, series["slope"] * span + series["intercept"],
                  color="#dc2626", linestyle="--", linewidth=1.8, zorder=4,
                  label=f"trend ({series['slope']:+.3g} per unit)")

    # The quartile medians the report's table prints, drawn here so the plot and the table
    # cannot disagree: each point is one activity quartile's median descriptor value against
    # that quartile's median activity.
    quartile_x = [v for v in series["by_quartile"] if v is not None]
    quartile_y = [q["activity_median"] for q, v in zip(series["quartiles"], series["by_quartile"])
                  if v is not None]
    if len(quartile_x) >= 2:
        axes.plot(quartile_x, quartile_y, color="#b45309", marker="o", markersize=7,
                  linewidth=2.0, markeredgecolor="white", markeredgewidth=1.2,
                  label="activity-quartile medians", zorder=5)

    bins = max(12, min(48, int(np.sqrt(len(x)))))
    top.hist(x, bins=bins, color="#0284c7", alpha=0.55, edgecolor="white", linewidth=0.4)
    right.hist(y, bins=bins, orientation="horizontal", color="#0284c7", alpha=0.55,
               edgecolor="white", linewidth=0.4)
    for marginal in (top, right):
        marginal.set_facecolor("white")
        for side in ("top", "right", "left", "bottom"):
            marginal.spines[side].set_visible(False)
        marginal.tick_params(labelbottom=False, labelleft=False, length=0)
    # Counts are a distraction on a marginal; the shape is the point.
    top.tick_params(labelleft=False)
    right.tick_params(labelbottom=False)
    top.set_title(f"{series['label']} vs activity against {series['target']}"
                  + (f"\n{' / '.join(p for p in (series['metric'], series['unit']) if p)}"
                     if (series["metric"] or series["unit"]) else ""), fontsize=11, pad=8)

    # A second y-axis in standard deviations. The raw -log10 value only means something once
    # the reader knows the spread it sits in, and the z-score is what makes "unusually potent
    # for this target" a statement rather than an impression.
    sd = series.get("activity_sd") or 0.0
    mean = series.get("activity_mean") or 0.0
    if sd > 0:
        # Attached to the right-hand marginal, which shares this y-axis: hung off the scatter
        # itself the labels would fall underneath that panel and never be seen.
        z_axis = right.secondary_yaxis(
            "right", functions=(lambda v: (v - mean) / sd, lambda z: z * sd + mean))
        z_axis.set_ylabel("z-score (within this cohort)", fontsize=9, color="#64748b")
        z_axis.tick_params(colors="#64748b", labelsize=8)
        for level in (-2.0, 2.0):
            axes.axhline(mean + level * sd, color="#94a3b8", linestyle=":", linewidth=0.9,
                         zorder=1)
        axes.annotate("±2 SD", xy=(0.995, mean + 2 * sd), xycoords=("axes fraction", "data"),
                      ha="right", va="bottom", fontsize=7.5, color="#94a3b8")

    axes.set_xlabel(series["label"], fontsize=10)
    axes.set_ylabel(series["activity_label"], fontsize=10)

    q = series["q_value"]
    q_text = f"{q:.1e}" if q < 0.001 else f"{q:.3f}"
    axes.annotate(f"Spearman $\\rho$ = {series['rho']:+.3f}\nq = {q_text}",
                  xy=(0.02, 0.98), xycoords="axes fraction", va="top", ha="left", fontsize=9,
                  bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8fafc",
                            edgecolor="#cbd5e1", linewidth=0.8))

    axes.set_facecolor("white")
    axes.grid(True, color="#e2e8f0", linewidth=0.7)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color("#94a3b8")
    axes.tick_params(colors="#475569", labelsize=9)
    axes.legend(loc="lower right", fontsize=8, framealpha=0.9, edgecolor="#cbd5e1")

    buffer = io.BytesIO()
    # TIFF has no matplotlib writer of its own: Agg renders it through Pillow, which needs the
    # "tif"/"tiff" alias spelled the way it registers them.
    figure.savefig(buffer, format=fmt, facecolor="white", bbox_inches="tight")
    return buffer.getvalue()


@router.get("/targets/sar/plot")
def target_sar_plot(target: str = "", descriptor: str = "", activity_group: str = "",
                    metric: str = "", unit: str = "", strains: int = 1,
                    exclude_anomalies: int = 0, format: str = "svg",
                    download: int = 0, group_by: str = "sequence") -> Response:
    """
    One descriptor's correlation with activity against a target, as a figure.

    Serves both the inline preview the report table expands (``download=0``, which renders
    inline) and the four download formats (``download=1``, which attaches).

    :param target: A ``target_organism`` value, exactly as the index lists it.
    :param descriptor: A descriptor key from the report.
    :param activity_group: Restrict to one activity class.
    :param metric: Restrict to one assay type.
    :param unit: Restrict to one reported unit.
    :param strains: 1 to include names extending ``target`` by a suffix.
    :param exclude_anomalies: 1 to exclude sequences flagged as Isolation Forest anomalies.
    :param format: ``"png"``, ``"tiff"``, ``"svg"`` or ``"pdf"``.
    :param download: 1 to send as an attachment rather than for display.
    :returns: The figure.
    :raises HTTPException: 400 for an unknown format or a missing target, 404 when the report
        holds no row for that descriptor.
    """
    from sample import sar as sar_module

    if format not in SAR_PLOT_FORMATS:
        raise HTTPException(status_code=400,
                            detail="format must be one of " + ", ".join(SAR_PLOT_FORMATS))
    target = target.strip()
    if not target:
        raise HTTPException(status_code=400, detail="No target named.")

    series = sar_module.descriptor_series(
        target, descriptor.strip(), include_strains=bool(strains),
        activity_group=activity_group.strip(), metric=metric.strip(), unit=unit.strip(),
        group_by=group_by, exclude_anomalies=bool(exclude_anomalies))
    if series is None:
        raise HTTPException(
            status_code=404,
            detail=f"No correlation for {descriptor!r} in this cohort. Choose an assay metric "
                   "and a unit, and check the cohort is large enough for a report.")

    body = _render_sar_plot(series, format)
    stem = re.sub(r"[^A-Za-z0-9]+", "_",
                  f"{target} {descriptor} {metric} {unit}").strip("_").lower() or "sar"
    disposition = "attachment" if download else "inline"
    return Response(content=body, media_type=SAR_PLOT_FORMATS[format], headers={
        "Content-Disposition": f'{disposition}; filename="sample_{stem}.{format}"'})


@router.get("/datasets", response_class=HTMLResponse)
def datasets(request: Request) -> Any:
    """
    The downloadable release artifacts.

    :param request: Incoming request.
    :returns: The rendered ``datasets`` template.
    """
    listing = []
    for key, label in DATASET_LABELS.items():
        path = DATASET_PATHS[key]
        exists = os.path.exists(path)
        listing.append({
            "name": label,
            "file": os.path.basename(path) if exists else "N/A",
            "size": f"{os.path.getsize(path) / (1024 * 1024):.2f} MB" if exists else "0.00 MB",
            "status": "Available" if exists else "Not Generated",
            "key": key,
        })
    return templates.TemplateResponse(request, "datasets.html", {
        "active_tab": "datasets", "title": "Datasets & External DBs",
        "datasets_list": listing,
        "dbs": SOURCE_DATABASES,
    })


@router.get("/datasets/download/{key}")
def download_dataset(key: str) -> Response:
    """
    Serves one release artifact.

    :param key: Symbolic artifact name, resolved against :data:`DATASET_PATHS` so an arbitrary
        path cannot be requested.
    :returns: A file download.
    :raises HTTPException: 404 when the key is unknown or the file has not been generated.
    """
    from fastapi.responses import FileResponse

    path = DATASET_PATHS.get(key)
    if not path or not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Dataset not found or not generated yet.")
    return FileResponse(path, filename=os.path.basename(path),
                        media_type="application/octet-stream")


#: Matches a family id exactly as :func:`sample.families` mints it (``SAMPLE_FAM_`` plus a
#: zero-padded 6-digit number) -- the gate for :func:`family_detail` and :func:`download_family_hmm`,
#: since those routes turn `family_id` straight into a filesystem path, and a path-traversal payload
#: (``../../etc/passwd``) would be rejected by this pattern before it ever reaches ``os.path.join``.
_FAMILY_ID_PATTERN = re.compile(r"^SAMPLE_FAM_\d{6}$")


@router.get("/families/{family_id}", response_class=HTMLResponse)
def family_detail(request: Request, family_id: str, all: int = 0) -> Any:
    """
    Renders the family overview page with sequence logo, multiple sequence alignment (MSA),
    and an action button to download the profile HMM.

    :param request: Incoming HTTP request.
    :param family_id: SAMPLE family identifier, e.g. ``SAMPLE_FAM_000001``.
    :param all: If 1, displays all aligned sequences instead of capping at 100.
    :returns: Rendered HTML response.
    :raises HTTPException: 400 for malformed family id, 404 if family not found.
    """
    if not _FAMILY_ID_PATTERN.match(family_id):
        raise HTTPException(status_code=400, detail="Malformed family id.")

    from sample.family_hmms import HMM_DIR
    from sample.logo import compute_logo_data, generate_logo_svg, make_ruler, parse_alignment_file

    try:
        aln_path = os.path.join(HMM_DIR, f"{family_id}.aln")
        hmm_path = os.path.join(HMM_DIR, f"{family_id}.hmm")
        fasta_path = os.path.join(HMM_DIR, f"{family_id}.fasta")

        db_rows, db_total = db.family_members(family_id, limit=500)
        has_aln = os.path.exists(aln_path)
        has_hmm = os.path.exists(hmm_path)

        if not has_aln and not has_hmm and db_total == 0:
            raise HTTPException(status_code=404, detail=f"Family {family_id} not found.")

        records = parse_alignment_file(aln_path) if has_aln else []
        if not records and db_rows:
            records = [(r["entry_id"], r.get("sequence") or "") for r in db_rows if r.get("sequence")]

        logo_data = compute_logo_data(records)
        logo_svg = generate_logo_svg(logo_data)
        ruler_line = make_ruler(logo_data.get("aln_length") or 0)

        total_sequences = len(records)
        total_members = max(total_sequences, db_total)

        # All peptides in this family (descriptors, organism, name, length)
        peptides = db.get_family_peptides(family_id, entry_ids=[r[0] for r in records])
        if not peptides and records:
            for eid, aln_seq in records:
                clean = aln_seq.replace("-", "").replace(".", "")
                peptides.append({
                    "entry_id": eid,
                    "sequence": clean,
                    "length": len(clean),
                    "primary_name": None,
                    "source_organism": None,
                    "molecular_weight": None,
                    "charge": None,
                    "logp": None,
                    "source": None,
                })

        displayed_records = records if all == 1 else records[:100]
        displayed_sequences = [
            {
                "entry_id": eid,
                "aligned_seq": seq,
                "length": len(seq.replace("-", "").replace(".", "")),
            }
            for eid, seq in displayed_records
        ]
        raw_fasta = "\n".join(f">{eid}\n{seq}" for eid, seq in records)

        return templates.TemplateResponse(request, "family_detail.html", {
            "active_tab": "dashboard",
            "title": f"Family {family_id}",
            "family_id": family_id,
            "has_hmm": has_hmm,
            "has_aln": has_aln,
            "has_fasta": os.path.exists(fasta_path),
            "total_members": max(total_members, len(peptides)),
            "total_sequences": total_sequences,
            "displayed_sequences": displayed_sequences,
            "logo_data": logo_data,
            "logo_svg": logo_svg,
            "ruler_line": ruler_line,
            "raw_fasta": raw_fasta,
            "peptides": peptides,
            "peptides_json": json.dumps(peptides, default=str),
        })
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(f"Unexpected error serving family {family_id}: {exc}")
        raise HTTPException(
            status_code=500,
            detail=f"An unexpected error occurred while rendering family {family_id}: {exc}"
        )


@router.get("/families/{family_id}/peptides.csv")
def download_family_peptides_csv(family_id: str) -> Response:
    """Exports all peptides within the family as a CSV spreadsheet download."""
    import csv
    import io

    if not _FAMILY_ID_PATTERN.match(family_id):
        raise HTTPException(status_code=400, detail="Malformed family id.")

    from sample.family_hmms import HMM_DIR
    from sample.logo import parse_alignment_file

    aln_path = os.path.join(HMM_DIR, f"{family_id}.aln")
    records = parse_alignment_file(aln_path) if os.path.exists(aln_path) else []
    entry_ids = [r[0] for r in records]

    peptides = db.get_family_peptides(family_id, entry_ids=entry_ids)
    if not peptides and records:
        for eid, aln_seq in records:
            clean = aln_seq.replace("-", "").replace(".", "")
            peptides.append({
                "entry_id": eid,
                "sequence": clean,
                "length": len(clean),
                "primary_name": None,
                "source_organism": None,
                "molecular_weight": None,
                "charge": None,
                "logp": None,
                "source": None,
            })

    if not peptides:
        raise HTTPException(status_code=404, detail="No peptides found for this family.")

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "entry_id", "primary_name", "sequence", "length", "source_organism",
        "molecular_weight", "charge", "logp", "source"
    ])
    for p in peptides:
        writer.writerow([
            p.get("entry_id") or "",
            p.get("primary_name") or "",
            p.get("sequence") or "",
            p.get("length") or "",
            p.get("source_organism") or "",
            p.get("molecular_weight") if p.get("molecular_weight") is not None else "",
            p.get("charge") if p.get("charge") is not None else "",
            p.get("logp") if p.get("logp") is not None else "",
            p.get("source") or "",
        ])

    csv_data = output.getvalue()
    return Response(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="family_{family_id}_peptides.csv"'},
    )


@router.get("/families/{family_id}/peptides.json")
def download_family_peptides_json(family_id: str) -> Response:
    """Exports all peptides within the family as a JSON download."""
    if not _FAMILY_ID_PATTERN.match(family_id):
        raise HTTPException(status_code=400, detail="Malformed family id.")

    from sample.family_hmms import HMM_DIR
    from sample.logo import parse_alignment_file

    aln_path = os.path.join(HMM_DIR, f"{family_id}.aln")
    records = parse_alignment_file(aln_path) if os.path.exists(aln_path) else []
    entry_ids = [r[0] for r in records]

    peptides = db.get_family_peptides(family_id, entry_ids=entry_ids)
    if not peptides and records:
        for eid, aln_seq in records:
            clean = aln_seq.replace("-", "").replace(".", "")
            peptides.append({
                "entry_id": eid,
                "sequence": clean,
                "length": len(clean),
                "primary_name": None,
                "source_organism": None,
                "molecular_weight": None,
                "charge": None,
                "logp": None,
                "source": None,
            })

    if not peptides:
        raise HTTPException(status_code=404, detail="No peptides found for this family.")

    return Response(
        content=json.dumps(peptides, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="family_{family_id}_peptides.json"'},
    )


@router.get("/families/{family_id}/aln")
def download_family_aln(family_id: str) -> Response:
    """Serves the family multiple sequence alignment (.aln) as a plain-text download."""
    from fastapi.responses import FileResponse
    from sample.family_hmms import HMM_DIR

    if not _FAMILY_ID_PATTERN.match(family_id):
        raise HTTPException(status_code=400, detail="Malformed family id.")
    path = os.path.join(HMM_DIR, f"{family_id}.aln")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Alignment file not found.")
    return FileResponse(path, filename=f"{family_id}.aln", media_type="text/plain")


@router.get("/families/{family_id}/fasta")
def download_family_fasta(family_id: str) -> Response:
    """Serves the unaligned FASTA for the family as a download."""
    from fastapi.responses import FileResponse
    from sample.family_hmms import HMM_DIR

    if not _FAMILY_ID_PATTERN.match(family_id):
        raise HTTPException(status_code=400, detail="Malformed family id.")
    path = os.path.join(HMM_DIR, f"{family_id}.fasta")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="FASTA file not found.")
    return FileResponse(path, filename=f"{family_id}.fasta", media_type="text/plain")


@router.get("/families/{family_id}/hmm")
def download_family_hmm(family_id: str) -> Response:
    """
    Serves one family's profile HMM, built by `hmmbuild` from its own cluster alignment
    (:func:`sample.family_hmms.build_one_hmm`), as a plain-text `.hmm` download.

    :param family_id: A SAMPLE-derived cluster id, e.g. ``SAMPLE_FAM_000001``.
    :returns: The `.hmm` file as a download.
    :raises HTTPException: 400 for a malformed id (see :data:`_FAMILY_ID_PATTERN`); 404 when the
        id is well-formed but no HMM was built for it (below :data:`sample.family_hmms.MIN_FAMILY_SIZE`,
        or the build simply has not reached it yet).
    """
    from fastapi.responses import FileResponse

    from sample.family_hmms import HMM_DIR

    if not _FAMILY_ID_PATTERN.match(family_id):
        raise HTTPException(status_code=400, detail="Malformed family id.")
    path = os.path.join(HMM_DIR, f"{family_id}.hmm")
    if not os.path.exists(path):
        raise HTTPException(status_code=404,
                            detail="No HMM was built for this family (too small, or not built yet).")
    return FileResponse(path, filename=f"{family_id}.hmm", media_type="text/plain")


#: Records per page. The listing is one row of static markup each, so this is about what the
#: browser renders comfortably rather than what the server can produce.
EXTRACTIONS_PER_PAGE = 100

#: Cached ``(signature, items)`` for the extraction index. Rebuilding it means listing tens of
#: thousands of directory entries, which is far too slow to repeat on every page of a paged view.
_extraction_index: Optional[Tuple[Tuple[float, ...], List[dict]]] = None


def _extraction_dirs() -> List[Tuple[str, str, str]]:
    """:returns: ``(directory, source label, record type)`` for every extraction source."""
    dirs: List[Tuple[str, str, str]] = []
    literature = extraction_dir("literature")
    if os.path.isdir(literature):
        for source in sorted(os.listdir(literature)):
            path = os.path.join(literature, source)
            if os.path.isdir(path):
                dirs.append((path, source.upper(), "Literature"))
    patents = os.path.join(DATA_DIR, "patent_data_json", "google_patents")
    if os.path.isdir(patents):
        dirs.append((patents, "GOOGLE PATENTS", "Patent"))
    return dirs


def extraction_index() -> List[dict]:
    """
    Every extraction record, listed once and cached.

    The listing is ~46,000 files across the literature and patent directories. Reading it per
    request made the page slow before it was paged and would make it slower after, since each page
    would repeat the same full scan to slice 100 rows out of it.

    Invalidated on the directories' modification times, so a pipeline run that writes new
    extractions is picked up without a restart, while ordinary paging costs nothing.

    :returns: One dict per record, ordered by source then filename.
    """
    global _extraction_index

    dirs = _extraction_dirs()
    signature = tuple(os.path.getmtime(d) for d, _, _ in dirs)
    if _extraction_index is not None and _extraction_index[0] == signature:
        return _extraction_index[1]

    items: List[dict] = []
    for path, source, kind in dirs:
        for name in sorted(os.listdir(path)):
            if name.endswith(".json"):
                items.append({"id": name[:-5], "source": source,
                              "file_name": name, "type": kind})

    _extraction_index = (signature, items)
    logger.info(f"Indexed {len(items)} extraction records for the browser.")
    return items


@router.get("/extractions", response_class=HTMLResponse)
def extractions(request: Request, page: int = 1, q: str = "") -> Any:
    """
    Paged browser over the per-document extraction records.

    Paged because the unpaged version rendered every record into one table -- around 46,000 rows,
    several tens of megabytes of HTML. Browsers do parse that, eventually; the page took seconds
    to become interactive and the theme could not be applied until it had.

    :param request: Incoming request.
    :param page: 1-based page number, clamped into range so a hand-edited URL cannot produce an
        empty page or an exception.
    :param q: Optional case-insensitive filter over the record id and filename.
    :returns: The rendered ``extractions`` template.
    """
    items = extraction_index()

    needle = q.strip().lower()
    if needle:
        items = [i for i in items
                 if needle in i["id"].lower() or needle in i["file_name"].lower()]

    total = len(items)
    pages = max(1, (total + EXTRACTIONS_PER_PAGE - 1) // EXTRACTIONS_PER_PAGE)
    page = max(1, min(int(page or 1), pages))
    start = (page - 1) * EXTRACTIONS_PER_PAGE

    return templates.TemplateResponse(request, "extractions.html", {
        "active_tab": "extractions", "title": "LLM Extractions",
        "extracted_items": items[start:start + EXTRACTIONS_PER_PAGE],
        "page": page, "pages": pages, "total": total, "query": q,
        "start_index": start + 1 if total else 0,
        "end_index": min(start + EXTRACTIONS_PER_PAGE, total),
    })


@router.get("/extractions/view/{item_type}/{source}/{filename}", response_class=HTMLResponse)
def view_extraction_file(request: Request, item_type: str, source: str, filename: str) -> Any:
    """
    Shows one extraction record.

    :param request: Incoming request.
    :param item_type: ``"patent"`` or ``"literature"``.
    :param source: Source subdirectory, e.g. ``"pubmed"``.
    :param filename: Basename of the JSON record.
    :returns: The rendered ``view_extraction`` template.
    :raises HTTPException: 404 when the record does not exist, 400 for a traversing filename.
    """
    if os.path.basename(filename) != filename or os.path.basename(source) != source:
        raise HTTPException(status_code=400, detail="Invalid path component.")

    if item_type == "patent":
        path = os.path.join(extraction_dir("patent"), "google_patents", filename)
    else:
        path = os.path.join(extraction_dir("literature"), source, filename)

    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Extraction file not found.")

    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    return templates.TemplateResponse(request, "view_extraction.html", {
        "active_tab": "extractions", "title": "View Extraction",
        "filename": filename, "json_data": data,
        "json_pretty": json.dumps(data, indent=4, ensure_ascii=False),
        "item_type": item_type, "source": source,
    })


@router.get("/models", response_class=HTMLResponse)
def models(request: Request) -> Any:
    """
    The model chooser, prediction form and recent jobs.

    :param request: Incoming request.
    :returns: The rendered ``models`` template.
    """
    from sample import model_registry, prediction_store
    from sample.inference import MAX_PEPTIDES_PER_JOB

    report_path = os.path.join(DATA_DIR, "sample_final_release", "validation_report.json")
    metrics = None
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as fh:
            metrics = json.load(fh)

    # Step 47's report, read as-is: the webserver only ever displays the comparison already
    # computed on disk, never triggers benchmark_all()/train_all() itself from a page load.
    benchmark_path = os.path.join(DATA_DIR, "sample_final_release", "benchmark_report.json")
    benchmarks = None
    if os.path.exists(benchmark_path):
        with open(benchmark_path, "r", encoding="utf-8") as fh:
            raw_benchmarks = json.load(fh)
        benchmarks = [
            {"model_id": model_id, **result}
            for model_id, result in raw_benchmarks.items() if "error" not in result
        ]

    try:
        available = model_registry.list_models()
    except Exception as e:
        logger.error(f"Could not enumerate models: {e}")
        available = []

    try:
        prediction_store.init_db()
        session_id = request.cookies.get("sample_session_id") or getattr(request.state, "session_id", None)
        jobs = prediction_store.recent_jobs(limit=10, session_id=session_id) if session_id else []
    except Exception as e:
        logger.error(f"Could not read prediction jobs: {e}")
        jobs = []

    return templates.TemplateResponse(request, "models.html", {
        "active_tab": "models", "title": "AMP Prediction",
        "metrics": metrics, "models": available, "jobs": jobs,
        "max_peptides": MAX_PEPTIDES_PER_JOB,
        "benchmarks": benchmarks,
    })


@router.get("/models/{model_id:path}/dataset", response_class=HTMLResponse)
def model_dataset_page(request: Request, model_id: str) -> Any:
    """
    Full validation report and train/test peptide split for one model.

    :param request: Incoming request.
    :param model_id: Id from the models page, e.g. ``antibacterial/general/any/classification/esm2``.
    :returns: The rendered ``model_dataset`` template.
    :raises HTTPException: 404 when the model id is not in the registry.
    """
    from sample import model_registry

    entry = model_registry.get_model_entry(model_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Unknown model {model_id!r}.")
    dataset = model_registry.get_model_dataset(model_id)
    # y-randomization only stores a null distribution for the primary metric (see
    # sample.ml_models._y_randomization) -- AUC for a classifier, R^2 for a regressor. The template
    # needs to know which row of the metrics table that null actually corresponds to.
    is_regression = bool(dataset) and str(dataset.get("learning_task")) == "regression"

    return templates.TemplateResponse(request, "model_dataset.html", {
        "active_tab": "models", "title": f"Dataset — {entry.get('label', model_id)}",
        "entry": entry, "dataset": dataset, "model_id": model_id,
        "primary_metric": "r2" if is_regression else "roc_auc",
    })


@router.get("/models/{model_id:path}/dataset/download")
def download_model_dataset(model_id: str) -> Response:
    """
    Serves the exact train/test peptide split as a CSV, for a model whose page is open.

    :param model_id: Id from the models page.
    :returns: A ``text/csv`` download with one ``entry_id,split`` row per peptide.
    :raises HTTPException: 404 when the model is unknown or has no dataset record.
    """
    from sample import model_registry

    record = model_registry.get_model_dataset(model_id)
    if record is None:
        raise HTTPException(status_code=404,
                            detail=f"No dataset record for model {model_id!r}.")
    if not record.get("train_entry_ids") and not record.get("test_entry_ids"):
        raise HTTPException(
            status_code=404,
            detail=f"Model {model_id!r} uses 5-fold 40% CD-HIT cross-validation rather than a single train/holdout split.")

    lines = ["entry_id,split"]
    lines += [f"{entry_id},train" for entry_id in record.get("train_entry_ids", [])]
    lines += [f"{entry_id},test" for entry_id in record.get("test_entry_ids", [])]
    filename = model_id.replace("/", "_") + "_dataset.csv"
    return Response(content="\n".join(lines) + "\n", media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@router.get("/models/{model_id:path}/dataset/holdout.fasta")
def download_model_holdout_fasta(model_id: str) -> Response:
    """
    Serves a model's saved holdout as FASTA -- the same peptides step 47's benchmark scores the
    model and its reference tool against (see :func:`sample.benchmark.benchmark_holdout`), ready to
    hand to a tool this project has not wrapped (a web upload form, an unpackaged CLI) for an
    independent, apples-to-apples comparison.

    Prefers the ``<block>.holdout.fasta`` file train-ml writes beside every kept model's ``.pkl``
    (see :func:`sample.ml_models.train_all`) -- a plain file read, no recomputation. Falls back to
    computing it on demand (:func:`sample.benchmark.holdout_fasta`) for a release built before that
    existed, which still has ``test_entry_ids`` in its ``dataset.json`` but no sibling FASTA file.

    :param model_id: Id from the models page.
    :returns: A FASTA download.
    :raises HTTPException: 404 when the model is unknown or has no stored holdout.
    """
    from fastapi.responses import FileResponse

    from sample import model_registry
    from sample.benchmark import holdout_fasta

    entry = model_registry.get_model_entry(model_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Unknown model {model_id!r}.")
    if entry.get("engine") == "esm2_knn":
        raise HTTPException(
            status_code=404,
            detail=f"Model {model_id!r} uses 5-fold 40% CD-HIT cross-validation rather than a single holdout split.")
    filename = model_id.replace("/", "_") + "_holdout.fasta"

    fasta_path = os.path.splitext(entry["path"])[0] + ".holdout.fasta"
    if os.path.exists(fasta_path):
        return FileResponse(fasta_path, filename=filename, media_type="text/x-fasta")

    try:
        fasta = holdout_fasta(model_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return Response(content=fasta, media_type="text/x-fasta",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@router.get("/databases")
def databases(request: Request) -> Any:
    """
    Backwards-compatible redirect to the merged Datasets & Integrated External Databases page.
    """
    return RedirectResponse(url="/datasets#external-dbs", status_code=303)


@router.get("/about", response_class=HTMLResponse)
def about(request: Request) -> Any:
    """
    The About page with platform background, mission, and institutional support.

    :param request: Incoming request.
    :returns: The rendered ``about`` template.
    """
    return templates.TemplateResponse(request, "about.html", {
        "active_tab": "about",
        "title": "About sAMPle",
        "sponsors": SPONSORS,
    })


@router.get("/docs", response_class=HTMLResponse)
@router.get("/api-docs", response_class=HTMLResponse)
def api_docs(request: Request) -> Any:
    """
    Interactive REST API documentation (Swagger UI) embedded in the dashboard.

    :param request: Incoming request.
    :returns: The rendered ``api_docs`` template.
    """
    return templates.TemplateResponse(request, "api_docs.html", {
        "active_tab": "api_docs",
        "title": "REST API Documentation",
        "openapi_url": "/api/v1/openapi.json",
        "swagger_standalone_url": "/api/v1/docs",
        "redoc_url": "/api/v1/redoc",
    })


@router.get("/api")
def api_redirect() -> Any:
    """Convenience redirect from /api to /docs."""
    return RedirectResponse(url="/docs", status_code=302)


@router.get("/explore", response_class=HTMLResponse)
@router.get("/analytics", response_class=HTMLResponse)
def analytics(request: Request) -> Any:
    """
    Interactive Explore workspace: UMAP peptide space (with user peptide overlay), exploratory
    distributions, and the Isolation Forest anomaly report.
    """
    anomaly_path = os.path.join(DATA_DIR, "sample_final_release", "anomaly_report.json")
    report = None
    if os.path.exists(anomaly_path):
        with open(anomaly_path, "r", encoding="utf-8") as fh:
            report = json.load(fh)

    eda_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "static", "img", "eda")
    figures = ("sequence_length_dist", "net_charge_dist", "residue_composition",
               "umap_morgan", "umap_esm2", "target_organism_dist")
    keys = ("length_dist", "charge_dist", "residue_composition", "umap_morgan", "umap_esm2",
           "target_organism_dist")

    from sample import umap_explorer

    umap_filters = umap_explorer.get_filter_options(db.default_db_path(), data_dir=DATA_DIR)

    return templates.TemplateResponse(request, "analytics.html", {
        "active_tab": "explore", "title": "Explore Peptide Space",
        "anomaly_report": report,
        "umap_filters": umap_filters,
        "eda_images": {key: os.path.exists(os.path.join(eda_dir, f"{name}.png"))
                       for key, name in zip(keys, figures)},
    })


@router.get("/analytics/umap/filters")
def analytics_umap_filters() -> JSONResponse:
    """Returns available filter options for the interactive UMAP explorer."""
    from sample import umap_explorer

    return JSONResponse(umap_explorer.get_filter_options(db.default_db_path(), data_dir=DATA_DIR))


@router.get("/analytics/umap/data")
def analytics_umap_data(
    color_by: str = "activity_group",
    activity_group: str = "",
    target_organism: str = "",
    activity_type: str = "",
    unit: str = "",
    value_scale: str = "potency",
    show_background: bool = True,
) -> JSONResponse:
    """
    Returns UMAP 2D coordinates and color values for the interactive Plotly.js scatter plot on
    ``/analytics``.
    """
    from sample import umap_explorer

    payload = umap_explorer.query_umap_data(
        db.default_db_path(),
        color_by=color_by,
        activity_group=activity_group,
        target_organism=target_organism,
        activity_type=activity_type,
        unit=unit,
        value_scale=value_scale,
        show_background=show_background,
        data_dir=DATA_DIR,
    )
    status_code = 200 if payload.get("available") else 404
    return JSONResponse(payload, status_code=status_code)


@router.get("/analytics/eda/data")
def analytics_eda_data() -> JSONResponse:
    """
    Returns interactive EDA & anomaly distribution data for the Plotly.js charts on ``/analytics``.
    """
    from sample import umap_explorer

    payload = umap_explorer.get_eda_data(db.default_db_path())
    status_code = 200 if payload.get("available") else 404
    return JSONResponse(payload, status_code=status_code)


@router.post("/explore/umap/project")
@router.post("/analytics/umap/project")
async def analytics_umap_project(request: Request) -> JSONResponse:
    """
    Projects 1..50 user-supplied peptides (pasted FASTA/plain sequences or uploaded FASTA/text file)
    onto the exact same 2D UMAP coordinate system as sAMPle's curated peptide corpus.
    """
    from sample import umap_explorer

    content_type = (request.headers.get("content-type") or "").lower()
    raw_sequences = ""
    if "application/json" in content_type:
        try:
            body = await request.json()
            raw_sequences = str((body or {}).get("sequences") or "")
        except Exception:
            return JSONResponse({"available": False, "detail": "Invalid JSON body."}, status_code=400)
    else:
        form = await request.form()
        raw_sequences = str(form.get("sequences") or "")
        upload = form.get("fasta_file")
        if upload is not None and hasattr(upload, "read"):
            file_bytes = await upload.read()
            if file_bytes:
                if len(file_bytes) > 512 * 1024:
                    return JSONResponse(
                        {"available": False, "detail": "Uploaded sequence file exceeds 512 KB limit."},
                        status_code=400,
                    )
                file_text = file_bytes.decode("utf-8", errors="ignore").strip()
                raw_sequences = (raw_sequences + "\n" + file_text).strip() if raw_sequences.strip() else file_text

    if not raw_sequences.strip():
        return JSONResponse(
            {"available": False, "detail": "Please paste peptide sequences or upload a FASTA/text file."},
            status_code=400,
        )

    try:
        payload = umap_explorer.project_peptides_to_umap(
            raw_sequences,
            db.default_db_path(),
            data_dir=DATA_DIR,
            max_peptides=50,
        )
    except ValueError as exc:
        return JSONResponse({"available": False, "detail": str(exc)}, status_code=400)
    except Exception as exc:
        logger.exception(f"UMAP user peptide projection error: {exc}")
        return JSONResponse({"available": False, "detail": f"Projection failed: {exc}"}, status_code=500)

    status_code = 200 if payload.get("available") else 400
    return JSONResponse(payload, status_code=status_code)


# ==========================================
# CONTRIBUTOR ACCOUNTS (REGISTER / LOGIN / LOGOUT / ACCOUNT)
# ==========================================

def _safe_next_url(raw: str, default: str = "/submit") -> str:
    candidate = (raw or "").strip()
    if candidate.startswith("/") and not candidate.startswith("//"):
        return candidate
    return default


@router.get("/register", response_class=HTMLResponse)
def register_page(request: Request) -> Any:
    """Renders the account registration form (requires email link activation)."""
    from sample import admin as admin_mod
    from sample import issues as issues_mod

    return templates.TemplateResponse(request, "register.html", {
        "active_tab": "account",
        "title": "Register Contributor Account",
        "min_password_length": admin_mod.MIN_PASSWORD_LENGTH,
        "turnstile_site_key": issues_mod.turnstile_site_key(),
        "turnstile_bypassed": issues_mod.turnstile_bypassed(),
        "registered": request.query_params.get("registered") or "",
        "activation_sent": request.query_params.get("activation_sent") == "1",
        "error": request.query_params.get("error") or "",
        "form_data": {},
    })


@router.post("/register", response_class=HTMLResponse)
async def register_post(request: Request) -> Any:
    """
    Validates Cloudflare Turnstile and creates a pending :class:`ContributorUser` account
    awaiting administrator approval.
    """
    from urllib.parse import quote_plus
    from sample import admin as admin_mod
    from sample import issues as issues_mod
    from sample import users as users_mod
    from sample.engine import session_scope

    form = await request.form()
    if str(form.get("website") or "").strip():
        return RedirectResponse(url="/register?registered=submitted", status_code=303)

    form_data = {
        "username": str(form.get("username") or "").strip(),
        "email": str(form.get("email") or "").strip(),
        "full_name": str(form.get("full_name") or "").strip(),
        "institution": str(form.get("institution") or "").strip(),
        "research_interest": str(form.get("research_interest") or "").strip(),
    }
    password = str(form.get("password") or "")
    confirm_password = str(form.get("confirm_password") or "")

    def _fail(msg: str, status_code: int = 400) -> Any:
        return templates.TemplateResponse(request, "register.html", {
            "active_tab": "account",
            "title": "Register Contributor Account",
            "min_password_length": admin_mod.MIN_PASSWORD_LENGTH,
            "turnstile_site_key": issues_mod.turnstile_site_key(),
            "turnstile_bypassed": issues_mod.turnstile_bypassed(),
            "registered": "",
            "error": msg,
            "form_data": form_data,
        }, status_code=status_code)

    turnstile_token = str(
        form.get("cf-turnstile-response") or form.get("turnstile_token") or ""
    ).strip()
    forwarded_for = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    remote_ip = forwarded_for or (request.client.host if request.client else None)
    try:
        issues_mod.verify_turnstile(turnstile_token, remote_ip=remote_ip)
    except issues_mod.IssueError as exc:
        return _fail(str(exc), status_code=400)

    if password != confirm_password:
        return _fail("Passwords do not match.", status_code=400)

    users_mod.ensure_contributor_schema()
    from sample import mailer

    activation_sent = False
    try:
        with session_scope() as session:
            user = users_mod.register_user(
                session,
                username=form_data["username"],
                password=password,
                full_name=form_data["full_name"],
                institution=form_data["institution"],
                email=form_data["email"],
                research_interest=form_data["research_interest"] or None,
            )
            created_username = user.username
            created_email = user.email
            created_full_name = user.full_name
            created_version = int(user.token_version or 1)

            if mailer.smtp_configured():
                act_token = users_mod.issue_activation_token(created_username, created_version)
                activation_url = (
                    f"{_public_base_url(request)}/activate?token={quote_plus(act_token)}"
                )
                mailer.send_account_activation_email(
                    to_email=created_email,
                    full_name=created_full_name,
                    username=created_username,
                    activation_url=activation_url,
                    expires_hours=users_mod.ACCOUNT_ACTIVATION_TTL_SECONDS // 3600,
                )
                activation_sent = True
    except users_mod.UserError as exc:
        return _fail(str(exc), status_code=400)
    except mailer.MailerError as exc:
        logger.error("Activation email delivery failed during registration: %s", exc)
        return _fail(
            "Could not send the account activation email right now. Please try again shortly.",
            status_code=502,
        )

    sent_qs = "&activation_sent=1" if activation_sent else ""
    return RedirectResponse(
        url=f"/register?registered={quote_plus(created_username)}{sent_qs}", status_code=303
    )


@router.get("/activate", response_class=HTMLResponse)
def activate_account_page(request: Request, token: str = "") -> Any:
    """Activates a newly registered user account from the link sent by email."""
    from urllib.parse import quote_plus
    from sample import issues as issues_mod
    from sample import mailer
    from sample import users as users_mod
    from sample.engine import session_scope

    clean_token = (token or "").strip()
    users_mod.ensure_contributor_schema()
    try:
        with session_scope() as session:
            user = users_mod.activate_user_by_token(session, clean_token)
            activated_username = user.username
    except users_mod.UserError as exc:
        return templates.TemplateResponse(request, "activate_account.html", {
            "active_tab": "account",
            "title": "Activate Account",
            "error": str(exc),
            "message": "",
            "smtp_ready": mailer.smtp_configured(),
            "turnstile_site_key": issues_mod.turnstile_site_key(),
            "turnstile_bypassed": issues_mod.turnstile_bypassed(),
        }, status_code=400)

    msg = f"Account '{activated_username}' activated! You can now sign in."
    return RedirectResponse(url=f"/login?message={quote_plus(msg)}", status_code=303)


@router.post("/resend-activation", response_class=HTMLResponse)
async def resend_activation_post(request: Request) -> Any:
    """Resends an account activation link to a pending unverified user (anti-enumeration)."""
    from urllib.parse import quote_plus
    from sample import issues as issues_mod
    from sample import mailer
    from sample import users as users_mod
    from sample.engine import session_scope

    form = await request.form()
    neutral_msg = (
        "If an unactivated account matches that email or username, a fresh activation link has "
        "been sent to its registered email address."
    )
    if str(form.get("website") or "").strip():
        return RedirectResponse(url=f"/login?message={quote_plus(neutral_msg)}", status_code=303)

    identifier = str(form.get("identifier") or "").strip().lower()
    if not identifier or not mailer.smtp_configured():
        return templates.TemplateResponse(request, "activate_account.html", {
            "active_tab": "account",
            "title": "Activate Account",
            "error": (
                "Please enter your registered email or username."
                if not identifier
                else "Email delivery is not configured on this server."
            ),
            "message": "",
            "smtp_ready": mailer.smtp_configured(),
            "turnstile_site_key": issues_mod.turnstile_site_key(),
            "turnstile_bypassed": issues_mod.turnstile_bypassed(),
        }, status_code=400 if not identifier else 503)

    turnstile_token = str(
        form.get("cf-turnstile-response") or form.get("turnstile_token") or ""
    ).strip()
    forwarded_for = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    remote_ip = forwarded_for or (request.client.host if request.client else None)
    try:
        issues_mod.verify_turnstile(turnstile_token, remote_ip=remote_ip)
    except issues_mod.IssueError as exc:
        return templates.TemplateResponse(request, "activate_account.html", {
            "active_tab": "account",
            "title": "Activate Account",
            "error": str(exc),
            "message": "",
            "smtp_ready": mailer.smtp_configured(),
            "turnstile_site_key": issues_mod.turnstile_site_key(),
            "turnstile_bypassed": issues_mod.turnstile_bypassed(),
        }, status_code=400)

    users_mod.ensure_contributor_schema()
    with session_scope() as session:
        user = (
            users_mod.get_user_by_email(session, identifier)
            if "@" in identifier
            else users_mod.get_user(session, identifier)
        )
        if user is not None and user.status == "pending" and not bool(getattr(user, "email_verified", 1)):
            act_token = users_mod.issue_activation_token(user.username, int(user.token_version or 1))
            activation_url = f"{_public_base_url(request)}/activate?token={quote_plus(act_token)}"
            try:
                mailer.send_account_activation_email(
                    to_email=user.email,
                    full_name=user.full_name,
                    username=user.username,
                    activation_url=activation_url,
                    expires_hours=users_mod.ACCOUNT_ACTIVATION_TTL_SECONDS // 3600,
                )
            except mailer.MailerError as exc:
                logger.error("Resend activation email failed for %r: %s", user.username, exc)

    return RedirectResponse(url=f"/login?message={quote_plus(neutral_msg)}", status_code=303)


@router.get("/login", response_class=HTMLResponse)
def contributor_login_page(request: Request, next: str = "/account") -> Any:
    """Renders the unified sign-in form for contributors and administrators."""
    from sample.api.common import current_contributor

    safe_next = _safe_next_url(next, default="/account")
    identity = current_contributor(request)
    if identity is not None:
        if identity.get("must_change_password"):
            return RedirectResponse(url="/account/change-password", status_code=303)
        return RedirectResponse(url=safe_next, status_code=303)
    return templates.TemplateResponse(request, "login.html", {
        "active_tab": "account",
        "title": "Sign In",
        "next_url": safe_next,
        "prefill_username": "",
        "error": request.query_params.get("error") or "",
        "message": request.query_params.get("message") or "",
    })


@router.post("/login")
async def contributor_login_post(request: Request) -> Any:
    """
    Unified sign-in endpoint authenticating both registered users (``ContributorUser``,
    including users granted ``role="admin"``) and legacy ``Admin`` accounts.
    Redirects immediately to ``/account/change-password`` when a One-Time Password reset is active.
    """
    from sample import admin as admin_mod
    from sample import users as users_mod
    from sample.engine import session_scope

    form = await request.form()
    username = str(form.get("username") or "").strip()
    password = str(form.get("password") or "")
    raw_next = str(form.get("next") or "").strip()
    safe_next = _safe_next_url(raw_next, default="/account")

    users_mod.ensure_contributor_schema()
    with session_scope() as session:
        user, err = users_mod.authenticate_user(session, username, password)
        if user is not None:
            token = users_mod.issue_user_token(user.username, int(user.token_version or 1))
            must_change = bool(getattr(user, "must_change_password", 0))
            cookie_name = users_mod.USER_SESSION_COOKIE
            cookie_ttl = users_mod.USER_SESSION_TTL_SECONDS
            clear_cookie = admin_mod.SESSION_COOKIE
            dest = "/account/change-password" if must_change else safe_next
        else:
            # If the user exists in contributor_users with a non-approved status (pending/rejected/
            # suspended), show that specific account-state message instead of falling through.
            existing_user = (
                users_mod.get_user_by_email(session, username)
                if "@" in username
                else users_mod.get_user(session, username)
            )
            adm = None
            if existing_user is None:
                adm = admin_mod.authenticate(session, username, password)

            if adm is None:
                return templates.TemplateResponse(request, "login.html", {
                    "active_tab": "account",
                    "title": "Sign In",
                    "next_url": safe_next,
                    "prefill_username": username,
                    "error": err or "Invalid username or password.",
                    "message": "",
                }, status_code=401)

            token = admin_mod.issue_token(adm.username, int(adm.token_version or 1))
            must_change = bool(getattr(adm, "must_change_password", 0))
            cookie_name = admin_mod.SESSION_COOKIE
            cookie_ttl = admin_mod.SESSION_TTL_SECONDS
            clear_cookie = users_mod.USER_SESSION_COOKIE
            default_admin_dest = "/admin" if not raw_next or raw_next == "/account" else safe_next
            dest = "/account/change-password" if must_change else default_admin_dest

    response = RedirectResponse(url=dest, status_code=303)
    response.set_cookie(
        key=cookie_name,
        value=token,
        max_age=cookie_ttl,
        httponly=True,
        samesite="lax",
        secure=(request.url.scheme == "https"),
        path="/",
    )
    response.delete_cookie(clear_cookie, path="/")
    return response


@router.post("/logout")
def contributor_logout() -> RedirectResponse:
    """Clears both contributor and administrator session cookies."""
    from sample import admin as admin_mod
    from sample import users as users_mod

    response = RedirectResponse(url="/", status_code=303)
    response.delete_cookie(users_mod.USER_SESSION_COOKIE, path="/")
    response.delete_cookie(admin_mod.SESSION_COOKIE, path="/")
    return response


def _public_base_url(request: Request) -> str:
    configured = (os.environ.get("SAMPLE_PUBLIC_URL") or "").strip().rstrip("/")
    if configured:
        return configured
    return str(request.base_url).rstrip("/")


@router.get("/forgot-password", response_class=HTMLResponse)
def forgot_password_page(request: Request) -> Any:
    """Renders the email password-recovery request form."""
    from sample import issues as issues_mod
    from sample import mailer

    return templates.TemplateResponse(request, "forgot_password.html", {
        "active_tab": "account",
        "title": "Password Recovery",
        "smtp_ready": mailer.smtp_configured(),
        "turnstile_site_key": issues_mod.turnstile_site_key(),
        "turnstile_bypassed": issues_mod.turnstile_bypassed(),
        "prefill_identifier": "",
        "error": request.query_params.get("error") or "",
        "message": request.query_params.get("message") or "",
    })


@router.post("/forgot-password", response_class=HTMLResponse)
async def forgot_password_post(request: Request) -> Any:
    """
    Validates Turnstile, generates a temporary One-Time Password (OTP) for a matching active
    account, and emails it via UFPel SMTP without revealing whether an account exists.
    Signing in with the OTP immediately forces the user to set a new personal password.
    """
    from urllib.parse import quote_plus
    from sample import issues as issues_mod
    from sample import mailer
    from sample import users as users_mod
    from sample.engine import session_scope

    form = await request.form()
    neutral_msg = (
        "If an active account matching that email or username exists, a One-Time Password has "
        "been sent to its registered email address. Sign in with it and you will be prompted to "
        "set a new password."
    )

    if str(form.get("website") or "").strip():
        return RedirectResponse(
            url=f"/forgot-password?message={quote_plus(neutral_msg)}", status_code=303
        )

    identifier = str(form.get("identifier") or "").strip()

    def _render_err(msg: str, status_code: int = 400) -> Any:
        return templates.TemplateResponse(request, "forgot_password.html", {
            "active_tab": "account",
            "title": "Password Recovery",
            "smtp_ready": mailer.smtp_configured(),
            "turnstile_site_key": issues_mod.turnstile_site_key(),
            "turnstile_bypassed": issues_mod.turnstile_bypassed(),
            "prefill_identifier": identifier,
            "error": msg,
            "message": "",
        }, status_code=status_code)

    if not identifier:
        return _render_err("Please enter your registered email address or username.")

    if not mailer.smtp_configured():
        return _render_err(
            "Email recovery is not configured on this server yet. Please contact an administrator.",
            status_code=503,
        )

    turnstile_token = str(
        form.get("cf-turnstile-response") or form.get("turnstile_token") or ""
    ).strip()
    forwarded_for = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    remote_ip = forwarded_for or (request.client.host if request.client else None)
    try:
        issues_mod.verify_turnstile(turnstile_token, remote_ip=remote_ip)
    except issues_mod.IssueError as exc:
        return _render_err(str(exc), status_code=400)

    users_mod.ensure_contributor_schema()
    login_url = f"{_public_base_url(request)}/login"

    # Establish that delivery is possible BEFORE opening the write transaction below. The OTP is
    # only useful if it reaches the mailbox, so the password must not be replaced when the mail
    # server is unreachable -- but proving that inside the transaction meant holding a SQLite
    # write lock across the entire SMTP conversation, and on an origin that cannot reach the
    # submission port that conversation blocks long enough for Cloudflare to time the request out
    # (and long enough to make every concurrent writer fail with "database is locked"). The
    # preflight costs one short, bounded timeout and touches no database state.
    try:
        mailer.smtp_preflight()
    except mailer.MailerError as exc:
        logger.error("Password recovery preflight failed: %s", exc)
        return _render_err(
            "Could not reach the mail server right now, so no password was changed. "
            "Please try again later or contact an administrator.",
            status_code=502,
        )

    try:
        # Still sent inside the transaction so a transient failure between the preflight and the
        # send rolls back the password change rather than locking the account out.
        with session_scope() as session:
            recovery = users_mod.recover_password_with_otp(session, identifier)
            if recovery is not None:
                mailer.send_password_recovery_otp_email(
                    to_email=recovery["email"],
                    full_name=recovery["full_name"],
                    username=recovery["username"],
                    otp=recovery["otp"],
                    login_url=login_url,
                )
    except mailer.MailerError as exc:
        logger.error("Password recovery OTP email failed: %s", exc)
        # Name the address only when the submitter typed it themselves. Echoing the address
        # behind a *username* would turn this form into an account-enumeration oracle, telling
        # an anonymous visitor both that the account exists and which mailbox it belongs to.
        if "@" in identifier:
            detail = f"Unable to send message to {identifier}."
        else:
            detail = "Unable to send a message to the address registered for that account."
        return _render_err(
            f"{detail} No password was changed. Please check the address is correct and "
            "reachable, then try again, or contact an administrator.",
            status_code=502,
        )
    except Exception:
        # Anything else -- a locked database, a schema fault, a template error -- previously
        # escaped as an unhandled 500. The password change is rolled back by session_scope; the
        # user gets an actionable page instead of an Internal Server Error, and the traceback is
        # logged rather than shown.
        logger.exception("Password recovery failed unexpectedly")
        return _render_err(
            "Password recovery is temporarily unavailable. No password was changed. "
            "Please try again later or contact an administrator.",
            status_code=503,
        )

    return RedirectResponse(
        url=f"/forgot-password?message={quote_plus(neutral_msg)}", status_code=303
    )


@router.get("/reset-password", response_class=HTMLResponse)
def reset_password_page(request: Request, token: str = "") -> Any:
    """Renders the set-new-password form for a valid, unused email recovery token."""
    from sample import admin as admin_mod
    from sample import users as users_mod
    from sample.engine import session_scope

    clean_token = (token or "").strip()
    users_mod.ensure_contributor_schema()
    account = None
    if clean_token:
        with session_scope() as session:
            account = users_mod.account_for_reset_token(session, clean_token)

    return templates.TemplateResponse(request, "reset_password.html", {
        "active_tab": "account",
        "title": "Reset Your Password",
        "token": clean_token,
        "token_valid": account is not None,
        "account": account,
        "min_password_length": admin_mod.MIN_PASSWORD_LENGTH,
        "error": "",
    }, status_code=200 if account is not None else 400)


@router.post("/reset-password")
async def reset_password_post(request: Request) -> Any:
    """Completes email password recovery, invalidating the link and all prior sessions."""
    from urllib.parse import quote_plus
    from sample import admin as admin_mod
    from sample import users as users_mod
    from sample.engine import session_scope

    form = await request.form()
    token = str(form.get("token") or "").strip()
    new_password = str(form.get("new_password") or "")
    confirm_password = str(form.get("confirm_password") or "")

    users_mod.ensure_contributor_schema()

    def _fail(msg: str, account: Optional[dict] = None, status_code: int = 400) -> Any:
        return templates.TemplateResponse(request, "reset_password.html", {
            "active_tab": "account",
            "title": "Reset Your Password",
            "token": token,
            "token_valid": account is not None,
            "account": account,
            "min_password_length": admin_mod.MIN_PASSWORD_LENGTH,
            "error": msg,
        }, status_code=status_code)

    with session_scope() as session:
        account = users_mod.account_for_reset_token(session, token)
        if account is None:
            return _fail("This password recovery link is invalid, expired, or has already been used.", None)
        if new_password != confirm_password:
            return _fail("New passwords do not match.", account)
        try:
            users_mod.complete_password_reset(session, token, new_password)
        except users_mod.UserError as exc:
            return _fail(str(exc), account)

    msg = "Your password has been reset successfully. You can now sign in."
    response = RedirectResponse(url=f"/login?message={quote_plus(msg)}", status_code=303)
    response.delete_cookie(users_mod.USER_SESSION_COOKIE, path="/")
    response.delete_cookie(admin_mod.SESSION_COOKIE, path="/")
    return response


@router.get("/account/change-password", response_class=HTMLResponse)
def account_change_password_page(request: Request) -> Any:
    """
    Renders the password-change form (also enforced automatically on first login after an
    administrator resets a user's password to a One-Time Password).
    """
    from sample import admin as admin_mod
    from sample.api.common import current_contributor

    identity = current_contributor(request)
    if identity is None:
        return RedirectResponse(url="/login?next=/account/change-password", status_code=303)

    return templates.TemplateResponse(request, "change_password.html", {
        "active_tab": "account",
        "title": "Change Password",
        "identity": identity,
        "forced_otp": bool(identity.get("must_change_password")),
        "min_password_length": admin_mod.MIN_PASSWORD_LENGTH,
        "error": request.query_params.get("error") or "",
        "message": request.query_params.get("message") or "",
    })


@router.post("/account/change-password")
async def account_change_password_post(request: Request) -> Any:
    """Updates the signed-in user's password and clears any mandatory OTP flag."""
    from sample import admin as admin_mod
    from sample import users as users_mod
    from sample.api.common import current_contributor
    from sample.engine import session_scope

    identity = current_contributor(request)
    if identity is None:
        return RedirectResponse(url="/login?next=/account/change-password", status_code=303)

    form = await request.form()
    current_password = str(form.get("current_password") or "")
    new_password = str(form.get("new_password") or "")
    confirm_password = str(form.get("confirm_password") or "")

    def _fail(msg: str) -> Any:
        return templates.TemplateResponse(request, "change_password.html", {
            "active_tab": "account",
            "title": "Change Password",
            "identity": identity,
            "forced_otp": bool(identity.get("must_change_password")),
            "min_password_length": admin_mod.MIN_PASSWORD_LENGTH,
            "error": msg,
            "message": "",
        }, status_code=400)

    if new_password != confirm_password:
        return _fail("New passwords do not match.")

    users_mod.ensure_contributor_schema()
    forced_otp = bool(identity.get("must_change_password"))
    try:
        with session_scope() as session:
            if identity["kind"] == "user":
                if forced_otp:
                    user = users_mod.set_user_password_after_otp(
                        session, identity["username"], new_password
                    )
                else:
                    user = users_mod.change_user_password(
                        session, identity["username"], current_password, new_password
                    )
                token = users_mod.issue_user_token(user.username, int(user.token_version or 1))
                cookie_name = users_mod.USER_SESSION_COOKIE
                cookie_ttl = users_mod.USER_SESSION_TTL_SECONDS
                dest = "/admin" if (user.role or "contributor") == "admin" else "/account"
            else:
                if forced_otp:
                    adm = admin_mod.get_admin(session, identity["username"])
                    if adm is None:
                        return _fail("Administrator account not found.")
                    if admin_mod.verify_password(new_password, adm.password_hash):
                        return _fail("Your new password must be different from your one-time password.")
                else:
                    if admin_mod.authenticate(session, identity["username"], current_password) is None:
                        return _fail("Your current password is incorrect.")
                    if new_password == current_password:
                        return _fail("Your new password must be different from your current / one-time password.")
                adm = admin_mod.set_password(session, identity["username"], new_password)
                token = admin_mod.issue_token(adm.username, int(adm.token_version or 1))
                cookie_name = admin_mod.SESSION_COOKIE
                cookie_ttl = admin_mod.SESSION_TTL_SECONDS
                dest = "/admin"
    except (users_mod.UserError, admin_mod.AdminError) as exc:
        return _fail(str(exc))

    response = RedirectResponse(url=f"{dest}?message=Password+updated+successfully.", status_code=303)
    response.set_cookie(
        key=cookie_name,
        value=token,
        max_age=cookie_ttl,
        httponly=True,
        samesite="lax",
        secure=(request.url.scheme == "https"),
        path="/",
    )
    return response


@router.get("/account", response_class=HTMLResponse)
def contributor_account_page(request: Request) -> Any:
    """Shows the signed-in contributor's profile, structured submissions, and PDF extraction jobs."""
    from sqlalchemy import select
    from sample import pdf_submissions as pdf_mod
    from sample import users as users_mod
    from sample.api.common import current_contributor
    from sample.engine import session_scope
    from sample.models import CommunitySubmission, PdfSubmissionJob

    contributor = current_contributor(request)
    if contributor is None:
        return RedirectResponse(url="/login?next=/account", status_code=303)

    users_mod.ensure_contributor_schema()
    with session_scope() as session:
        subs = [
            {
                "id": s.id,
                "submission_type": s.submission_type,
                "entry_id": s.entry_id,
                "sequence": s.sequence,
                "status": s.status,
                "created_at": s.created_at,
            }
            for s in session.scalars(
                select(CommunitySubmission)
                .where(CommunitySubmission.submitted_by == contributor["username"])
                .order_by(CommunitySubmission.id.desc())
                .limit(100)
            ).all()
        ]
        jobs = [
            pdf_mod.job_to_dict(j, include_private=False)
            for j in session.scalars(
                select(PdfSubmissionJob)
                .where(PdfSubmissionJob.submitted_by == contributor["username"])
                .order_by(PdfSubmissionJob.created_at.desc())
                .limit(100)
            ).all()
        ]

    return templates.TemplateResponse(request, "account.html", {
        "active_tab": "account",
        "title": "My Account",
        "contributor": contributor,
        "submissions": subs,
        "pdf_jobs": jobs,
    })


@router.get("/submit", response_class=HTMLResponse)
def submit_data_page(
    request: Request,
    type: str = "new_peptide",
    entry_id: str = "",
) -> Any:
    """
    Authenticated community submission page for proposing a new peptide, adding a new biological
    activity measurement, or uploading a research PDF. Requires an administrator-approved
    contributor login (or administrator sign-in).
    """
    from urllib.parse import quote_plus
    from sample import issues as issues_mod
    from sample.api.common import current_contributor

    sub_type = type if type in ("new_peptide", "new_activity", "upload_pdf") else "new_peptide"
    clean_entry = (entry_id or "").strip()
    existing_peptide = db.get_peptide(clean_entry) if clean_entry else None
    contributor = current_contributor(request)
    next_qs = f"/submit?type={quote_plus(sub_type)}"
    if clean_entry:
        next_qs += f"&entry_id={quote_plus(clean_entry)}"

    return templates.TemplateResponse(request, "submit.html", {
        "active_tab": "submit",
        "title": "Submit Peptide, Activity, or PDF",
        "submission_type": sub_type,
        "prefill_entry_id": clean_entry,
        "existing_peptide": existing_peptide,
        "contributor": contributor,
        "submit_next_url": next_qs,
        "turnstile_site_key": issues_mod.turnstile_site_key(),
        "turnstile_bypassed": issues_mod.turnstile_bypassed(),
        "submitted_id": request.query_params.get("submitted") or "",
        "error": request.query_params.get("error") or "",
    })


@router.post("/submit")
async def submit_data_post(request: Request) -> Any:
    """
    Accepts a community submission of a new peptide or new biological activity from an
    authenticated, administrator-approved contributor (or signed-in admin), verifying
    Cloudflare Turnstile before staging it in ``community_submissions`` for administrator review.
    """
    from urllib.parse import quote_plus
    from sample import issues as issues_mod
    from sample import submissions as sub_mod
    from sample import users as users_mod
    from sample.api.common import current_contributor
    from sample.engine import session_scope

    content_type = (request.headers.get("content-type") or "").lower()
    accept = (request.headers.get("accept") or "").lower()
    wants_json = (
        "application/json" in accept
        or "application/json" in content_type
        or request.headers.get("x-requested-with", "").lower() == "fetch"
    )

    contributor = current_contributor(request)
    if contributor is None:
        msg = "You must sign in with an administrator-approved contributor account to submit data."
        if wants_json:
            return JSONResponse({"detail": msg}, status_code=401)
        return RedirectResponse(url="/login?next=/submit", status_code=303)

    if "application/json" in content_type:
        try:
            payload = await request.json()
        except Exception:
            return JSONResponse({"detail": "Invalid JSON body."}, status_code=400)
        if not isinstance(payload, dict):
            return JSONResponse({"detail": "JSON body must be an object."}, status_code=400)
    else:
        form = await request.form()
        payload = {k: str(v) for k, v in form.items()}

    sub_type = str(payload.get("submission_type") or "new_peptide").strip().lower()
    entry_id = str(payload.get("entry_id") or "").strip()

    # Silent honeypot for form bots.
    if str(payload.get("website") or "").strip():
        if wants_json:
            return JSONResponse({"id": 0, "status": "pending", "message": "Submission received."})
        return RedirectResponse(url=f"/submit?type={sub_type}&submitted=1", status_code=303)

    # Enforce Cloudflare Turnstile.
    turnstile_token = str(
        payload.get("cf-turnstile-response") or payload.get("turnstile_token") or ""
    ).strip()
    forwarded_for = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    remote_ip = forwarded_for or (request.client.host if request.client else None)
    try:
        issues_mod.verify_turnstile(turnstile_token, remote_ip=remote_ip)
    except issues_mod.IssueError as exc:
        if wants_json:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        qs = f"type={quote_plus(sub_type)}&error={quote_plus(str(exc))}"
        if entry_id:
            qs += f"&entry_id={quote_plus(entry_id)}"
        return RedirectResponse(url=f"/submit?{qs}", status_code=303)

    users_mod.ensure_contributor_schema()
    try:
        with session_scope() as session:
            sub = sub_mod.create_submission(
                session,
                submission_type=sub_type,
                entry_id=entry_id or None,
                sequence=payload.get("sequence"),
                peptide_name=payload.get("peptide_name"),
                source_organism=payload.get("source_organism"),
                smiles=payload.get("smiles"),
                activity_group=payload.get("activity_group"),
                target_organism=payload.get("target_organism"),
                activity_type=payload.get("activity_type"),
                value=payload.get("value"),
                unit=payload.get("unit"),
                mechanism_of_action=payload.get("mechanism_of_action"),
                activities=payload.get("activities") if isinstance(payload.get("activities"), list) else None,
                activities_json=payload.get("activities_json") if isinstance(payload.get("activities_json"), str) else None,
                reference=str(payload.get("reference") or ""),
                doi=payload.get("doi"),
                pmid=payload.get("pmid"),
                submitter_name=str(payload.get("submitter_name") or ""),
                submitter_institution=str(payload.get("submitter_institution") or ""),
                submitter_email=payload.get("submitter_email") or contributor.get("email") or None,
                notes=payload.get("notes"),
                submitted_by=contributor["username"],
            )
            sub_id = sub.id
            status = sub.status
    except sub_mod.SubmissionError as exc:
        if wants_json:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        qs = f"type={quote_plus(sub_type)}&error={quote_plus(str(exc))}"
        if entry_id:
            qs += f"&entry_id={quote_plus(entry_id)}"
        return RedirectResponse(url=f"/submit?{qs}", status_code=303)

    msg = (
        f"Thank you — submission #{sub_id} has been queued for administrator review "
        f"before publication."
    )
    if wants_json:
        return JSONResponse(
            {"id": sub_id, "status": status, "submission_type": sub_type, "message": msg},
            status_code=201,
        )
    return RedirectResponse(url=f"/submit?type={sub_type}&submitted={sub_id}", status_code=303)


@router.post("/submit/pdf")
async def submit_pdf_post(request: Request) -> Any:
    """
    Accepts a PDF upload from an authenticated, administrator-approved contributor (or admin),
    verifies Cloudflare Turnstile, stores the PDF, queues the background extraction & refinement
    pipeline, and returns a shareable ``/submissions/job/{job_id}`` link.
    """
    from urllib.parse import quote_plus
    from sample import issues as issues_mod
    from sample import pdf_submissions as pdf_mod
    from sample import users as users_mod
    from sample.api.common import current_contributor
    from sample.engine import session_scope
    from sample.submissions import SubmissionError

    accept = (request.headers.get("accept") or "").lower()
    wants_json = (
        "application/json" in accept
        or request.headers.get("x-requested-with", "").lower() == "fetch"
    )

    contributor = current_contributor(request)
    if contributor is None:
        msg = "You must sign in with an administrator-approved contributor account to upload a PDF."
        if wants_json:
            return JSONResponse({"detail": msg}, status_code=401)
        return RedirectResponse(url="/login?next=/submit?type=upload_pdf", status_code=303)

    form = await request.form()
    if str(form.get("website") or "").strip():
        if wants_json:
            return JSONResponse({"job_id": "ignored", "status_url": "/submit"})
        return RedirectResponse(url="/submit?type=upload_pdf", status_code=303)

    turnstile_token = str(
        form.get("cf-turnstile-response") or form.get("turnstile_token") or ""
    ).strip()
    forwarded_for = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    remote_ip = forwarded_for or (request.client.host if request.client else None)
    try:
        issues_mod.verify_turnstile(turnstile_token, remote_ip=remote_ip)
    except issues_mod.IssueError as exc:
        if wants_json:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        return RedirectResponse(
            url=f"/submit?type=upload_pdf&error={quote_plus(str(exc))}", status_code=303
        )

    upload = form.get("pdf_file")
    if upload is None or not hasattr(upload, "read"):
        msg = "Please select a PDF file to upload."
        if wants_json:
            return JSONResponse({"detail": msg}, status_code=400)
        return RedirectResponse(url=f"/submit?type=upload_pdf&error={quote_plus(msg)}", status_code=303)

    pdf_bytes = await upload.read()
    filename = getattr(upload, "filename", "upload.pdf") or "upload.pdf"

    users_mod.ensure_contributor_schema()
    try:
        with session_scope() as session:
            job = pdf_mod.create_pdf_job(
                session,
                filename=filename,
                pdf_bytes=pdf_bytes,
                reference=str(form.get("reference") or ""),
                doi=str(form.get("doi") or "").strip() or None,
                pmid=str(form.get("pmid") or "").strip() or None,
                submitter_name=str(form.get("submitter_name") or ""),
                submitter_institution=str(form.get("submitter_institution") or ""),
                submitter_email=str(form.get("submitter_email") or contributor.get("email") or "") or None,
                notes=str(form.get("notes") or "") or None,
                submitted_by=contributor["username"],
                bypass_cache=str(form.get("bypass_cache") or "").strip().lower()
                in ("1", "true", "on", "yes"),
            )
            job_id = job.job_id
    except SubmissionError as exc:
        if wants_json:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        return RedirectResponse(
            url=f"/submit?type=upload_pdf&error={quote_plus(str(exc))}", status_code=303
        )

    if os.environ.get("SAMPLE_PDF_NO_BACKGROUND", "").lower() not in ("1", "true", "yes"):
        pdf_mod.launch_extraction_job(job_id)

    status_url = f"/submissions/job/{job_id}"
    if wants_json:
        return JSONResponse(
            {
                "job_id": job_id,
                "status_url": status_url,
                "message": f"PDF accepted — track extraction and review progress at {status_url}",
            },
            status_code=202,
        )
    return RedirectResponse(url=status_url, status_code=303)


@router.get("/submissions/reference-lookup")
def lookup_submission_reference(
    doi: str = "",
    pmid: str = "",
    q: str = "",
) -> JSONResponse:
    """
    Bidirectionally resolves a DOI <-> PMID pair (and bibliographic metadata) for submission
    and curation forms. Checks local bibliography & CrossRef cache, then NCBI E-utilities / CrossRef.
    """
    from sample.crossref import lookup_identifier_pair
    from sample.engine import session_scope

    offline = os.environ.get("SAMPLE_REFERENCE_LOOKUP_OFFLINE", "").strip().lower()
    allow_net = offline not in ("1", "true", "yes")
    with session_scope() as session:
        result = lookup_identifier_pair(
            doi=doi or None,
            pmid=pmid or None,
            query=q or None,
            allow_network=allow_net,
            timeout=5.0,
            session=session,
        )
    return JSONResponse(result)


@router.get("/submissions/job/{job_id}", response_class=HTMLResponse)
def submission_job_page(request: Request, job_id: str) -> Any:
    """
    Shareable job status page for a user-uploaded PDF submission. Displays live extraction &
    refinement stages, the administrator's response, assigned existing or new ``SAMPLE...``
    entries, and post-approval enrichment status (descriptors, 3D structure, domains & family).
    """
    from sqlalchemy import select
    from sample import pdf_submissions as pdf_mod
    from sample.engine import create_table, session_scope
    from sample.models import PdfSubmissionJob

    create_table(PdfSubmissionJob)
    with session_scope() as session:
        job = session.scalars(
            select(PdfSubmissionJob).where(PdfSubmissionJob.job_id == job_id)
        ).first()
        if job is None:
            raise HTTPException(status_code=404, detail=f"No submission job with id {job_id!r}.")
        job_data = pdf_mod.job_to_dict(job, include_private=False)

    return templates.TemplateResponse(request, "submission_job.html", {
        "active_tab": "submit",
        "title": f"Submission Job {job_id}",
        "job": job_data,
    })


@router.get("/submissions/job/{job_id}/status")
def submission_job_status(job_id: str) -> JSONResponse:
    """JSON polling endpoint for ``submission_job.html``."""
    from sqlalchemy import select
    from sample import pdf_submissions as pdf_mod
    from sample.engine import create_table, session_scope
    from sample.models import PdfSubmissionJob

    create_table(PdfSubmissionJob)
    with session_scope() as session:
        job = session.scalars(
            select(PdfSubmissionJob).where(PdfSubmissionJob.job_id == job_id)
        ).first()
        if job is None:
            raise HTTPException(status_code=404, detail=f"No submission job with id {job_id!r}.")
        return JSONResponse(pdf_mod.job_to_dict(job, include_private=False))


# ==========================================
# BACKGROUND PREDICTION JOBS
# ==========================================
# Paths are unchanged from the Flask implementation because models.html and prediction_job.html
# already reference them.

@router.post("/predict")
async def submit_prediction(request: Request) -> JSONResponse:
    """
    Accepts a prediction request and queues it.

    Takes a JSON body (``model_id`` plus ``peptides`` or ``sequences``) or the HTML form's
    ``model_id`` and ``peptides`` fields, so one endpoint serves the page and scripted callers.

    :param request: Incoming request, read as JSON or form depending on content type.
    :returns: 202 with the job id and the URLs to poll, or a 4xx/503 error object.
    """
    from sample import model_registry, prediction_store
    from sample.inference import MAX_PEPTIDES_PER_JOB, parse_peptide_input, validate_sequence
    from sample.tasks import broker_available, predict_peptides

    payload: dict = {}
    try:
        payload = await request.json()
    except Exception:
        form = await request.form()
        payload = {"model_id": form.get("model_id"), "sequences": form.get("peptides")}

    model_id = str(payload.get("model_id") or "").strip()

    raw_peptides = payload.get("peptides")
    if isinstance(raw_peptides, list):
        peptides = [
            {"peptide_name": str(p.get("peptide_name") or f"peptide_{i + 1}"),
             "sequence": str(p.get("sequence", ""))}
            if isinstance(p, dict) else
            {"peptide_name": f"peptide_{i + 1}", "sequence": str(p)}
            for i, p in enumerate(raw_peptides)
        ]
    else:
        peptides = parse_peptide_input(str(payload.get("sequences") or ""))

    if not model_id:
        return JSONResponse({"error": "No model selected."}, status_code=400)
    if model_registry.get_model_entry(model_id) is None:
        return JSONResponse({"error": f"Unknown model id {model_id!r}."}, status_code=404)
    if not peptides:
        return JSONResponse({"error": "No peptide sequences supplied."}, status_code=400)
    if len(peptides) > MAX_PEPTIDES_PER_JOB:
        return JSONResponse(
            {"error": f"{len(peptides)} sequences submitted; the limit is "
                      f"{MAX_PEPTIDES_PER_JOB} per job."}, status_code=400)

    # A submission where nothing is scorable is rejected outright; a partially valid one is
    # queued, and the task records per-row errors for the bad entries.
    if all(validate_sequence(p["sequence"]) for p in peptides):
        return JSONResponse(
            {"error": f"No usable sequences ({validate_sequence(peptides[0]['sequence'])})."},
            status_code=400)

    if not broker_available():
        return JSONResponse(
            {"error": "The prediction queue is unavailable. The Redis broker is not reachable, "
                      "so no job was created."}, status_code=503)

    job_id = str(uuid.uuid4())
    session_id = (request.cookies.get("sample_session_id") or
                  getattr(request.state, "session_id", None) or
                  payload.get("session_id"))
    prediction_store.init_db()
    prediction_store.create_job(
        job_id, model_id, len(peptides),
        meta={"submitted_from": request.client.host if request.client else "",
              "n_peptides": len(peptides),
              "peptides": peptides,
              "session_id": session_id},
        session_id=session_id)

    try:
        async_result = predict_peptides.delay(job_id, model_id, peptides)
        prediction_store.attach_task_id(job_id, async_result.id)
    except Exception as e:
        logger.exception("Failed to dispatch prediction task")
        prediction_store.mark_finished(job_id, prediction_store.STATUS_FAILURE,
                                       error=f"Could not queue the job: {e}")
        return JSONResponse({"error": f"Could not queue the job: {e}", "job_id": job_id},
                            status_code=503)

    logger.info(f"Queued prediction job {job_id}: {len(peptides)} peptide(s), model {model_id}")
    return JSONResponse({
        "job_id": job_id, "status": prediction_store.STATUS_PENDING,
        "n_peptides": len(peptides),
        "status_url": f"/predict/status/{job_id}", "result_url": f"/predict/{job_id}",
    }, status_code=202)


@router.get("/predict/status/{job_id}")
def prediction_status(job_id: str) -> Any:
    """
    Reports a job's state. Polled by the results page while the spinner shows.

    :param job_id: Job identifier.
    :returns: The job row plus a ``done`` flag.
    :raises HTTPException: 404 when the id is unknown.
    """
    from sample import prediction_store

    job = prediction_store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job id.")
    return {
        "job_id": job["job_id"], "status": job["status"], "model_id": job["model_id"],
        "n_peptides": job["n_peptides"], "n_completed": job["n_completed"],
        "error": job["error"],
        "done": job["status"] in prediction_store.TERMINAL_STATUSES,
    }


@router.get("/predict/{job_id}/json")
def prediction_results_json(job_id: str) -> Any:
    """
    :param job_id: Job identifier.
    :returns: The job row and its result rows.
    :raises HTTPException: 404 when the id is unknown.
    """
    from sample import prediction_store

    job = prediction_store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job id.")
    return {"job": job, "results": prediction_store.get_predictions(job_id)}


@router.get("/predict/{job_id}", response_class=HTMLResponse)
def prediction_results(request: Request, job_id: str) -> Any:
    """
    The results page for one job: spinner while it runs, table when it finishes.

    :param request: Incoming request.
    :param job_id: Job identifier.
    :returns: The rendered ``prediction_job`` template, with 404 status for an unknown id.
    """
    from sample import model_registry, prediction_store

    job = prediction_store.get_job(job_id)
    if job is None:
        return templates.TemplateResponse(request, "prediction_job.html", {
            "active_tab": "models", "title": "Prediction job",
            "job": None, "job_id": job_id, "results": [], "model": None,
        }, status_code=404)

    return templates.TemplateResponse(request, "prediction_job.html", {
        "active_tab": "models", "title": f"Prediction {job_id[:8]}",
        "job": job, "job_id": job_id,
        "model": model_registry.get_model_entry(job["model_id"]),
        "results": prediction_store.get_predictions(job_id),
    })


# ==========================================
# PEPTIDE ANNOTATION SUITE (1 OR MORE PEPTIDES)
# ==========================================

@router.get("/annotate", response_class=HTMLResponse)
def annotate_page(
    request: Request,
    SAMPLE_ID: str = "",
    sample_id: str = "",
) -> Any:
    """
    Interactive multi-peptide annotation page: physicochemical features, Pfam-A family search,
    sAMPle derived HMM profiles, and distance-weighted uncertainty-gated ESM-2 kNN prediction.
    """
    from sample.knn_predictor import load_validation_calibration

    calib = load_validation_calibration()
    return templates.TemplateResponse(request, "annotate.html", {
        "active_tab": "annotate",
        "title": "Peptide Annotation Suite",
        "validation_summary": calib.get("validation_protocol") if calib else None,
        "validation_report": calib or None,
        "prefill_sequence": _sequence_for_sample_id(SAMPLE_ID or sample_id),
    })


@router.post("/annotate/run")
async def annotate_run(request: Request) -> JSONResponse:
    """Runs multi-peptide annotation over plain-line or multi-FASTA sequences."""
    from sample.peptide_annotation import annotate_peptides

    try:
        payload = await request.json()
    except Exception:
        form = await request.form()
        payload = {
            "sequences": str(form.get("sequences") or ""),
            "include_pfam": str(form.get("include_pfam") or "true").lower() in ("1", "true", "yes", "on"),
            "include_sample_hmms": str(form.get("include_sample_hmms") or "true").lower() in ("1", "true", "yes", "on"),
            "include_knn": str(form.get("include_knn") or "true").lower() in ("1", "true", "yes", "on"),
        }

    raw_seqs = str(payload.get("sequences") or "").strip()
    if not raw_seqs:
        return JSONResponse({"detail": "Please enter one or more peptide sequences."}, status_code=400)

    try:
        result = annotate_peptides(
            raw_seqs,
            include_pfam=bool(payload.get("include_pfam", True)),
            include_sample_hmms=bool(payload.get("include_sample_hmms", True)),
            include_knn=bool(payload.get("include_knn", True)),
        )
    except ValueError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)
    except Exception as exc:
        logger.exception(f"Peptide annotation error: {exc}")
        return JSONResponse({"detail": f"Annotation failed: {exc}"}, status_code=500)

    return JSONResponse(result)


# ==========================================
# ADMET & PROTEOLYTIC STABILITY (sample-cleaver v3.0)
# ==========================================

@router.get("/admet", response_class=HTMLResponse)
def admet_page(
    request: Request,
    SAMPLE_ID: str = "",
    sample_id: str = "",
) -> Any:
    """
    Interactive ADMET & Proteolytic Stability page powered by sample-cleaver v3.0, following
    the same layout as /models (including local CLI installation & usage terminal card).
    """
    from sample.cleaver_admet import ENVIRONMENTS, MAX_ADMET_PEPTIDES, cleaver_available

    return templates.TemplateResponse(request, "admet.html", {
        "active_tab": "admet",
        "title": "ADMET & Proteolytic Stability (sample-cleaver)",
        "environments": ENVIRONMENTS,
        "max_peptides": MAX_ADMET_PEPTIDES,
        "cleaver_available": cleaver_available(),
        "prefill_sequence": _sequence_for_sample_id(SAMPLE_ID or sample_id),
    })


@router.post("/admet/run")
async def admet_run(request: Request) -> JSONResponse:
    """Runs sample-cleaver v3.0 half-life, cleavage, OECD AD, and ADMET prediction."""
    from sample.cleaver_admet import predict_admet_batch

    try:
        payload = await request.json()
    except Exception:
        form = await request.form()
        payload = {
            "sequences": str(form.get("sequences") or ""),
            "environment": str(form.get("environment") or "Human Plasma"),
        }

    raw_seqs = str(payload.get("sequences") or "").strip()
    if not raw_seqs:
        return JSONResponse({"detail": "Please enter one or more peptide sequences."}, status_code=400)

    try:
        result = predict_admet_batch(
            raw_seqs,
            primary_environment=str(payload.get("environment") or "Human Plasma"),
        )
    except ValueError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)
    except Exception as exc:
        logger.exception("ADMET prediction error: %s", exc)
        return JSONResponse({"detail": f"ADMET analysis failed: {exc}"}, status_code=500)

    return JSONResponse(result)


# ==========================================
# EXPRESSION WIZARD (NO COLABFOLD MODELING)
# ==========================================

@router.get("/express", response_class=HTMLResponse)
def express_page(
    request: Request,
    sequence: str = "",
    SAMPLE_ID: str = "",
    sample_id: str = "",
) -> Any:
    """
    Expression Wizard for synthetic-gene engineering, codon optimization, E. coli expression
    yield analysis (CAI + MPEPE), and 5'/whole-construct mRNA structure analysis (without
    ColabFold 3D modeling).
    """
    from sample.expression import (
        available_carriers,
        available_hosts,
        available_restriction_enzymes,
        available_stop_codons,
    )

    prefill = (sequence or "").strip() or _sequence_for_sample_id(SAMPLE_ID or sample_id)
    return templates.TemplateResponse(request, "express.html", {
        "active_tab": "express",
        "title": "Expression Wizard",
        "hosts": available_hosts(),
        "carriers": available_carriers(),
        "enzymes": available_restriction_enzymes(),
        "stop_codons": available_stop_codons(),
        "prefill_sequence": prefill,
    })

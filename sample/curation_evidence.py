"""
The source evidence behind one extracted record: its extraction JSON, and the place in the PDF
the claim was read from.

A reviewer cannot check a value against a paper they have not got in front of them. The pipeline
already keeps what is needed -- the extraction writes a ``context_sentence`` beside every
activity, and the PDF it was read from is still on disk -- so this module joins the two: it finds
that sentence in the PDF, renders the region around it as a PNG, and hands back the page number
so the full document can be opened at the right place.

The crop is a convenience, never the authority. When the sentence cannot be located (a scanned
PDF with no text layer, a sentence the extractor normalised past recognition, a file that has
since moved) the module says so and the reviewer still gets the extraction JSON and a link to the
whole document. Failing to find a crop must never block a review.
"""
import hashlib
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("sample.curation_evidence")

#: Where the acquisition step leaves the downloaded documents, by source.
PDF_ROOTS: Dict[str, str] = {
    "literature": os.path.join("data", "literature_data"),
    "patent": os.path.join("data", "patent_data"),
}

#: Extraction JSON, preferring the revised set the way the Extractions viewer does.
JSON_ROOTS: Dict[str, Tuple[str, str]] = {
    "literature": (os.path.join("data", "literature_data_json_revised"),
                   os.path.join("data", "literature_data_json")),
    "patent": (os.path.join("data", "patent_data_json_revised"),
               os.path.join("data", "patent_data_json")),
}

#: Rendered crops are cached here. Rendering a page costs ~100 ms and a reviewer revisits the
#: same record while editing several of its fields.
CACHE_DIR = os.path.join("data", "curation_cache")

#: Points of padding around the matched text, so the crop carries the sentence in its context
#: rather than as a floating strip.
CROP_PADDING = 28.0

#: Render scale. 2x keeps small type legible without producing a megabyte per crop.
CROP_SCALE = 2.0


def _doc_id_safe(doc_id: str) -> bool:
    """
    :returns: Whether `doc_id` is a plain identifier. Document ids reach the filesystem, so
        anything with a separator in it is refused rather than normalised.
    """
    return bool(re.fullmatch(r"[A-Za-z0-9._-]{1,128}", doc_id or ""))


def pdf_path(kind: str, source: str, doc_id: str) -> Optional[str]:
    """
    :param kind: ``"literature"`` or ``"patent"``.
    :param source: Sub-directory the acquisition step wrote into, e.g. ``"pubmed"``.
    :param doc_id: Document identifier.
    :returns: Path to the PDF, or ``None`` when it is not on disk.
    """
    if not _doc_id_safe(doc_id) or not _doc_id_safe(source):
        return None
    root = PDF_ROOTS.get(kind)
    if not root:
        return None
    candidate = os.path.join(root, source, f"{doc_id}.pdf")
    return candidate if os.path.exists(candidate) else None


def extraction_path(kind: str, source: str, doc_id: str) -> Optional[str]:
    """
    :returns: Path to the extraction JSON, preferring the revised tree, or ``None``.
    """
    if not _doc_id_safe(doc_id) or not _doc_id_safe(source):
        return None
    for root in JSON_ROOTS.get(kind, ()):
        candidate = os.path.join(root, source, f"{doc_id}.json")
        if os.path.exists(candidate):
            return candidate
    return None


def extraction(kind: str, source: str, doc_id: str) -> Optional[Dict[str, Any]]:
    """
    The extraction JSON for one document.

    :returns: The parsed document, or ``None`` when it is absent or unreadable. A malformed file
        is logged and treated as absent: a reviewer losing one evidence panel is better than the
        page failing.
    """
    path = extraction_path(kind, source, doc_id)
    if path is None:
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        logger.info("Unreadable extraction %s: %s", path, error)
        return None


def extracted_peptide(kind: str, source: str, doc_id: str,
                      sequence: str) -> Optional[Dict[str, Any]]:
    """
    The record for one peptide within a document's extraction.

    :param sequence: Sequence to match, compared case-insensitively.
    :returns: The peptide's extraction record, or ``None`` when the document does not hold it.
    """
    document = extraction(kind, source, doc_id)
    if not document:
        return None
    wanted = (sequence or "").strip().upper()
    for peptide in document.get("peptides", []) or []:
        if str(peptide.get("peptide_sequence", "")).strip().upper() == wanted:
            return peptide
    return None


def _normalise(text: str) -> str:
    """:returns: `text` with whitespace collapsed, for matching against PDF text."""
    return re.sub(r"\s+", " ", (text or "").replace("­", "")).strip()


def _search_variants(sentence: str) -> List[str]:
    """
    Progressively less specific needles to look for, most specific first.

    An extraction's ``context_sentence`` is rebuilt from a text layer that has been through
    layout reconstruction, so it rarely matches the PDF byte for byte: spacing around units
    differs ("64µg/mL" against "64 µg/mL"), the micro sign appears as either U+00B5 or U+03BC,
    and clauses are broken across columns. Searching for the whole sentence therefore misses
    more often than it hits, so this falls back to clauses and then to word runs, which are
    specific enough to locate a region while surviving all three differences.

    :param sentence: The sentence to look for.
    :returns: Candidate strings, most specific first, de-duplicated and capped.
    """
    full = _normalise(sentence)
    if not full:
        return []

    variants = [full]
    # Both spellings of the micro sign, and the spacing variant around a unit.
    for a, b in (("\u00b5", "\u03bc"), ("\u03bc", "\u00b5")):
        if a in full:
            variants.append(full.replace(a, b))
    spaced = re.sub(r"(\d)\s*([\u00b5\u03bcmnkgM]+/?[a-zA-Z]*)", r"\1 \2", full)
    if spaced != full:
        variants.append(spaced)

    # Clauses, longest first.
    for piece in sorted(re.split(r"[;,()\u2013\u2014]|\. ", full), key=len, reverse=True):
        piece = piece.strip()
        if len(piece) >= 12:
            variants.append(piece)

    # Word runs, longest first. A run of four or five words is distinctive enough to place a
    # region and short enough to sit on one line, which is what makes it survive a column break.
    words = [w for w in re.split(r"\s+", full) if w]
    for size in (6, 5, 4, 3):
        if len(words) < size:
            continue
        for start in range(0, len(words) - size + 1):
            run = " ".join(words[start:start + size])
            if len(run) >= 12:
                variants.append(run)

    seen, out = set(), []
    for candidate in variants:
        if candidate and candidate not in seen:
            seen.add(candidate)
            out.append(candidate)
    return out[:40]


def locate(pdf: str, sentence: str) -> Optional[Dict[str, Any]]:
    """
    Finds where a sentence appears in a PDF.

    :param pdf: Path to the document.
    :param sentence: Text to look for, typically an activity's ``context_sentence``.
    :returns: ``{"page": int, "rect": (x0, y0, x1, y1), "matched": str}`` for the first hit, or
        ``None``. A PDF with no text layer yields ``None`` rather than raising, which is the
        normal outcome for the scanned documents in this corpus.
    """
    try:
        import fitz
    except ImportError:
        logger.info("PyMuPDF unavailable; evidence crops are disabled.")
        return None

    variants = _search_variants(sentence)
    if not variants:
        return None
    try:
        with fitz.open(pdf) as document:
            for needle in variants:
                for number, page in enumerate(document):
                    try:
                        hits = page.search_for(needle, quads=False)
                    except Exception:
                        continue
                    if not hits:
                        continue
                    box = hits[0]
                    for extra in hits[1:]:
                        box |= extra          # union, so a wrapped line is covered whole
                    return {"page": number, "rect": (box.x0, box.y0, box.x1, box.y1),
                            "matched": needle}
    except Exception as error:
        logger.info("Could not search %s: %s", pdf, error)
    return None


def crop(pdf: str, sentence: str, cache_dir: str = CACHE_DIR) -> Optional[Dict[str, Any]]:
    """
    Renders the region of a PDF around a sentence as a PNG.

    :param pdf: Path to the document.
    :param sentence: Text to centre the crop on.
    :param cache_dir: Where rendered crops are kept.
    :returns: ``{"png": path, "page": int, "matched": str}``, or ``None`` when the sentence could
        not be located or the page could not be rendered.
    """
    found = locate(pdf, sentence)
    if found is None:
        return None

    key = hashlib.sha256(
        f"{os.path.abspath(pdf)}|{found['page']}|{found['matched']}".encode("utf-8")).hexdigest()
    os.makedirs(cache_dir, exist_ok=True)
    png = os.path.join(cache_dir, f"{key}.png")
    if os.path.exists(png):
        return {"png": png, "page": found["page"], "matched": found["matched"]}

    try:
        import fitz

        with fitz.open(pdf) as document:
            page = document[found["page"]]
            x0, y0, x1, y1 = found["rect"]
            # Padded to the page bounds: a match near an edge must not produce a clip rectangle
            # that falls outside the page, which renders empty.
            bounds = page.rect
            clip = fitz.Rect(max(bounds.x0, x0 - CROP_PADDING),
                             max(bounds.y0, y0 - CROP_PADDING),
                             min(bounds.x1, x1 + CROP_PADDING),
                             min(bounds.y1, y1 + CROP_PADDING))
            pixmap = page.get_pixmap(clip=clip, matrix=fitz.Matrix(CROP_SCALE, CROP_SCALE))
            pixmap.save(png)
    except Exception as error:
        logger.info("Could not render %s page %s: %s", pdf, found["page"], error)
        return None
    return {"png": png, "page": found["page"], "matched": found["matched"]}


def evidence_for(kind: str, source: str, doc_id: str, sequence: str,
                 sentence: str = "") -> Dict[str, Any]:
    """
    Everything the review page shows for one claim: the extraction, the PDF, and a crop.

    :param kind: ``"literature"`` or ``"patent"``.
    :param source: Document sub-directory, e.g. ``"pubmed"``.
    :param doc_id: Document identifier.
    :param sequence: Peptide sequence, used to pick its record out of the extraction.
    :param sentence: Text to crop around; the peptide's own first context sentence when omitted.
    :returns: ``{"pdf", "pdf_exists", "extraction", "peptide", "crop", "sentence", "reason"}``.
        ``reason`` says why there is no crop, so the page can explain itself instead of showing
        an empty frame.
    """
    pdf = pdf_path(kind, source, doc_id)
    peptide = extracted_peptide(kind, source, doc_id, sequence)

    if not sentence and peptide:
        for activity in peptide.get("biological_activities", []) or []:
            if activity.get("context_sentence"):
                sentence = str(activity["context_sentence"])
                break
    if not sentence and peptide:
        sentence = str(peptide.get("context", ""))[:300]

    result: Dict[str, Any] = {
        "pdf": pdf, "pdf_exists": pdf is not None,
        "extraction": extraction(kind, source, doc_id),
        "peptide": peptide, "crop": None, "sentence": sentence, "reason": "",
    }
    if pdf is None:
        result["reason"] = "The source PDF is not in this checkout."
    elif not sentence:
        result["reason"] = "The extraction recorded no context sentence for this peptide."
    else:
        rendered = crop(pdf, sentence)
        if rendered is None:
            result["reason"] = ("The sentence could not be located in the PDF -- usually a "
                                "scanned document with no text layer. Open the PDF to check.")
        else:
            result["crop"] = rendered
    return result

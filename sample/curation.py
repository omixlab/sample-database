"""
Select a manual-curation sample: papers with extracted peptide data, one directory each.

**Why this exists.** Every quality signal this pipeline has is either self-referential (the strict
contract in :mod:`sample.strict_schema` judging the extractor's own output) or synthetic
(:mod:`sample.validation_extras`' error injection, which measures whether a corruption is *caught*,
not whether an uncorrupted record is *right*). Neither answers the question that decides whether the
released database is trustworthy: for a real paper, did the extractor find what a human reading that
paper would find, and is what it found actually correct?

Answering that needs a bounded set of real papers, each packaged with the primary text and the
extraction side by side. This module builds that package, and nothing else -- it renders no verdict.
The judging is deliberately somewhere else (a human, or the Gemini script that ships alongside the
output), because a pipeline that grades its own homework is exactly the failure this is meant to
detect.

**What a curation set looks like.** Two corpora are sampled independently -- literature papers and
patents -- because they are extracted from very different prose and fail in different ways (a patent
enumerates dozens of speculative sequence variants it never tests; a paper reports a handful it did).
Reviewing only one would leave the other's error modes unmeasured::

    papers/<internal_id>/
        metadata.json     identity (PMID, DOI, title, link) + extraction summary
        extraction.json   exactly what the pipeline extracted for this document
        paper.txt         the primary text the extraction was run against
    patents/<patent_id>/
        metadata.json     identity (patent number, title, assignee, dates, link) + summary
        extraction.json   as above
        paper.txt         as above

plus a top-level ``manifest.json`` recording the selection parameters and every chosen document, so
a later run can be compared against this one rather than guessed at.

**The sample is stratified, not the first 300 rows.** Papers are bucketed by how much the extractor
claimed (how many peptides, and whether any activity carries a real measured value) and drawn evenly
across those buckets. Taking the head of the directory listing would over-represent whatever the
extractor found easy, which is the opposite of what a review set is for -- the hard cases are the
informative ones. Selection is seeded, so the same corpus and seed reproduce the same set.
"""
import json
import logging
import math
import os
import random
import shutil
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("sample.curation")

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

#: Where the curation set is written. The Gemini evaluation script lives in this directory too (it
#: is committed; the papers themselves are generated data), which is why the papers go in a
#: ``papers/`` subdirectory rather than directly here -- so a rebuild never has to consider deleting
#: anything but its own output.
CURATION_DIR: str = os.path.join(DATA_DIR, "manual_curation")
PAPERS_DIRNAME: str = "papers"

#: How many papers to select by default. Large enough that a per-field accuracy estimate has a
#: usable confidence interval (a 300-paper sample bounds a proportion to roughly +/-6 points at 95%
#: confidence), small enough to actually be reviewed by a person.
DEFAULT_SAMPLE_SIZE: int = 300

#: Per-corpus defaults, which are NOT equal and should not be. The literature corpus is the one
#: the release mostly rests on and has the documents to support a larger sample; the patent corpus
#: is bounded by how few patents carry extracted peptides at all (measured: 44 with peptides, of
#: which 26 are referenced by a released peptide). Asking for 200 patents therefore asks for mostly
#: negatives by necessity, not by choice -- see :data:`DEFAULT_POSITIVE_FRACTION`.
DEFAULT_SAMPLE_SIZES: Dict[str, int] = {"papers": 800, "patents": 200}

#: Target share of each corpus that should be documents the extractor DID find peptides in. The
#: remainder are documents it found nothing in.
#:
#: Both halves are needed, and they answer different questions. A positive shows whether what was
#: extracted is *correct* (precision, field accuracy). A negative -- a document the pipeline
#: reported nothing for -- is the only way to see what it *missed entirely*, which no amount of
#: reviewing successful extractions can reveal. A set of positives alone measures the pipeline
#: only where it already succeeded.
#:
#: Capped by availability rather than enforced: when a corpus has fewer positives than its share
#: (patents), the shortfall goes to negatives and the realised split is recorded in the manifest
#: instead of being silently padded or the request silently under-filled.
DEFAULT_POSITIVE_FRACTION: float = 0.5

#: Stratum label for a document with no extracted peptides. Kept deliberately distinct from the
#: four positive strata so a negative can never be counted as a positive in ``by_stratum``, and so
#: the round-robin cannot starve the negative half.
NEGATIVE_STRATUM: str = "no_peptide_found"

#: The release database, and the column per corpus that records which documents a released peptide
#: was drawn from (``pubmed:<id>.json | scopus:<id>.json`` for literature,
#: ``google_patents:<id>.json`` for patents -- the internal document id IS the join key, so no
#: DOI/PMID resolution is involved). Used to restrict POSITIVES to documents that actually
#: contributed a peptide to the shipped release, which is the population a reader of the release
#: cares about; a peptide-bearing extraction that never reached the database is not evidence about
#: the release. Negatives are never filtered this way -- a document with no peptides cannot, by
#: construction, be referenced by one.
RELEASE_DB: str = "sample.db"
DB_REFERENCE_COLUMNS: Dict[str, str] = {"papers": "LITERATURE", "patents": "PATENT"}

#: The two corpora sampled, each with its own extraction directories (most-advanced first: the
#: *repaired* set is what step 17 actually merges into the release, so it is the honest thing to
#: review) and the directory its primary text lives in. Patents are kept separate from papers rather
#: than pooled: their extraction failure modes differ, and a pooled sample would let the larger
#: corpus hide the smaller one's errors.
CORPORA: Dict[str, Dict[str, Any]] = {
    "papers": {
        "extraction_dirs": ("literature_data_json_repaired", "literature_data_json_revised",
                            "literature_data_json"),
        "text_dirs": {"pubmed": "literature_data_text/pubmed",
                      "scopus": "literature_data_text/scopus"},
        "metadata_tables": ("literature_data/pubmed_downloaded.csv",
                            "literature_data/scopus_downloaded.csv"),
    },
    "patents": {
        "extraction_dirs": ("patent_data_json_repaired", "patent_data_json_revised",
                            "patent_data_json"),
        "text_dirs": {"google_patents": "patent_data_text/google_patents"},
        "metadata_tables": ("patent_data/google_patents.csv",),
    },
}

#: Kept for callers that still name the literature directories directly.
EXTRACTION_DIRS: Tuple[str, ...] = CORPORA["papers"]["extraction_dirs"]
TEXT_DIRS: Dict[str, str] = CORPORA["papers"]["text_dirs"]


def _normalise_document_id(value: str, corpus: str = "papers") -> str:
    """
    :param value: An identifier from a metadata table.
    :param corpus: A key of :data:`CORPORA`.
    :returns: The identifier in the form the extraction/text filenames use.

    Dash handling is corpus-specific and must stay that way: Google Patents writes
    ``CN-111892646-B`` in its CSV but names the file ``CN111892646B``, so patent ids lose their
    dashes -- while a literature ``internal_id`` is a UUID whose dashes are part of the filename.
    Stripping dashes from both (an earlier version of this function did) silently matched zero
    papers to their metadata, which showed up as every paper having an empty ``bibliographic``.
    """
    text = str(value or "").strip()
    return text.replace("-", "") if corpus == "patents" else text


def _load_document_metadata(corpus: str, data_dir: str = DATA_DIR) -> Dict[str, Dict[str, str]]:
    """
    Reads bibliographic metadata for one corpus, keyed by the id its files are named with.

    :param corpus: A key of :data:`CORPORA`.
    :param data_dir: The project data directory.
    :returns: ``{document_id: {field: value}}``. Empty when the tables do not exist -- the set is
        then built without bibliographic detail rather than failing, since the extraction and the
        text are what the review actually needs.
    """
    import pandas as pd

    metadata: Dict[str, Dict[str, str]] = {}
    for relative in CORPORA[corpus]["metadata_tables"]:
        path = os.path.join(data_dir, relative)
        if not os.path.exists(path):
            continue
        try:
            # Google Patents' export puts its search URL on line 1 and the real header on line 2;
            # literature tables have their header on line 1. Detected rather than hardcoded per
            # file, so a re-export that drops the banner still parses.
            with open(path, encoding="utf-8", errors="ignore") as handle:
                first = handle.readline()
            skiprows = 1 if first.lower().startswith("search url") else 0
            frame = pd.read_csv(path, dtype=str, low_memory=False, skiprows=skiprows)
        except Exception as e:  # noqa: BLE001 -- a missing/unreadable table must not sink selection
            logger.warning("Could not read %s: %s", path, e)
            continue

        columns = {c.lower().strip(): c for c in frame.columns}
        id_column = columns.get("internal_id") or columns.get("id")
        if id_column is None:
            logger.warning("%s has no internal_id/id column; skipping.", path)
            continue
        for _, row in frame.iterrows():
            document_id = _normalise_document_id(row.get(id_column), corpus=corpus)
            if not document_id:
                continue
            record = {}
            for column in frame.columns:
                value = row.get(column)
                if value is None or str(value).strip().lower() in ("", "nan"):
                    continue
                record[str(column).strip()] = str(value).strip()
            metadata[document_id] = record
    return metadata


#: Kept as the literature-only alias the earlier API exposed.
def _load_paper_metadata(data_dir: str = DATA_DIR) -> Dict[str, Dict[str, str]]:
    """:returns: :func:`_load_document_metadata` for the ``papers`` corpus."""
    return _load_document_metadata("papers", data_dir)


def _extraction_root(data_dir: str = DATA_DIR, corpus: str = "papers") -> Optional[str]:
    """
    :param data_dir: The project data directory.
    :param corpus: A key of :data:`CORPORA`.
    :returns: The most advanced extraction directory that exists for `corpus`, or ``None``. The
        repaired set is preferred, because that is what the release is built from and therefore
        what a review should judge.
    """
    from sample.config import iter_extraction_files

    for name in CORPORA[corpus]["extraction_dirs"]:
        path = os.path.join(data_dir, name)
        if os.path.isdir(path) and iter_extraction_files(path):
            return path
    return None


def summarise_extraction(document: Dict[str, Any]) -> Dict[str, Any]:
    """
    Describes what the extractor claimed for one document.

    This drives the stratification, and is also written into each paper's ``metadata.json`` so a
    reviewer sees the shape of the claim before reading the detail.

    :param document: A parsed extraction JSON. Both shapes this pipeline produces are accepted --
        the raw stage writes ``{"metadata": ..., "peptides": [...]}`` while the repaired stage
        writes a bare list of peptide records.
    :returns: ``{peptide_count, activity_count, measured_activity_count, with_sequence,
        with_name_only}``.
    """
    peptides = document if isinstance(document, list) else (document.get("peptides") or [])
    peptides = [p for p in peptides if isinstance(p, dict)]
    activities = [a for p in peptides for a in (p.get("biological_activities") or [])]
    measured = [a for a in activities if a.get("value_lower") is not None]
    return {
        "peptide_count": len(peptides),
        "activity_count": len(activities),
        "measured_activity_count": len(measured),
        "with_sequence": sum(1 for p in peptides if (p.get("peptide_sequence") or "").strip()),
        "with_name_only": sum(1 for p in peptides
                              if not (p.get("peptide_sequence") or "").strip()
                              and (p.get("peptide_name") or "").strip()),
    }


def _stratum(summary: Dict[str, Any]) -> str:
    """
    Buckets a paper by how much the extractor claimed about it.

    The buckets exist so the review set is not dominated by whichever case is most common (papers
    with a single named peptide and no number). A reviewer learns most from the dense papers and
    from the ones where a sequence was found but no activity was, so those are guaranteed their own
    share rather than left to chance.

    :param summary: :func:`summarise_extraction`'s output.
    :returns: A bucket label.
    """
    if summary["measured_activity_count"] >= 5:
        return "many_measured"
    if summary["measured_activity_count"] >= 1:
        return "some_measured"
    if summary["with_sequence"] >= 1:
        return "sequence_no_measurement"
    return "name_only"


def _db_referenced_document_ids(corpus: str, data_dir: str = DATA_DIR) -> Optional[set]:
    """
    Reads the document ids that released peptides were actually drawn from.

    :param corpus: A key of :data:`CORPORA`.
    :param data_dir: The project data directory; the release database is ``sample.db`` inside it.
    :returns: The set of internal document ids referenced by at least one peptide in the release,
        or ``None`` when the database (or its reference column) is not there at all. ``None`` means
        "no filter available" and is deliberately distinct from an empty set, which would mean
        "the release references nothing" and should select nothing -- conflating the two would let
        a missing database silently widen the sample instead of narrowing it.
    """
    column = DB_REFERENCE_COLUMNS.get(corpus)
    db_path = os.path.join(data_dir, RELEASE_DB)
    if column is None or not os.path.exists(db_path):
        logger.warning(
            "No release database at %s (or no reference column for %s); positives will NOT be "
            "restricted to documents referenced by released peptides. The sample then audits "
            "extractions that may never have reached the release.", db_path, corpus)
        return None

    import sqlite3

    ids: set = set()
    try:
        connection = sqlite3.connect(db_path)
        try:
            rows = connection.execute(
                f"SELECT {column} FROM peptides "
                f"WHERE {column} IS NOT NULL AND TRIM({column}) <> ''")
            for (value,) in rows:
                # One peptide can cite several documents, pipe-separated, each as
                # "<source>:<document_id>.json".
                for token in str(value).split("|"):
                    token = token.strip()
                    if not token:
                        continue
                    if ":" in token:
                        token = token.split(":", 1)[1]
                    ids.add(os.path.splitext(token)[0])
        finally:
            connection.close()
    except Exception as e:  # noqa: BLE001 -- an unreadable database must not sink selection
        logger.warning("Could not read %s from %s (%s); positives will not be restricted.",
                       column, db_path, e)
        return None
    logger.info("%s: %d distinct document id(s) referenced by released peptides.", corpus, len(ids))
    return ids


def select_papers(sample_size: int = DEFAULT_SAMPLE_SIZE, data_dir: str = DATA_DIR,
                  seed: int = 20260817, corpus: str = "papers",
                  positive_fraction: float = 1.0,
                  db_referenced_only: bool = False) -> List[Dict[str, Any]]:
    """
    Chooses the documents for the curation set, stratified and seeded.

    Two populations, mixed according to `positive_fraction`:

    * **positives** -- documents the extractor found at least one peptide in. These show whether
      what was extracted is *correct*.
    * **negatives** -- documents it found nothing in, bucketed under :data:`NEGATIVE_STRATUM`.
      These are the only way to see what the pipeline *missed entirely*; reviewing successful
      extractions cannot reveal a document it silently passed over.

    :param sample_size: How many documents to select in total.
    :param data_dir: The project data directory.
    :param seed: Selection seed, so a rerun reproduces the same set.
    :param corpus: Which corpus to draw from; a key of :data:`CORPORA`.
    :param positive_fraction: Share of `sample_size` to fill with positives, rounded UP so a very
        small request still gets one. Defaults to 1.0 -- positives only, this function's
        long-standing behaviour, in which case no negative is ever added. Below 1.0, a shortfall in
        either pool is absorbed by the other (the patent corpus is short on positives; a small
        corpus can be short on negatives), so the caller gets `sample_size` documents whenever the
        corpus holds that many at all.
    :param db_referenced_only: Restrict POSITIVES to documents a released peptide was drawn from
        (:func:`_db_referenced_document_ids`). Negatives are never restricted this way -- a
        document with no peptides cannot be referenced by one. Degrades to unrestricted, with a
        warning, when the release database is absent.
    :returns: ``[{internal_id, source, path, summary, stratum, is_negative}]``, at most
        `sample_size` long.
    :raises FileNotFoundError: When no extraction output exists to select from.
    """
    root = _extraction_root(data_dir, corpus=corpus)
    if root is None:
        raise FileNotFoundError(
            f"No {corpus} extraction output under {data_dir}. Run step 8 "
            f"(`sample-cli extract`) first.")
    logger.info("Selecting %s for curation from %s.", corpus, root)

    from sample.config import iter_extraction_files

    referenced = _db_referenced_document_ids(corpus, data_dir) if db_referenced_only else None

    eligible: Dict[str, List[Dict[str, Any]]] = {}
    negatives: List[Dict[str, Any]] = []
    scanned = skipped_unreferenced = 0
    #: Zero-peptide documents rejected as not-a-document (CAPTCHA pages, stubs), by reason. Counted
    #: and logged rather than dropped quietly: how much of the corpus is junk is itself a finding,
    #: and one this project only discovered by auditing.
    skipped_unusable: Dict[str, int] = {}
    # iter_extraction_files, never a raw glob: it reads only the recognised source subdirectories,
    # so a stale `scopus_old`/`.bak` sibling cannot enter the review set. DECISIONS.md records the
    # incident where walking this tree shipped 22.7% duplicate activity rows.
    for path in iter_extraction_files(root):
        scanned += 1
        try:
            with open(path, encoding="utf-8") as handle:
                document = json.load(handle)
        except Exception:  # noqa: BLE001 -- an unreadable extraction is simply not a candidate
            continue
        document_id = os.path.splitext(os.path.basename(path))[0]
        summary = summarise_extraction(document)
        record = {
            "internal_id": document_id,
            "source": os.path.basename(os.path.dirname(path)),
            "path": path,
            "summary": summary,
        }
        if summary["peptide_count"] == 0:
            # A document the pipeline found nothing in is only evidence about RECALL if there was
            # something there to find. ~2.3% of the literature corpus is Cloudflare/CAPTCHA
            # interstitial text saved as a paper: it yields no peptides, so it scores as a correct
            # empty extraction and silently inflates apparent recall. Measured directly -- two of
            # the first thirteen audited documents were bot-check pages. Excluded from the negative
            # pool rather than reviewed, since a reviewer can learn nothing from one.
            text_relative = CORPORA[corpus]["text_dirs"].get(
                record["source"], f"literature_data_text/{record['source']}")
            text_file = os.path.join(data_dir, text_relative, f"{document_id}.txt")
            try:
                with open(text_file, encoding="utf-8", errors="ignore") as handle:
                    head = handle.read(8000)
            except OSError:
                head = ""
            if head:
                from sample.document_quality import is_unusable_document

                unusable, why = is_unusable_document(head)
                if unusable:
                    skipped_unusable[why or "unusable"] = \
                        skipped_unusable.get(why or "unusable", 0) + 1
                    continue
            record["is_negative"] = True
            negatives.append(record)
            continue
        if referenced is not None and document_id not in referenced:
            skipped_unreferenced += 1
            continue
        record["is_negative"] = False
        eligible.setdefault(_stratum(summary), []).append(record)

    total_positive = sum(len(v) for v in eligible.values())
    logger.info("%s: %d/%d documents carry extracted peptides%s, across %d strata: %s; "
                "%d with none (negative pool).",
                corpus, total_positive, scanned,
                f" and are release-referenced ({skipped_unreferenced} peptide-bearing documents "
                f"excluded as unreferenced)" if referenced is not None else "",
                len(eligible), {k: len(v) for k, v in sorted(eligible.items())}, len(negatives))
    if skipped_unusable:
        logger.info("%s: %d zero-peptide document(s) excluded from the negative pool as not "
                    "usable documents: %s. A CAPTCHA page yields no peptides, so counting it as a "
                    "correct empty extraction would inflate apparent recall.",
                    corpus, sum(skipped_unusable.values()), skipped_unusable)
    if total_positive == 0 and not negatives:
        return []

    rng = random.Random(seed)
    for bucket in eligible.values():
        bucket.sort(key=lambda r: r["internal_id"])  # deterministic before shuffling
        rng.shuffle(bucket)
    negatives.sort(key=lambda r: r["internal_id"])
    rng.shuffle(negatives)

    # CEILING, not round(): round() banker-rounds 0.5 down, so a 1-document request at the default
    # 50 % yielded ZERO positives and the whole sample was negatives. A small set with no positives
    # is a worse failure than one with no negatives, so the positive share rounds up.
    positive_target = min(math.ceil(sample_size * positive_fraction), total_positive)
    # positive_fraction >= 1.0 means "positives only" -- this function's long-standing contract and
    # its default. Filling the remainder with negatives there would silently change what every
    # existing caller gets.
    negative_target = (0 if positive_fraction >= 1.0
                       else min(sample_size - positive_target, len(negatives)))

    # Round-robin across strata rather than a fixed quota each: a stratum with fewer papers than its
    # share should not leave the set short, and one with more should absorb the remainder.
    selected: List[Dict[str, Any]] = []
    order = sorted(eligible)

    def _take_positives(limit: int) -> None:
        while sum(1 for r in selected if not r.get("is_negative")) < limit \
                and any(eligible[s] for s in order):
            for stratum in order:
                if not eligible[stratum]:
                    continue
                record = eligible[stratum].pop()
                record["stratum"] = stratum
                selected.append(record)
                if sum(1 for r in selected if not r.get("is_negative")) >= limit:
                    break

    def _take_negatives(limit: int) -> None:
        taken = sum(1 for r in selected if r.get("is_negative"))
        for record in negatives[:max(0, limit - taken)]:
            record["stratum"] = NEGATIVE_STRATUM
            selected.append(record)
        del negatives[:max(0, limit - taken)]

    _take_positives(positive_target)
    _take_negatives(negative_target)

    # Either pool running short must be absorbed by the other, in BOTH directions, or the caller
    # silently gets fewer documents than it asked for. The patent corpus is short on positives
    # (26 against a 100 share); a small corpus can just as easily be short on negatives.
    if len(selected) < sample_size:
        _take_positives(positive_target + (sample_size - len(selected)))
    if len(selected) < sample_size and positive_fraction < 1.0:
        _take_negatives(negative_target + (sample_size - len(selected)))
    return selected


def _build_one_corpus(corpus: str, sample_size: int, data_dir: str, output_dir: str,
                      seed: int, overwrite: bool,
                      positive_fraction: float = DEFAULT_POSITIVE_FRACTION,
                      db_referenced_only: bool = True) -> Dict[str, Any]:
    """
    Writes one corpus's directories under ``<output_dir>/<corpus>/``.

    :param corpus: A key of :data:`CORPORA`.
    :param sample_size: How many documents to select.
    :param data_dir: The project data directory.
    :param output_dir: The curation directory.
    :param seed: Selection seed.
    :param overwrite: Replace this corpus's existing directory.
    :param positive_fraction: Forwarded to :func:`select_papers`.
    :param db_referenced_only: Forwarded to :func:`select_papers`.
    :returns: ``{selected, positives, negatives, by_stratum, missing_text, entries}``;
        ``selected`` is 0 with a logged warning when the corpus has no extraction output, so one
        missing corpus never blocks the other.
    :raises FileExistsError: When the corpus directory exists and `overwrite` is false.
    """
    corpus_dir = os.path.join(output_dir, corpus)
    if os.path.isdir(corpus_dir) and os.listdir(corpus_dir):
        if not overwrite:
            raise FileExistsError(
                f"{corpus_dir} already holds a curation set. Pass overwrite=True (or "
                f"`--overwrite`) to replace it -- any annotations made in place will be lost.")
        shutil.rmtree(corpus_dir)
    os.makedirs(corpus_dir, exist_ok=True)

    try:
        selected = select_papers(sample_size=sample_size, data_dir=data_dir, seed=seed,
                                 corpus=corpus, positive_fraction=positive_fraction,
                                 db_referenced_only=db_referenced_only)
    except FileNotFoundError as e:
        logger.warning("%s not sampled: %s", corpus, e)
        return {"selected": 0, "positives": 0, "negatives": 0, "by_stratum": {},
                "missing_text": 0, "entries": []}

    document_metadata = _load_document_metadata(corpus, data_dir)
    text_dirs = CORPORA[corpus]["text_dirs"]

    missing_text = 0
    entries: List[Dict[str, Any]] = []
    for record in selected:
        document_id = record["internal_id"]
        target = os.path.join(corpus_dir, document_id)
        os.makedirs(target, exist_ok=True)

        with open(record["path"], encoding="utf-8") as handle:
            document = json.load(handle)
        with open(os.path.join(target, "extraction.json"), "w", encoding="utf-8") as handle:
            json.dump(document, handle, indent=2, ensure_ascii=False)

        text_relative = text_dirs.get(record["source"], f"literature_data_text/{record['source']}")
        text_path = os.path.join(data_dir, text_relative, f"{document_id}.txt")
        has_text = os.path.exists(text_path)
        if has_text:
            shutil.copyfile(text_path, os.path.join(target, "paper.txt"))
        else:
            missing_text += 1

        metadata = {
            "document_id": document_id,
            "internal_id": document_id,
            "corpus": corpus,
            "source": record["source"],
            "stratum": record["stratum"],
            # Explicit, not inferred from peptide_count == 0 by every downstream reader: a
            # negative is a deliberate member of this set ("the pipeline reported nothing here --
            # is that right?"), not a positive that happens to be empty.
            "is_negative": bool(record.get("is_negative")),
            "extraction_summary": record["summary"],
            "has_primary_text": has_text,
            "bibliographic": document_metadata.get(document_id, {}),
            "files": {"extraction": "extraction.json",
                      "paper_text": "paper.txt" if has_text else None},
        }
        with open(os.path.join(target, "metadata.json"), "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2, ensure_ascii=False)
        entries.append({k: metadata[k] for k in
                        ("document_id", "corpus", "source", "stratum", "is_negative",
                         "has_primary_text")})

    by_stratum: Dict[str, int] = {}
    for entry in entries:
        by_stratum[entry["stratum"]] = by_stratum.get(entry["stratum"], 0) + 1
    negatives = sum(1 for e in entries if e["is_negative"])
    logger.info("%s: %d documents in %s (%d positive / %d negative; %s); %d without primary text.",
                corpus, len(entries), corpus_dir, len(entries) - negatives, negatives,
                by_stratum, missing_text)
    return {"selected": len(entries), "positives": len(entries) - negatives,
            "negatives": negatives, "by_stratum": by_stratum, "missing_text": missing_text,
            "entries": entries}


def build_curation_set(sample_size: Optional[Any] = None, data_dir: str = DATA_DIR,
                       output_dir: Optional[str] = None, seed: int = 20260817,
                       overwrite: bool = True,
                       corpora: Optional[Tuple[str, ...]] = None,
                       positive_fraction: float = DEFAULT_POSITIVE_FRACTION,
                       db_referenced_only: bool = True) -> Dict[str, Any]:
    """
    Writes the curation set: one directory per document, per corpus, plus a manifest.

    `sample_size` is **per corpus**, never a shared budget -- splitting one between them would let
    the larger corpus crowd the smaller out, and each needs enough documents to estimate its own
    accuracy. Pass an int to use the same size for every corpus, a ``{corpus: size}`` mapping for
    different ones, or omit it for :data:`DEFAULT_SAMPLE_SIZES` (800 papers, 200 patents).

    Each corpus is a mix of positives and negatives (:data:`DEFAULT_POSITIVE_FRACTION`), and
    positives are restricted by default to documents a released peptide was actually drawn from.
    One consequence is worth stating rather than discovering later: those positives are, by
    construction, documents the pipeline *succeeded* on -- they are in the release because
    extraction worked. That makes the precision estimate clean but biases a recall estimate
    optimistically, and the negative half is what counters it. The manifest records the realised
    split so the two halves are never read as one homogeneous sample.

    :param sample_size: Documents per corpus -- int, ``{corpus: int}``, or ``None`` for
        :data:`DEFAULT_SAMPLE_SIZES`.
    :param data_dir: The project data directory.
    :param output_dir: Where to write; :data:`CURATION_DIR` when omitted.
    :param seed: Selection seed.
    :param overwrite: Replace existing corpus directories. **On by default**: this set is rebuilt
        far more often than it is annotated in place, and the old behaviour failed every rebuild
        with a FileExistsError. Pass ``False`` (``--no-overwrite``) to restore the guard when a
        curator has annotations in the directory. Only the corpus directories are ever removed,
        never the evaluation script, environment file or README beside them.
    :param corpora: Which corpora to build; every key of :data:`CORPORA` when omitted.
    :param positive_fraction: Forwarded to :func:`select_papers`.
    :param db_referenced_only: Forwarded to :func:`select_papers`.
    :returns: A summary (``path``, ``selected``, ``by_corpus``, ``by_stratum``, ``positives``,
        ``negatives``, ``missing_text``).
    :raises FileExistsError: When a corpus directory exists and `overwrite` is false.
    """
    output_dir = output_dir or CURATION_DIR
    os.makedirs(output_dir, exist_ok=True)
    chosen = tuple(corpora) if corpora else tuple(CORPORA)

    def _size_for(corpus: str) -> int:
        if isinstance(sample_size, dict):
            return int(sample_size.get(corpus, DEFAULT_SAMPLE_SIZES.get(corpus,
                                                                        DEFAULT_SAMPLE_SIZE)))
        if sample_size is None:
            return int(DEFAULT_SAMPLE_SIZES.get(corpus, DEFAULT_SAMPLE_SIZE))
        return int(sample_size)

    results: Dict[str, Dict[str, Any]] = {}
    for corpus in chosen:
        if corpus not in CORPORA:
            raise ValueError(f"Unknown corpus {corpus!r}; choose from {sorted(CORPORA)}.")
        results[corpus] = _build_one_corpus(corpus, _size_for(corpus), data_dir, output_dir, seed,
                                            overwrite, positive_fraction=positive_fraction,
                                            db_referenced_only=db_referenced_only)

    all_entries = [e for r in results.values() for e in r["entries"]]
    by_stratum: Dict[str, int] = {}
    for entry in all_entries:
        by_stratum[entry["stratum"]] = by_stratum.get(entry["stratum"], 0) + 1

    manifest = {
        "generated_by": "sample.curation.build_curation_set",
        "sample_size_requested_per_corpus": {c: _size_for(c) for c in chosen},
        "positive_fraction_requested": positive_fraction,
        "positives_restricted_to_release_referenced": db_referenced_only,
        # Stated in the artifact itself, not only in the code: the positive half is drawn from
        # documents that contributed a peptide to the release, i.e. ones extraction succeeded on.
        # Precision read from it is sound; recall read from it alone is optimistic, which is what
        # the negative half exists to measure.
        "sampling_caveat": (
            "Positives are documents a released peptide was drawn from, so they are cases the "
            "pipeline succeeded on; they bound precision, not recall. Negatives (stratum "
            f"'{NEGATIVE_STRATUM}') are documents the pipeline reported no peptide for and are "
            "the only half that measures what it missed. Do not pool the two into a single "
            "accuracy figure."),
        "seed": seed,
        "corpora": {
            corpus: {
                "selected": result["selected"],
                "positives": result["positives"],
                "negatives": result["negatives"],
                "by_stratum": result["by_stratum"],
                "documents_without_primary_text": result["missing_text"],
                # "" when the corpus has no extraction tree at all -- os.path.relpath("")
                # raises ValueError rather than returning something empty, so the guard is here
                # and not inside the relpath call.
                "extraction_root": (os.path.relpath(root, data_dir)
                                    if (root := _extraction_root(data_dir, corpus=corpus))
                                    else ""),
            }
            for corpus, result in results.items()
        },
        "total_selected": len(all_entries),
        "by_stratum": by_stratum,
        "documents": all_entries,
    }
    with open(os.path.join(output_dir, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)

    summary = {
        "path": output_dir,
        "selected": len(all_entries),
        "by_corpus": {c: r["selected"] for c, r in results.items()},
        "by_stratum": by_stratum,
        "positives": sum(r["positives"] for r in results.values()),
        "negatives": sum(r["negatives"] for r in results.values()),
        "missing_text": sum(r["missing_text"] for r in results.values()),
    }
    logger.info("Curation set: %d documents in %s %s (%d positive / %d negative); "
                "%d without primary text.",
                summary["selected"], output_dir, summary["by_corpus"], summary["positives"],
                summary["negatives"], summary["missing_text"])
    return summary

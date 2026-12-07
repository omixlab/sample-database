"""
Tests for :mod:`sample.zenodo_index` -- the generated Zenodo landing page.

The page exists to be read by someone deciding whether to download several gigabytes, so the
failures worth testing are the ones that would mislead that reader: a number that disagrees with
the manifest it was generated from, an entry present in the archive but missing from the page, a
model count quoted rather than counted, and a page that needs the network to render.
"""
import json
import os
import re
from html.parser import HTMLParser
from typing import Any, Dict, List

import pytest

from sample import zenodo_dump as zd
from sample import zenodo_index as zi


def _manifest(contents: Dict[str, Dict[str, int]], **extra: Any) -> Dict[str, Any]:
    """:returns: A manifest shaped like the real one, with ``contents`` as given."""
    base: Dict[str, Any] = {
        "version": "2.3.4",
        "generated_at": "2026-11-24T09:30:01-0300",
        "includes_retired_models": False,
        "excluded_patterns": ["__pycache__/", "*.pyc"],
        "contents": contents,
        "files_removed_as_stale": [],
    }
    base.update(extra)
    return base


def _archive(tmp_path: Any) -> str:
    """Builds a small archive directory with the shape the renderer walks."""
    dump = tmp_path / "zenodo_dump"
    models = dump / "sample_final_release" / "models"
    # Two served namespaces (flaml.pkl present) and one that did not clear its gate (absent).
    for scope in ("antibacterial/general/any/classification",
                  "general/organism_specific/escherichia_coli/mic/classification"):
        target = models / scope
        target.mkdir(parents=True)
        (target / "flaml.pkl").write_text("model", encoding="utf-8")
        (target / "flaml.dataset.json").write_text("{}", encoding="utf-8")
    gated = models / "anticancer/general/any/classification"
    gated.mkdir(parents=True)
    (gated / "flaml.dataset.json").write_text("{}", encoding="utf-8")
    (dump / "sample_final_release" / "final_dataset.csv").write_text("a,b\n", encoding="utf-8")
    (dump / "sample_raw_release").mkdir()
    (dump / "sample_raw_release" / "activities.csv").write_text("a\n", encoding="utf-8")
    (dump / "VERSION").write_text("2.3.4\n", encoding="utf-8")
    return str(dump)


class _WellFormed(HTMLParser):
    """Minimal nesting check: every non-void tag closes, in order."""

    VOID = {"meta", "br", "hr", "img", "input", "link"}

    def __init__(self) -> None:
        super().__init__()
        self.stack: List[str] = []
        self.errors: List[str] = []

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if not self.stack:
            self.errors.append(f"stray </{tag}>")
        elif self.stack[-1] != tag:
            self.errors.append(f"</{tag}> closes <{self.stack[-1]}>")
        else:
            self.stack.pop()


class TestHumanBytes:
    def test_bytes_have_no_decimals(self) -> None:
        assert zi.human_bytes(6) == "6 B"

    def test_si_not_binary(self) -> None:
        # 1000-based, deliberately: the page quotes these next to the manifest's own figures, and
        # labelling 2**20 bytes "1.00 MB" is how a MiB comes to be printed as MB.
        assert zi.human_bytes(1000) == "1.00 KB"
        assert zi.human_bytes(1_000_000) == "1.00 MB"

    def test_gigabytes(self) -> None:
        assert zi.human_bytes(12_526_817_870) == "12.53 GB"


class TestDocumentationCoverage:
    def test_every_declared_entry_is_documented(self) -> None:
        """A new release tree must not reach the page as an unlabelled row."""
        declared = (set(zd.RELEASE_TREES)
                    | {os.path.basename(p) for p in zd.DATA_FILES}
                    | set(zd.REPO_PATHS)
                    | {"VERSION", "MANIFEST.json", "index.html"})
        missing = sorted(name for name in declared if name not in zi.ENTRY_DOCS)
        assert missing == [], f"undocumented archive entries: {missing}"

    def test_check_documented_flags_an_unknown_entry(self) -> None:
        assert zi.check_documented({"sample_final_release": {"files": 1, "bytes": 1},
                                    "brand_new_tree": {"files": 1, "bytes": 1}}) == \
            ["brand_new_tree"]

    def test_check_documented_empty_when_all_known(self) -> None:
        assert zi.check_documented({"sample_final_release": {"files": 1, "bytes": 1}}) == []


class TestServedModelCount:
    def test_counts_pickles_not_directories(self, tmp_path: Any) -> None:
        """The gate-failed namespace has a dataset report but no pickle, so it is not served."""
        assert zi.served_model_count(_archive(tmp_path)) == 2

    def test_zero_when_no_models(self, tmp_path: Any) -> None:
        (tmp_path / "empty").mkdir()
        assert zi.served_model_count(str(tmp_path / "empty")) == 0

    def test_page_states_the_counted_number(self, tmp_path: Any) -> None:
        dump = _archive(tmp_path)
        page = zi.render(_manifest({"sample_final_release": {"files": 6, "bytes": 60}}), dump)
        assert "<strong>2 served models</strong>" in page


class TestOrdering:
    def test_data_sorts_before_metadata(self) -> None:
        names = ["MANIFEST.json", "Makefile", "sample_final_release", "README.md",
                 "sample_raw_release"]
        assert sorted(names, key=zi.order_key)[:2] == ["sample_final_release", "sample_raw_release"]

    def test_unknown_entry_sorts_last_not_dropped(self) -> None:
        names = ["zzz_unknown", "sample_final_release", "MANIFEST.json"]
        assert sorted(names, key=zi.order_key)[-1] == "zzz_unknown"


class TestTree:
    def test_structures_is_collapsed_but_counted(self, tmp_path: Any) -> None:
        dump = tmp_path / "zenodo_dump"
        structures = dump / "sample_enriched_release" / "structures"
        structures.mkdir(parents=True)
        for i in range(5):
            (structures / f"p{i}.pdb").write_text("ATOM", encoding="utf-8")
        node = zi.collect_tree(str(dump), "sample_enriched_release/structures")
        assert node["collapsed"] is True
        assert node["children"] == []
        assert node["files"] == 5, "a collapsed directory must still report its true count"

    def test_depth_is_bounded(self, tmp_path: Any) -> None:
        deep = tmp_path / "zenodo_dump"
        (deep / "a" / "b" / "c" / "d" / "e").mkdir(parents=True)
        (deep / "a" / "b" / "c" / "d" / "e" / "f.txt").write_text("x", encoding="utf-8")

        def depth(node: Dict[str, Any]) -> int:
            return 1 + max((depth(c) for c in node["children"]), default=0)

        assert depth(zi.collect_tree(str(deep))) <= zi.MAX_DEPTH + 1

    def test_file_node_reports_its_size(self, tmp_path: Any) -> None:
        dump = tmp_path / "zenodo_dump"
        dump.mkdir()
        (dump / "VERSION").write_text("1.0.0\n", encoding="utf-8")
        node = zi.collect_tree(str(dump), "VERSION")
        assert node == {"name": "VERSION", "path": "VERSION", "kind": "file", "files": 1,
                        "bytes": 6, "children": [], "collapsed": False}


class TestRender:
    def test_well_formed(self, tmp_path: Any) -> None:
        page = zi.render(_manifest({"sample_final_release": {"files": 6, "bytes": 60}}),
                         _archive(tmp_path))
        checker = _WellFormed()
        checker.feed(page)
        assert checker.errors == [] and checker.stack == []

    def test_self_contained(self, tmp_path: Any) -> None:
        """Zenodo serves this from another origin, and the project is offline by policy."""
        page = zi.render(_manifest({"sample_final_release": {"files": 6, "bytes": 60}}),
                         _archive(tmp_path))
        assert re.findall(r'(?:src|href)="https?://', page) == []
        assert "<script" not in page

    def test_totals_match_the_manifest(self, tmp_path: Any) -> None:
        contents = {"sample_final_release": {"files": 337, "bytes": 8_500_000_000},
                    "sample_raw_release": {"files": 5, "bytes": 301_000_000}}
        page = zi.render(_manifest(contents), _archive(tmp_path))
        assert "342" in page, "total file count must be the sum of the manifest's entries"
        assert zi.human_bytes(8_801_000_000) in page

    def test_version_is_shown(self, tmp_path: Any) -> None:
        page = zi.render(_manifest({}, version="9.9.9"), _archive(tmp_path))
        assert "9.9.9" in page

    def test_stale_removal_count_is_reported(self, tmp_path: Any) -> None:
        page = zi.render(_manifest({}, files_removed_as_stale=["a", "b", "c"]),
                         _archive(tmp_path))
        assert "3 path(s)" in page

    def test_undocumented_entry_is_surfaced_not_hidden(self, tmp_path: Any) -> None:
        page = zi.render(_manifest({"mystery_tree": {"files": 1, "bytes": 1}}), _archive(tmp_path))
        assert "Undocumented entries" in page and "mystery_tree" in page

    def test_checksum_shown_only_when_known(self, tmp_path: Any) -> None:
        dump = _archive(tmp_path)
        man = _manifest({})
        with_hash = zi.render(man, dump, tarball="x/sAMPle-version-1.0.0.tar.gz",
                              tarball_sha256="f" * 64, tarball_bytes=10)
        assert "f" * 64 in with_hash and "sha256sum -c" in with_hash
        assert "sha256sum -c" not in zi.render(man, dump)

    def test_entry_names_are_escaped(self, tmp_path: Any) -> None:
        page = zi.render(_manifest({"<script>bad</script>": {"files": 1, "bytes": 1}}),
                         _archive(tmp_path))
        assert "<script>bad" not in page and "&lt;script&gt;bad" in page


class TestWrite:
    def test_writes_into_the_archive(self, tmp_path: Any) -> None:
        dump = _archive(tmp_path)
        target = zi.write(dump, _manifest({}))
        assert target == os.path.join(dump, "index.html")
        assert "sAMPle release v2.3.4" in open(target, encoding="utf-8").read()

    def test_also_writes_the_uploadable_copy(self, tmp_path: Any) -> None:
        dump = _archive(tmp_path)
        outside = str(tmp_path / "sAMPle-version-2.3.4.index.html")
        zi.write(dump, _manifest({}), also=outside)
        assert os.path.exists(outside), "the copy for the record must not require unpacking 7 GB"

class TestPageAccuracy:
    """Three things the page got wrong when it was first reviewed by eye."""

    def test_unpack_instruction_names_the_release_directory(self, tmp_path: Any) -> None:
        """--transform renames the top-level directory; the page must not say `zenodo_dump/`."""
        page = zi.render(_manifest({}), _archive(tmp_path),
                         tarball="/d/sAMPle-version-2.3.4.tar.gz", tarball_sha256="f" * 64,
                         tarball_bytes=10)
        assert "<code>sAMPle-version-2.3.4/</code>" in page
        assert "zenodo_dump/</code> directory" not in page

    def test_no_stale_sentence_when_nothing_was_removed(self, tmp_path: Any) -> None:
        """"removed 0 paths" reads as a defect report rather than a clean build."""
        page = zi.render(_manifest({}, files_removed_as_stale=[]), _archive(tmp_path))
        assert "0 path(s)" not in page
        assert "mirrors</strong> the release" in page, "the mirror explanation must still be there"

    def test_retired_models_are_not_listed_as_a_bytecode_pattern(self, tmp_path: Any) -> None:
        """models_retired/ is appended to excluded_patterns at build time; it is not a cache."""
        page = zi.render(
            _manifest({}, excluded_patterns=["__pycache__/", "*.pyc", "models_retired/"]),
            _archive(tmp_path))
        bytecode = page.split("Compiled bytecode and caches")[1].split("</p>")[0]
        assert "models_retired" not in bytecode
        assert "*.pyc" in bytecode
        assert "Withdrawn models" in page, "it is explained in its own paragraph instead"

class TestEveryFileIsExplained:
    """The page's purpose is that a reader never meets a file it does not explain."""

    def test_undescribed_rows_names_an_unexplained_file(self, tmp_path: Any) -> None:
        dump = tmp_path / "zenodo_dump"
        (dump / "sample_raw_release").mkdir(parents=True)
        (dump / "sample_raw_release" / "surprise.csv").write_text("x", encoding="utf-8")
        assert "sample_raw_release/surprise.csv" in zi.undescribed_rows(str(dump))

    def test_a_fully_documented_archive_has_none(self, tmp_path: Any) -> None:
        dump = tmp_path / "zenodo_dump"
        (dump / "sample_raw_release").mkdir(parents=True)
        (dump / "sample_raw_release" / "activities.csv").write_text("x", encoding="utf-8")
        (dump / "VERSION").write_text("1.0.0\n", encoding="utf-8")
        assert zi.undescribed_rows(str(dump)) == []

    def test_collapsed_directories_do_not_hide_unexplained_files(self, tmp_path: Any) -> None:
        """structures/ is collapsed, so its files are never shown and need no description."""
        dump = tmp_path / "zenodo_dump"
        s = dump / "sample_enriched_release" / "structures"
        s.mkdir(parents=True)
        (s / "p1.pdb").write_text("ATOM", encoding="utf-8")
        assert zi.undescribed_rows(str(dump)) == []


class TestPerTypeServedCounts:
    def test_a_type_that_serves_nothing_says_so(self, tmp_path: Any) -> None:
        """A collapsed gate-failed type looks identical to a served one without this."""
        dump = tmp_path / "zenodo_dump"
        gated = dump / zi.MODEL_ROOT / "anticancer" / "general" / "any" / "classification"
        gated.mkdir(parents=True)
        (gated / "flaml.dataset.json").write_text("{}", encoding="utf-8")
        note = zi._computed_note(os.path.join(zi.MODEL_ROOT, "anticancer"), str(dump))
        assert note is not None and "Nothing served here" in note

    def test_a_type_that_serves_reports_its_count(self, tmp_path: Any) -> None:
        dump = tmp_path / "zenodo_dump"
        served = dump / zi.MODEL_ROOT / "general" / "organism_specific" / "ec" / "mic" / "classification"
        served.mkdir(parents=True)
        (served / "flaml.pkl").write_text("m", encoding="utf-8")
        note = zi._computed_note(os.path.join(zi.MODEL_ROOT, "general"), str(dump))
        assert note is not None and "1 served model for" in note


class TestVerificationBlock:
    def test_commands_are_adjacent_lines(self, tmp_path: Any) -> None:
        """The block rendered with stray blank lines around the two commands."""
        page = zi.render(_manifest({}), _archive(tmp_path),
                         tarball="/d/sAMPle-version-1.0.0.tar.gz", tarball_sha256="f" * 64,
                         tarball_bytes=10)
        block = page.split("<pre><code>")[1].split("</code></pre>")[0]
        assert block.splitlines() == ["sha256sum -c sAMPle-version-1.0.0.tar.gz.sha256",
                                      "tar -xzf sAMPle-version-1.0.0.tar.gz"]

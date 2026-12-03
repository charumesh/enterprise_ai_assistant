"""Offline: front matter validation and heading-based chunking."""
from pathlib import Path

import pytest

from app.core.errors import DocumentValidationError
from app.retrieval.chunking import (
    load_corpus,
    merge_small_sections,
    parse_document,
    split_long_text,
    split_sections,
)


def test_corpus_loads_with_unique_stable_ids(settings, corpus):
    metas, chunks = corpus
    assert len(metas) == 70
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    _, again = load_corpus(settings.docs_dir, settings.chunk_max_words, settings.chunk_overlap_words)
    assert ids == [c.chunk_id for c in again]  # deterministic across runs


def test_chunks_carry_citation_fields(corpus):
    for c in corpus[1]:
        rec = c.to_record()
        assert rec["_id"].startswith(rec["doc_id"] + "#")
        assert rec["title"] and rec["section"]
        assert isinstance(rec["created_date_num"], int)


def test_sections_split_on_h2_and_skip_title():
    body = "# Title\n\nIntro line.\n\n## A\nalpha\n### sub\nmore\n## B\nbeta\n"
    assert split_sections(body) == [("Overview", "Intro line."), ("A", "alpha\n### sub\nmore"), ("B", "beta")]


def test_small_sections_merge_but_substantial_ones_stay_separate():
    w = lambda n: " ".join(["x"] * n)  # noqa: E731
    sections = [("Intro", w(70)), ("Prereqs", w(20)), ("Steps", w(150)), ("Owner", w(5))]
    merged = merge_small_sections(sections, small_words=60, max_words=300)
    assert [name for name, _ in merged] == ["Intro / Prereqs", "Steps / Owner"]
    assert merged[1][1].startswith("Steps:\n")


def test_merge_never_exceeds_max_words():
    w = lambda n: " ".join(["x"] * n)  # noqa: E731
    merged = merge_small_sections([("A", w(280)), ("B", w(30))], small_words=60, max_words=300)
    assert [name for name, _ in merged] == ["A", "B"]


def test_long_text_split_with_overlap():
    text = " ".join(f"w{i}" for i in range(700))
    pieces = split_long_text(text, max_words=300, overlap=40)
    assert len(pieces) >= 3
    assert all(len(p.split()) <= 300 for p in pieces)
    assert pieces[0].split()[-40:] == pieces[1].split()[:40]


@pytest.mark.parametrize("front_matter,error", [
    ("doc_id: INC-999\ntitle: x\n", "missing fields"),
    ("doc_id: INC-999\ntitle: x\ndepartment: p\ndocument_type: incident\naccess_level: secret\n"
     "created_date: 2026-01-01\n", "access_level"),
    ("doc_id: INC-999\ntitle: x\ndepartment: p\ndocument_type: incident\naccess_level: public\n"
     "created_date: 01/02/2026\n", "created_date"),
])
def test_bad_metadata_rejected(tmp_path: Path, front_matter, error):
    p = tmp_path / "INC-999.md"
    p.write_text(f"---\n{front_matter}---\n\n## S\ntext\n", encoding="utf-8")
    with pytest.raises(DocumentValidationError, match=error):
        parse_document(p)

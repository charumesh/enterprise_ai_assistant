"""Parse markdown documents and split them into heading-based chunks."""
from __future__ import annotations

import hashlib
import re
from datetime import date
from pathlib import Path

import yaml

from app.core.errors import DocumentValidationError
from app.retrieval.models import Chunk, DocumentMeta
from app.security.access import ACCESS_LEVELS

REQUIRED_FIELDS = ("doc_id", "title", "department", "document_type", "access_level", "created_date")
_FRONT_MATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n(.*)\Z", re.S)
_DOC_ID = re.compile(r"^[A-Z]+-\d{3}$")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def parse_document(path: Path) -> tuple[DocumentMeta, str]:
    """Return validated metadata and the markdown body (front matter removed)."""
    raw = path.read_text(encoding="utf-8")
    match = _FRONT_MATTER.match(raw)
    if not match:
        raise DocumentValidationError(f"{path.name}: missing YAML front matter")
    try:
        fm = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError as exc:
        raise DocumentValidationError(f"{path.name}: invalid YAML: {exc}") from exc
    meta = _validate_metadata(path, fm)
    body = match.group(2)
    content_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return DocumentMeta(**meta, path=path.as_posix(), content_hash=content_hash), body


def _validate_metadata(path: Path, fm: dict) -> dict[str, str]:
    missing = [k for k in REQUIRED_FIELDS if k not in fm]
    if missing:
        raise DocumentValidationError(f"{path.name}: missing fields {missing}")
    # YAML parses bare dates into date objects; normalise everything to str.
    meta = {k: (v.isoformat() if isinstance(v, date) else str(v)).strip() for k, v in fm.items()
            if k in REQUIRED_FIELDS}
    if not all(meta.values()):
        raise DocumentValidationError(f"{path.name}: empty metadata value")
    if not _DOC_ID.match(meta["doc_id"]) or path.stem != meta["doc_id"]:
        raise DocumentValidationError(f"{path.name}: doc_id invalid or differs from file name")
    if meta["access_level"] not in ACCESS_LEVELS:
        raise DocumentValidationError(f"{path.name}: unknown access_level {meta['access_level']!r}")
    if not _ISO_DATE.match(meta["created_date"]):
        raise DocumentValidationError(f"{path.name}: created_date must be YYYY-MM-DD")
    return meta


def split_sections(body: str) -> list[tuple[str, str]]:
    """Split on level-2 headings. Text before the first one becomes 'Overview'."""
    sections: list[tuple[str, list[str]]] = [("Overview", [])]
    for line in body.splitlines():
        if line.startswith("# ") and not line.startswith("## "):
            continue  # document title, already in metadata
        if line.startswith("## "):
            sections.append((line[3:].strip(), []))
        else:
            sections[-1][1].append(line)
    return [(name, "\n".join(lines).strip()) for name, lines in sections if "\n".join(lines).strip()]


def split_long_text(text: str, max_words: int, overlap: int) -> list[str]:
    """Pack paragraphs into pieces of <= max_words; carry `overlap` words between pieces."""
    if len(text.split()) <= max_words:
        return [text]
    words_per_para = [p.split() for p in re.split(r"\n\s*\n", text) if p.strip()]
    # Long paragraphs are cut into windows of (max_words - overlap) so that a window plus the
    # carried-over overlap still fits in one piece.
    size = max(1, max_words - overlap)
    units = [words[i:i + size] for words in words_per_para for i in range(0, len(words), size)]
    pieces: list[list[str]] = [[]]
    for unit in units:
        if pieces[-1] and len(pieces[-1]) + len(unit) > max_words:
            pieces.append(pieces[-1][-overlap:] if overlap else [])
        pieces[-1].extend(unit)
    return [" ".join(p) for p in pieces if p]


def merge_small_sections(
    sections: list[tuple[str, str]], small_words: int, max_words: int
) -> list[tuple[str, str]]:
    """Attach a section to the previous chunk when either is small and the result still fits.

    Tiny chunks (one-line "Owner:" sections) match a query mostly on the title prefix and
    crowd out the sections with substance. Substantial sections keep their own chunk, and
    section names are kept ("A / B") for citations.
    """
    def words(group: list[tuple[str, str]]) -> int:
        return sum(len(text.split()) for _, text in group)

    groups: list[list[tuple[str, str]]] = []
    for section in sections:
        size = len(section[1].split())
        if (groups and (size < small_words or words(groups[-1]) < small_words)
                and words(groups[-1]) + size <= max_words):
            groups[-1].append(section)
        else:
            groups.append([section])

    def render(group: list[tuple[str, str]]) -> tuple[str, str]:
        if len(group) == 1:
            return group[0]
        return " / ".join(n for n, _ in group), "\n\n".join(f"{n}:\n{t}" for n, t in group)

    return [render(g) for g in groups]


def chunk_document(meta: DocumentMeta, body: str, max_words: int, overlap: int,
                   small_words: int = 60) -> list[Chunk]:
    chunks: list[Chunk] = []
    sections = merge_small_sections(split_sections(body), small_words, max_words)
    for sec_idx, (section, text) in enumerate(sections):
        for part, piece in enumerate(split_long_text(text, max_words, overlap)):
            chunks.append(Chunk(
                chunk_id=f"{meta.doc_id}#{sec_idx:02d}-{part}",
                doc_id=meta.doc_id,
                section=section,
                chunk_index=len(chunks),
                text=f"{meta.title} | {section}\n\n{piece}",
                meta=meta,
            ))
    return chunks


def load_corpus(docs_dir: Path, max_words: int, overlap: int) -> tuple[list[DocumentMeta], list[Chunk]]:
    """Parse and chunk every .md file under docs_dir. Fails fast on any invalid document."""
    metas: list[DocumentMeta] = []
    chunks: list[Chunk] = []
    seen: set[str] = set()
    for path in sorted(docs_dir.rglob("*.md")):
        meta, body = parse_document(path)
        if meta.doc_id in seen:
            raise DocumentValidationError(f"duplicate doc_id {meta.doc_id}")
        seen.add(meta.doc_id)
        metas.append(meta)
        chunks.extend(chunk_document(meta, body, max_words, overlap))
    return metas, chunks

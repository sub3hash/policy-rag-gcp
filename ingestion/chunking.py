"""Recursive splitter: paragraphs -> sentences -> words, with overlap.
Chunks never cross a section boundary, and each chunk carries its heading."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from ingestion.loaders import Section

_SEPARATORS = ["\n\n", "\n", r"(?<=[.!?])\s+", " "]


@dataclass
class ChunkRecord:
    chunk_id: str
    text: str
    metadata: dict


def _split(text: str, size: int, seps: list[str]) -> list[str]:
    if len(text) <= size or not seps:
        return [text]
    sep, rest = seps[0], seps[1:]
    parts = re.split(sep, text) if sep.startswith("(") else text.split(sep)
    joiner = " " if sep.startswith("(") else sep
    out, buf = [], ""
    for part in parts:
        if not part.strip():
            continue
        if len(part) > size:
            if buf:
                out.append(buf)
                buf = ""
            out.extend(_split(part, size, rest))
        elif buf and len(buf) + len(joiner) + len(part) > size:
            out.append(buf)
            buf = part
        else:
            buf = f"{buf}{joiner}{part}" if buf else part
    if buf:
        out.append(buf)
    return out


def _with_overlap(pieces: list[str], overlap: int) -> list[str]:
    if overlap <= 0 or len(pieces) < 2:
        return pieces
    out = [pieces[0]]
    for prev, cur in zip(pieces, pieces[1:], strict=False):
        tail = prev[-overlap:]
        cut = tail.find(" ")
        tail = tail[cut + 1 :] if 0 <= cut < len(tail) - 1 else tail
        out.append(f"{tail} {cur}".strip())
    return out


def chunk_sections(
    source: str, sections: list[Section], size: int = 1200, overlap: int = 200
) -> list[ChunkRecord]:
    records: list[ChunkRecord] = []
    for sec in sections:
        for piece in _with_overlap(_split(sec.text.strip(), size, _SEPARATORS), overlap):
            idx = len(records)
            # Heading goes into the embedded text so short chunks keep their context.
            header = " > ".join(x for x in (sec.title, sec.section) if x)
            text = f"{header}\n{piece}" if header else piece
            digest = hashlib.sha1(f"{source}|{idx}|{text}".encode()).hexdigest()[:10]
            records.append(
                ChunkRecord(
                    chunk_id=f"{source}#{idx:04d}-{digest}",
                    text=text,
                    metadata={
                        "source": source,
                        "title": sec.title,
                        "section": sec.section,
                        "page": sec.page if sec.page is not None else -1,
                        "chunk_index": idx,
                    },
                )
            )
    return records

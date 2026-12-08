"""Turn raw file bytes into sections: (title, section heading, page, text)."""

from __future__ import annotations

import io
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import PurePosixPath

from pypdf import PdfReader

SUPPORTED = {".pdf", ".md", ".markdown", ".txt"}
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


@dataclass
class Section:
    title: str
    section: str
    page: int | None
    text: str


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace(" ", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join hyphenated words
    text = re.sub(r"(?<![.\n:;])\n(?!\n|[-*•#]|\d+\.)", " ", text)  # fix broken lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _title_from_name(name: str) -> str:
    return PurePosixPath(name).stem.replace("-", " ").replace("_", " ").title()


def load_markdown(name: str, data: bytes) -> list[Section]:
    text = data.decode("utf-8", errors="replace")
    title = _title_from_name(name)
    sections: list[Section] = []
    current, buf = "", []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            sections.append(Section(title, current, None, body))

    for line in text.splitlines():
        m = _HEADING.match(line)
        if m:
            level, heading = len(m.group(1)), m.group(2).strip()
            if level == 1 and not sections and not "".join(buf).strip():
                title = heading
                continue
            flush()
            current, buf = heading, []
        else:
            buf.append(line)
    flush()
    return sections


def _strip_repeated_lines(pages: list[str]) -> list[str]:
    """Drop header/footer lines that repeat on most pages (e.g. 'Confidential')."""
    if len(pages) < 3:
        return pages
    counts = Counter(line.strip() for p in pages for line in set(p.splitlines()) if line.strip())
    repeated = {line for line, n in counts.items() if n >= 0.6 * len(pages)}
    page_num = re.compile(r"^page \d+( of \d+)?$", re.I)
    return [
        "\n".join(
            ln
            for ln in p.splitlines()
            if ln.strip() not in repeated and not page_num.match(ln.strip())
        )
        for p in pages
    ]


def load_pdf(name: str, data: bytes) -> list[Section]:
    reader = PdfReader(io.BytesIO(data))
    title = (reader.metadata.title if reader.metadata else None) or _title_from_name(name)
    pages = _strip_repeated_lines([p.extract_text() or "" for p in reader.pages])
    return [Section(title, "", i + 1, clean_text(t)) for i, t in enumerate(pages) if t.strip()]


def load_text(name: str, data: bytes) -> list[Section]:
    body = clean_text(data.decode("utf-8", errors="replace"))
    return [Section(_title_from_name(name), "", None, body)] if body else []


def load(name: str, data: bytes) -> list[Section]:
    ext = PurePosixPath(name).suffix.lower()
    if ext == ".pdf":
        return load_pdf(name, data)
    if ext in (".md", ".markdown"):
        return load_markdown(name, data)
    if ext == ".txt":
        return load_text(name, data)
    raise ValueError(f"unsupported file type: {name}")

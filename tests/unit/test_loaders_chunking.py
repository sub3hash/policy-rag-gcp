from ingestion.chunking import chunk_sections
from ingestion.loaders import Section, _strip_repeated_lines, clean_text, load


def test_markdown_sections_use_h1_as_title():
    md = b"# Leave Policy\n\nIntro text.\n\n## Sick Leave\n12 days.\n\n## Parental Leave\n26 weeks."
    secs = load("leave.md", md)
    assert [s.section for s in secs] == ["", "Sick Leave", "Parental Leave"]
    assert all(s.title == "Leave Policy" for s in secs)


def test_unsupported_type_raises():
    import pytest

    with pytest.raises(ValueError):
        load("photo.png", b"x")


def test_clean_text_fixes_broken_lines_and_hyphens():
    assert clean_text("the termi-\nnation notice\nperiod is 30 days.") == (
        "the termination notice period is 30 days."
    )


def test_repeated_headers_removed():
    pages = [f"ACME Confidential\nclause {i}\nPage {i} of 4" for i in range(1, 5)]
    out = _strip_repeated_lines(pages)
    assert all("Confidential" not in p and "Page" not in p for p in out)
    assert "clause 2" in out[1]


def test_chunks_respect_size_overlap_and_are_deterministic():
    text = " ".join(f"Sentence number {i} about policy rules." for i in range(200))
    sec = [Section("Policy", "Rules", None, text)]
    a = chunk_sections("p.md", sec, size=500, overlap=100)
    b = chunk_sections("p.md", sec, size=500, overlap=100)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert len(a) > 5
    header = len("Policy > Rules\n")
    assert all(len(c.text) <= 500 + 100 + header + 1 for c in a)
    # overlap: the end of one chunk appears at the start of the next
    assert a[0].text[-30:].split()[-1] in a[1].text[:150]


def test_chunks_never_cross_sections():
    secs = [Section("T", "A", None, "alpha " * 50), Section("T", "B", None, "beta " * 50)]
    chunks = chunk_sections("t.md", secs, size=1000, overlap=50)
    assert len(chunks) == 2
    assert "beta" not in chunks[0].text and "alpha" not in chunks[1].text
    assert chunks[1].metadata["section"] == "B"

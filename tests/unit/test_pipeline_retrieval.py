import json
import shutil

from app.retrieval import IndexHolder, PolicyRetriever, open_collection
from ingestion import pipeline
from tests.conftest import SAMPLE_DOCS


def test_full_build_indexes_every_sample_doc(built_index):
    manifest = json.loads((built_index / "manifest.json").read_text())
    assert set(manifest) == {p.name for p in SAMPLE_DOCS.glob("*.md")}
    coll = open_collection(built_index, "policies")
    assert coll.count() == sum(len(v["chunk_ids"]) for v in manifest.values())


def test_retrieval_finds_the_right_policy(built_index, settings, embedder):
    r = PolicyRetriever(open_collection(built_index, "policies"), embedder, 3, 0.0)
    top = r.search("minimum password length characters reuse")
    assert top[0].source == "information-security-policy.md"
    assert top[0].section == "Passwords and Authentication"
    assert top == r.search("minimum password length characters reuse")  # stable order


def test_empty_query_returns_nothing(built_index, embedder):
    r = PolicyRetriever(open_collection(built_index, "policies"), embedder, 3, 0.0)
    assert r.search("   ") == []


def test_incremental_update_add_change_delete(settings, embedder, tmp_path):
    docs = tmp_path / "docs"
    shutil.copytree(SAMPLE_DOCS, docs)
    v1 = tmp_path / "v1"
    pipeline.run(settings, pipeline.LocalSource(docs), embedder, v1, publish=False)

    (docs / "leave-policy.md").write_text("# Leave Policy\n\n## Annual Leave\n25 days per year.")
    (docs / "travel-expense-policy.md").unlink()
    (docs / "new-policy.md").write_text("# Hardware Policy\n\n## Monitors\nTwo monitors allowed.")

    v2 = tmp_path / "v2"
    rep = pipeline.run(
        settings, pipeline.LocalSource(docs), embedder, v2, base_index=v1, publish=False
    )
    assert rep.added == ["new-policy.md"]
    assert rep.updated == ["leave-policy.md"]
    assert rep.deleted == ["travel-expense-policy.md"]
    assert rep.unchanged == 4
    coll = open_collection(v2, "policies")
    assert not coll.get(where={"source": "travel-expense-policy.md"})["ids"]


def test_bad_file_is_reported_not_fatal(settings, embedder, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "good.md").write_text("# Good\n\nSome policy text.")
    (docs / "broken.pdf").write_bytes(b"not really a pdf")
    rep = pipeline.run(
        settings, pipeline.LocalSource(docs), embedder, tmp_path / "o", publish=False
    )
    assert rep.added == ["good.md"] and "broken.pdf" in rep.failed


def test_index_holder_local(built_index, settings, embedder):
    h = IndexHolder(settings, embedder)
    assert not h.ready
    h.set_local(built_index)
    assert h.ready and h.get().search("sick leave days")

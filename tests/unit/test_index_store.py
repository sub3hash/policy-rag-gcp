"""Snapshot publish/download round-trip against an in-memory fake of Cloud Storage."""

from app import index_store
from app.retrieval import IndexHolder


class FakeBlob:
    def __init__(self, store, name):
        self.store, self.name = store, name

    def exists(self):
        return self.name in self.store

    def upload_from_filename(self, path):
        self.store[self.name] = open(path, "rb").read()

    def upload_from_string(self, s):
        self.store[self.name] = s.encode()

    def download_as_text(self):
        return self.store[self.name].decode()

    def download_to_filename(self, path):
        open(path, "wb").write(self.store[self.name])


class FakeBucket:
    def __init__(self, store):
        self.store = store

    def blob(self, name):
        return FakeBlob(self.store, name)


class FakeClient:
    def __init__(self):
        self.store = {}

    def bucket(self, name):
        return FakeBucket(self.store)


def test_publish_then_load(monkeypatch, built_index, settings, embedder, tmp_path):
    client = FakeClient()
    monkeypatch.setattr(index_store, "_bucket", lambda s, c=None: client.bucket("x"))

    assert index_store.read_latest_id(settings) is None
    sid = index_store.upload_snapshot(settings, built_index)
    assert index_store.read_latest_id(settings) == sid

    holder = IndexHolder(settings, embedder)
    assert holder.refresh() is True
    assert holder.snapshot_id == sid
    assert holder.get().search("carry forward annual leave")[0].source == "leave-policy.md"
    assert holder.refresh() is False  # nothing new

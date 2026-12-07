import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from importer import config
from importer.chunk import chunk_text
from importer.embed import EmbeddingError, embed
from importer.parse import MAX_PAGES, TooComplex, UnsupportedFile, parse_document, parse_pdf
from importer.run import run_import, summary
from importer.sources import MAX_BYTES, DirSource, Item

DIM = 3


# ---- chunking
def test_chunks_stay_within_max_and_lose_no_paragraph():
    text = "\n\n".join(f"Stycke {i}. " + "ord " * 60 for i in range(30))
    chunks = chunk_text(text, 500, 50)
    assert all(len(c) <= 500 for c in chunks)
    for i in range(30):
        assert any(f"Stycke {i}." in c for c in chunks)


def test_a_single_huge_sentence_is_hard_wrapped():
    assert all(len(c) <= 1000 for c in chunk_text("x" * 5000, 1000, 100))


def test_empty_text_gives_no_chunks():
    assert chunk_text("  \n\n  ") == []


# ---- parsing
def make_pdf(text: str) -> bytes:
    """A small but valid one-page PDF (objects, cross-reference table and trailer with real offsets)."""
    stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode()
    objs = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 200]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
        b"<</Length %d>>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return out


PDF = make_pdf("Hello Liivo")


def test_parses_text_files_and_pdf():
    assert parse_document("a.md", "Hej å ä ö".encode()) == "Hej å ä ö"
    assert "Hello Liivo" in parse_document("a.pdf", PDF)


def test_unsupported_types_are_refused_with_a_clear_message():
    with pytest.raises(UnsupportedFile, match="Unsupported file type: a.exe"):
        parse_document("a.exe", b"x")


# ---- embeddings against a local stand-in for the provider
class _Provider(BaseHTTPRequestHandler):
    seen: list = []
    fail_first = 0

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        type(self).seen.append((self.path, self.headers.get("authorization"), body))
        if type(self).fail_first > 0:
            type(self).fail_first -= 1
            self.send_response(503); self.end_headers(); return
        data = [{"index": i, "embedding": [1.0 if "katt" in t else 0.0, 1.0 if "bil" in t else 0.0, 0.01]} for i, t in enumerate(body["input"])][::-1]
        out = json.dumps({"data": data}).encode()
        self.send_response(200); self.send_header("content-type", "application/json"); self.end_headers(); self.wfile.write(out)

    def log_message(self, *a):  # keep test output quiet
        pass


@pytest.fixture()
def provider():
    _Provider.seen, _Provider.fail_first = [], 0
    srv = HTTPServer(("127.0.0.1", 0), _Provider)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}", _Provider
    srv.shutdown()


E5 = config.Embedding("berget", "intfloat/multilingual-e5-large", DIM, "sk-secret-key")
PLAIN = config.Embedding("mistral", "mistral-embed", DIM, "sk-secret-key")


def test_embeds_with_passage_prefix_for_e5_orders_by_index_and_sends_the_key(provider):
    base, h = provider
    out = embed(E5, ["en katt", "en bil"], "document", base_url=base)
    assert out == [[1.0, 0.0, 0.01], [0.0, 1.0, 0.01]]
    path, auth, body = h.seen[0]
    assert path == "/embeddings" and auth == "Bearer sk-secret-key"
    assert body["input"] == ["passage: en katt", "passage: en bil"]


def test_no_prefix_for_other_models_and_query_prefix_for_queries(provider):
    base, h = provider
    embed(PLAIN, ["x"], "document", base_url=base)
    assert h.seen[-1][2]["input"] == ["x"]
    embed(E5, ["x"], "query", base_url=base)
    assert h.seen[-1][2]["input"] == ["query: x"]


def test_retries_a_busy_provider_then_succeeds(provider, monkeypatch):
    base, h = provider
    monkeypatch.setattr("time.sleep", lambda s: None)
    h.fail_first = 2
    assert embed(PLAIN, ["en katt"], base_url=base)[0][0] == 1.0


def test_gives_up_with_an_error_that_has_no_key_or_body(provider, monkeypatch):
    base, h = provider
    monkeypatch.setattr("time.sleep", lambda s: None)
    h.fail_first = 99
    with pytest.raises(EmbeddingError) as e:
        embed(PLAIN, ["x"], base_url=base)
    assert "sk-secret-key" not in str(e.value) and "503" in str(e.value)


def test_wrong_dimension_is_an_error(provider):
    base, _ = provider
    with pytest.raises(EmbeddingError, match="dimension"):
        embed(config.Embedding("mistral", "mistral-embed", 5, "k"), ["x"], base_url=base)


# ---- the incremental import loop, with an in-memory store
class MemStore:
    def __init__(self):
        self.docs: dict[str, tuple[str, list]] = {}
        self.ensured = None

    def ensure_collection(self, name, dim, model): self.ensured = (name, dim, model)
    def doc_hashes(self, name): return {k: v[0] for k, v in self.docs.items()}
    def replace_doc(self, name, source, digest, chunks): self.docs[source] = (digest, chunks)
    def remove_doc(self, name, source): self.docs.pop(source, None)


def settings(tmp_path):
    return config.Settings("postgres://x", "kb", E5, str(tmp_path), None)


def fake_embed(texts): return [[1.0, 0.0, 0.0] for _ in texts]


def test_import_adds_updates_removes_and_skips_unchanged(tmp_path):
    (tmp_path / "katter.md").write_text("Katter jagar möss.")
    (tmp_path / "bilar.md").write_text("Bilar har motor.")
    st = MemStore(); s = settings(tmp_path); src = DirSource(str(tmp_path))
    r1 = run_import(st, s, src, fake_embed)["kb"]
    assert sorted(r1.added) == ["bilar.md", "katter.md"] and st.ensured == ("kb", DIM, E5.model)

    (tmp_path / "bilar.md").unlink()
    (tmp_path / "nytt.md").write_text("Ny bil.")
    (tmp_path / "katter.md").write_text("Katter jagar möss och fåglar.")
    r2 = run_import(st, s, src, fake_embed)["kb"]
    assert r2.added == ["nytt.md"] and r2.updated == ["katter.md"] and r2.removed == ["bilar.md"]
    r3 = run_import(st, s, src, fake_embed)["kb"]
    assert sorted(r3.unchanged) == ["katter.md", "nytt.md"] and not (r3.added or r3.updated or r3.removed)


def test_one_bad_file_is_reported_without_stopping_the_rest(tmp_path):
    (tmp_path / "ok.md").write_text("Hej.")
    (tmp_path / "bad.exe").write_bytes(b"x")
    r = run_import(MemStore(), settings(tmp_path), DirSource(str(tmp_path)), fake_embed)["kb"]
    assert r.added == ["ok.md"] and [f["name"] for f in r.failed] == ["bad.exe"]
    assert "Unsupported" in r.failed[0]["error"]


class LyingSource(DirSource):
    """Lists a small file but hands back far more than the cap: the size in the listing must not be trusted."""
    def list(self):
        yield Item("huge.md", 10)

    def read(self, name):
        return b"x" * (MAX_BYTES + 1)


def test_a_file_that_is_too_large_is_skipped_even_when_the_listing_lies(tmp_path):
    r = run_import(MemStore(), settings(tmp_path), LyingSource(str(tmp_path)), fake_embed)["kb"]
    assert r.failed == [{"name": "huge.md", "error": "TooLarge: File is larger than 50 MB"}]


def test_dir_source_reads_at_most_the_cap(tmp_path):
    big = tmp_path / "big.md"
    with open(big, "wb") as fh:
        fh.truncate(MAX_BYTES + 1000)
    assert len(DirSource(str(tmp_path)).read("big.md")) == MAX_BYTES + 1


def test_pdf_over_the_page_cap_and_text_over_the_character_cap_are_refused(monkeypatch):
    from importer import parse
    monkeypatch.setattr(parse, "MAX_PAGES", 0)
    with pytest.raises(TooComplex, match="more than 0 pages"):
        parse_document("a.pdf", make_pdf("x"))
    monkeypatch.setattr(parse, "MAX_PAGES", MAX_PAGES)
    monkeypatch.setattr(parse, "MAX_CHARS", 5)
    with pytest.raises(TooComplex, match="PDF text is larger"):
        parse_document("a.pdf", make_pdf("Hello Liivo"))
    with pytest.raises(TooComplex, match="Text is larger"):
        parse_document("a.txt", b"x" * 6)


def test_failures_show_our_own_messages_but_only_the_kind_of_any_other_error(tmp_path):
    class Boom(DirSource):
        def list(self):
            yield Item("a.md", 1)
            yield Item("b.exe", 1)
        def read(self, name):
            if name == "a.md":
                raise RuntimeError("could not connect to postgres://postgres:s3cret@10.0.0.5:5432/x")
            return b"x"
    r = run_import(MemStore(), settings(tmp_path), Boom(str(tmp_path)), fake_embed)["kb"]
    by = {f["name"]: f["error"] for f in r.failed}
    assert by["a.md"] == "RuntimeError"
    assert "s3cret" not in json.dumps(r.failed) and "10.0.0.5" not in json.dumps(r.failed)
    assert by["b.exe"].startswith("UnsupportedFile: Unsupported file type")


def test_dir_source_never_leaves_its_folder_or_follows_links(tmp_path):
    root = tmp_path / "docs"; root.mkdir()
    (root / "a.md").write_text("x")
    outside = tmp_path / "secret.txt"; outside.write_text("secret")
    os.symlink(outside, root / "link.md")
    src = DirSource(str(root))
    assert [i.name for i in src.list()] == ["a.md"]
    with pytest.raises(ValueError):
        src.read("../secret.txt")


# ---- settings
def test_settings_need_everything_and_name_the_missing_one():
    base = {"DATABASE_URL": "postgres://x", "EMBEDDING_PROVIDER": "berget", "EMBEDDING_MODEL": "m", "EMBEDDING_DIMENSION": "1024", "EMBEDDING_API_KEY": "k", "SOURCE_DIR": "/tmp"}
    assert config.load(base).collection == "default"
    for k in ("DATABASE_URL", "EMBEDDING_API_KEY", "EMBEDDING_MODEL"):
        with pytest.raises(config.ConfigError, match=k):
            config.load({kk: v for kk, v in base.items() if kk != k})
    with pytest.raises(config.ConfigError, match="Unsupported embedding provider"):
        config.load({**base, "EMBEDDING_PROVIDER": "nope"})
    with pytest.raises(config.ConfigError, match="SOURCE_S3_ENDPOINT"):
        config.load({k: v for k, v in base.items() if k != "SOURCE_DIR"})


def test_s3_settings_are_read_from_the_store_values():
    env = {"DATABASE_URL": "x", "EMBEDDING_PROVIDER": "mistral", "EMBEDDING_MODEL": "m", "EMBEDDING_DIMENSION": "1024", "EMBEDDING_API_KEY": "k",
           "SOURCE_S3_ENDPOINT": "http://files.internal:9000", "SOURCE_S3_BUCKET": "docs", "SOURCE_S3_ACCESS_KEY": "a", "SOURCE_S3_SECRET_KEY": "s"}
    s3 = config.load(env).s3
    assert (s3.endpoint, s3.bucket, s3.secure) == ("files.internal:9000", "docs", False)


# ---- PDFs are read in a separate process with limits
def test_pdf_is_read_in_a_separate_process(monkeypatch):
    import os
    seen = {}
    real = parse_pdf.__globals__["_pdf_to_text"]

    def spy(*a, **k):
        seen["pid"] = os.getpid()
        return real(*a, **k)

    monkeypatch.setattr("importer.parse._pdf_to_text", spy)
    assert "Hello Liivo" in parse_document("a.pdf", PDF)
    assert "pid" not in seen  # the work did not happen in this process


def test_a_pdf_that_takes_too_long_is_stopped():
    with pytest.raises(TooComplex, match="took too long"):
        parse_pdf(PDF, timeout=0)


def test_a_garbled_pdf_is_an_ordinary_error_with_only_its_kind(tmp_path):
    with pytest.raises(Exception) as e:
        parse_document("a.pdf", b"%PDF-1.4 this is not really a pdf")
    assert not isinstance(e.value, TooComplex)
    assert str(e.value).isidentifier()  # a class name, not parser text


def test_text_is_counted_as_it_is_produced(monkeypatch):
    from importer import parse
    monkeypatch.setattr(parse, "MAX_CHARS", 3)
    with pytest.raises(TooComplex, match="PDF text is larger"):
        parse_document("a.pdf", make_pdf("Hello Liivo"))


# ---- several collections: <collection>/<file>, unprefixed files are "default"
class MultiStore:
    def __init__(self):
        self.docs: dict[str, dict[str, str]] = {}
        self.ensured: list[str] = []

    def ensure_collection(self, name, dim, model): self.ensured.append(name); self.docs.setdefault(name, {})
    def doc_hashes(self, name): return dict(self.docs[name])
    def replace_doc(self, name, source, digest, chunks): self.docs[name][source] = digest
    def remove_doc(self, name, source): self.docs[name].pop(source, None)


def multi(tmp_path, names):
    return config.Settings("postgres://x", "default", E5, str(tmp_path), None, tuple(names))


def test_files_go_to_the_collection_named_by_their_prefix(tmp_path):
    (tmp_path / "hr").mkdir(); (tmp_path / "ops").mkdir()
    (tmp_path / "hr" / "policy.md").write_text("Semester.")
    (tmp_path / "ops" / "runbook.md").write_text("Starta om.")
    (tmp_path / "old.md").write_text("Gammalt.")  # no prefix: default
    (tmp_path / "other").mkdir(); (tmp_path / "other" / "x.md").write_text("Okänd.")  # not a collection: ignored
    st = MultiStore()
    res = run_import(st, multi(tmp_path, ["default", "hr", "ops"]), DirSource(str(tmp_path)), fake_embed)
    assert list(st.docs) == ["default", "hr", "ops"]
    assert list(st.docs["hr"]) == ["policy.md"] and list(st.docs["ops"]) == ["runbook.md"] and list(st.docs["default"]) == ["old.md"]
    assert res["hr"].added == ["policy.md"]
    out = summary(res)
    assert out["added"] == 3 and out["collections"]["hr"]["added"] == 1 and out["failed"] == []


def test_a_removed_file_is_removed_only_from_its_own_collection(tmp_path):
    (tmp_path / "hr").mkdir(); (tmp_path / "hr" / "a.md").write_text("A."); (tmp_path / "b.md").write_text("B.")
    st = MultiStore(); s = multi(tmp_path, ["default", "hr"]); src = DirSource(str(tmp_path))
    run_import(st, s, src, fake_embed)
    (tmp_path / "hr" / "a.md").unlink()
    res = run_import(st, s, src, fake_embed)
    assert res["hr"].removed == ["a.md"] and res["default"].unchanged == ["b.md"] and st.docs["hr"] == {}


def test_collections_setting_is_validated_and_always_has_default():
    base = {"EMBEDDING_PROVIDER": "mistral", "EMBEDDING_MODEL": "m", "EMBEDDING_DIMENSION": "5", "EMBEDDING_API_KEY": "k", "DATABASE_URL": "postgres://x", "SOURCE_DIR": "/tmp"}
    assert config.load({**base, "COLLECTIONS": "hr, ops"}).collections == ("default", "hr", "ops")
    assert config.load(base).collections == ()
    for bad in ("HR", "a b", "1x", "../x"):
        with pytest.raises(config.ConfigError):
            config.load({**base, "COLLECTIONS": bad})
    with pytest.raises(config.ConfigError):
        config.load({**base, "COLLECTIONS": ",".join(f"c{i}" for i in range(25))})

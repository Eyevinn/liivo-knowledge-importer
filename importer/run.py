import hashlib
import json
import sys
from dataclasses import dataclass, field

from . import config, embed as embed_mod
from .chunk import chunk_text
from .embed import EmbeddingError
from .parse import TooComplex, UnsupportedFile, parse_document
from .sources import DirSource, S3Source, Source, TooLarge, bounded
from .store import Chunk, Store


# Only errors whose text this code wrote are shown with their text. Anything else (a parser, S3 or the database can
# put paths, hosts or content in its message) is reduced to the kind of error.
_OWN_MESSAGES = (UnsupportedFile, TooLarge, TooComplex, EmbeddingError)


def describe(e: Exception) -> str:
    return f"{type(e).__name__}: {e}" if isinstance(e, _OWN_MESSAGES) else type(e).__name__


@dataclass
class Result:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    failed: list[dict] = field(default_factory=list)


def run_import(store: Store, settings: config.Settings, source: Source, embedder=None) -> Result:
    """Incremental by file hash: changed files re-indexed, removed files removed. One bad file never stops the rest."""
    embedder = embedder or (lambda texts: embed_mod.embed(settings.embedding, texts, "document"))
    col, emb = settings.collection, settings.embedding
    store.ensure_collection(col, emb.dimension, emb.model)
    existing = store.doc_hashes(col)
    res = Result()
    seen: set[str] = set()
    for item in source.list():
        seen.add(item.name)
        try:
            data = bounded(source.read(item.name))  # the listing's size is not trusted: the read itself is capped
            digest = hashlib.sha256(data).hexdigest()
            prev = existing.get(item.name)
            if prev == digest:
                res.unchanged.append(item.name)
                continue
            parts = chunk_text(parse_document(item.name, data))
            vectors = embedder(parts)
            store.replace_doc(col, item.name, digest, [Chunk(i, c, vectors[i]) for i, c in enumerate(parts)])
            (res.updated if prev else res.added).append(item.name)
        except Exception as e:  # noqa: BLE001 - reported per file, without content
            res.failed.append({"name": item.name, "error": describe(e)})
    for name in existing:
        if name not in seen:
            store.remove_doc(col, name)
            res.removed.append(name)
    return res


def main() -> int:
    try:
        settings = config.load()
    except config.ConfigError as e:
        print(json.dumps({"error": str(e)}))
        return 2
    try:
        source: Source = DirSource(settings.source_dir) if settings.source_dir else S3Source(settings.s3)  # type: ignore[arg-type]
        store = Store(settings.database_url)
        try:
            r = run_import(store, settings, source)
        finally:
            store.close()
    except Exception as e:  # noqa: BLE001 - only the kind of error, never its text (it can hold addresses)
        print(json.dumps({"error": type(e).__name__}))
        return 3
    # One summary line: counts and file names only, never document text, keys or connection strings.
    print(json.dumps({"added": len(r.added), "updated": len(r.updated), "removed": len(r.removed), "unchanged": len(r.unchanged), "failed": r.failed}))
    return 1 if r.failed else 0


if __name__ == "__main__":
    sys.exit(main())

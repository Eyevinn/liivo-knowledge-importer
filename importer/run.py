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


def _split(settings: config.Settings, name: str) -> tuple[str, str] | None:
    """(collection, file name inside it) for a source key, or None when the key belongs to no known collection."""
    if not settings.collections:
        return settings.collection, name  # single-collection mode: everything goes to one collection, names unchanged
    head, sep, rest = name.partition("/")
    if sep and rest:
        return (head, rest) if head in settings.collections else None
    return "default", name


def run_import(store: Store, settings: config.Settings, source: Source, embedder=None) -> dict[str, Result]:
    """Incremental by file hash, per collection: changed files re-indexed, removed files removed. One bad file never stops the rest."""
    embedder = embedder or (lambda texts: embed_mod.embed(settings.embedding, texts, "document"))
    emb = settings.embedding
    cols = list(settings.collections) or [settings.collection]
    items: dict[str, list[tuple[str, str]]] = {c: [] for c in cols}  # collection -> (key, name inside the collection)
    for item in source.list():
        target = _split(settings, item.name)
        if target and target[0] in items:
            items[target[0]].append((item.name, target[1]))
    results: dict[str, Result] = {}
    for col in cols:
        store.ensure_collection(col, emb.dimension, emb.model)
        existing = store.doc_hashes(col)
        res = results[col] = Result()
        seen: set[str] = set()
        for key, name in items[col]:
            seen.add(name)
            try:
                data = bounded(source.read(key))  # the listing's size is not trusted: the read itself is capped
                digest = hashlib.sha256(data).hexdigest()
                prev = existing.get(name)
                if prev == digest:
                    res.unchanged.append(name)
                    continue
                parts = chunk_text(parse_document(name, data))
                vectors = embedder(parts)
                store.replace_doc(col, name, digest, [Chunk(i, c, vectors[i]) for i, c in enumerate(parts)])
                (res.updated if prev else res.added).append(name)
            except Exception as e:  # noqa: BLE001 - reported per file, without content
                res.failed.append({"name": name, "error": describe(e)})
        for name in existing:
            if name not in seen:
                store.remove_doc(col, name)
                res.removed.append(name)
    return results


def summary(results: dict[str, Result]) -> dict:
    """Totals first (the shape older readers expect), then one entry per collection."""
    def counts(r: Result) -> dict:
        return {"added": len(r.added), "updated": len(r.updated), "removed": len(r.removed), "unchanged": len(r.unchanged), "failed": r.failed}
    total = Result()
    for r in results.values():
        total.added += r.added; total.updated += r.updated; total.removed += r.removed; total.unchanged += r.unchanged; total.failed += r.failed
    out = counts(total)
    if len(results) > 1:
        out["collections"] = {c: counts(r) for c, r in results.items()}
    return out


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
            results = run_import(store, settings, source)
        finally:
            store.close()
    except Exception as e:  # noqa: BLE001 - only the kind of error, never its text (it can hold addresses)
        print(json.dumps({"error": type(e).__name__}))
        return 3
    # One summary line: counts and file names only, never document text, keys or connection strings.
    out = summary(results)
    print(json.dumps(out))
    return 1 if out["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())

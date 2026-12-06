"""pgvector writes. The tables are the ones the Liivo Knowledge query service reads: keep the two in step."""
import re
from dataclasses import dataclass

import psycopg

_NAME = re.compile(r"^[a-z][a-z0-9_]{0,40}$")


def _ident(name: str) -> str:
    if not _NAME.match(name):
        raise ValueError("Invalid collection name")
    return name


def _vec(v: list[float]) -> str:
    return "[" + ",".join(repr(float(x)) for x in v) + "]"


@dataclass
class Chunk:
    ord: int
    content: str
    embedding: list[float]


class Store:
    def __init__(self, database_url: str):
        self.conn = psycopg.connect(database_url, autocommit=True, connect_timeout=15)

    def close(self) -> None:
        self.conn.close()

    def ensure_collection(self, name: str, dimension: int, model: str) -> None:
        t = _ident(name)
        c = self.conn
        c.execute("CREATE EXTENSION IF NOT EXISTS vector")
        c.execute("CREATE TABLE IF NOT EXISTS collections (name text PRIMARY KEY, model text NOT NULL, dimension int NOT NULL)")
        row = c.execute("SELECT model, dimension FROM collections WHERE name=%s", (t,)).fetchone()
        if row and (row[0] != model or row[1] != dimension):
            raise RuntimeError(f"Collection {t} uses {row[0]} ({row[1]}); changing model requires re-indexing")
        if not row:
            c.execute("INSERT INTO collections VALUES (%s,%s,%s)", (t, model, dimension))
        c.execute(f"CREATE TABLE IF NOT EXISTS {t}_docs (source text PRIMARY KEY, hash text NOT NULL)")
        c.execute(
            f"""CREATE TABLE IF NOT EXISTS {t}_chunks (
              id bigserial PRIMARY KEY, source text NOT NULL REFERENCES {t}_docs(source) ON DELETE CASCADE,
              ord int NOT NULL, content text NOT NULL, embedding vector({int(dimension)}) NOT NULL,
              tsv tsvector GENERATED ALWAYS AS (to_tsvector('swedish', content)) STORED)"""
        )
        c.execute(f"CREATE INDEX IF NOT EXISTS {t}_tsv ON {t}_chunks USING gin(tsv)")
        if dimension <= 2000:
            c.execute(f"CREATE INDEX IF NOT EXISTS {t}_vec ON {t}_chunks USING hnsw (embedding vector_cosine_ops)")

    def doc_hashes(self, name: str) -> dict[str, str]:
        t = _ident(name)
        return {r[0]: r[1] for r in self.conn.execute(f"SELECT source, hash FROM {t}_docs").fetchall()}

    def replace_doc(self, name: str, source: str, digest: str, chunks: list[Chunk]) -> None:
        t = _ident(name)
        with self.conn.transaction():
            self.conn.execute(f"DELETE FROM {t}_docs WHERE source=%s", (source,))
            self.conn.execute(f"INSERT INTO {t}_docs VALUES (%s,%s)", (source, digest))
            with self.conn.cursor() as cur:
                cur.executemany(
                    f"INSERT INTO {t}_chunks (source, ord, content, embedding) VALUES (%s,%s,%s,%s::vector)",
                    [(source, ch.ord, ch.content, _vec(ch.embedding)) for ch in chunks],
                )

    def remove_doc(self, name: str, source: str) -> None:
        self.conn.execute(f"DELETE FROM {_ident(name)}_docs WHERE source=%s", (source,))

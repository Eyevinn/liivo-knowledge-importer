"""Where documents come from: an S3-compatible bucket (MinIO in the workspace) or, for tests and local runs, a folder."""
import os
from dataclasses import dataclass
from typing import Iterator, Protocol

from .config import S3

MAX_BYTES = 50 * 1024 * 1024


class TooLarge(Exception):
    """The message is ours and safe to show."""


def bounded(data: bytes) -> bytes:
    # Sources read at most MAX_BYTES + 1, so a file that is bigger than its listing claims is still caught.
    if len(data) > MAX_BYTES:
        raise TooLarge(f"File is larger than {MAX_BYTES // (1024 * 1024)} MB")
    return data


@dataclass(frozen=True)
class Item:
    name: str
    size: int


class Source(Protocol):
    def list(self) -> Iterator[Item]: ...
    def read(self, name: str) -> bytes: ...  # at most MAX_BYTES + 1 bytes


class DirSource:
    def __init__(self, root: str):
        self.root = os.path.abspath(root)

    def list(self) -> Iterator[Item]:
        for base, _dirs, files in os.walk(self.root):
            for f in sorted(files):
                p = os.path.join(base, f)
                if os.path.islink(p):
                    continue  # never follow a link out of the folder
                yield Item(os.path.relpath(p, self.root).replace(os.sep, "/"), os.path.getsize(p))

    def read(self, name: str) -> bytes:
        p = os.path.abspath(os.path.join(self.root, name))
        if not p.startswith(self.root + os.sep):
            raise ValueError("Path outside the source folder")
        with open(p, "rb") as fh:
            return fh.read(MAX_BYTES + 1)


class S3Source:
    def __init__(self, cfg: S3):
        from minio import Minio

        self.cfg = cfg
        self.client = Minio(cfg.endpoint, access_key=cfg.access_key, secret_key=cfg.secret_key, secure=cfg.secure)

    def list(self) -> Iterator[Item]:
        for o in self.client.list_objects(self.cfg.bucket, prefix=self.cfg.prefix or None, recursive=True):
            if not o.is_dir:
                yield Item(o.object_name, o.size or 0)

    def read(self, name: str) -> bytes:
        res = self.client.get_object(self.cfg.bucket, name)
        try:
            return res.read(MAX_BYTES + 1)
        finally:
            res.close()
            res.release_conn()

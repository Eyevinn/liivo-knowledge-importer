"""Settings come from the workspace's parameter store, which the job runner injects as environment variables."""
import os
import re
from dataclasses import dataclass

EMBEDDING_BASE_URLS = {
    "berget": "https://api.berget.ai/v1",
    "mistral": "https://api.mistral.ai/v1",
    "openai": "https://api.openai.com/v1",
}


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class Embedding:
    provider: str
    model: str
    dimension: int
    api_key: str = ""

    @property
    def base_url(self) -> str:
        return EMBEDDING_BASE_URLS[self.provider]


@dataclass(frozen=True)
class S3:
    endpoint: str          # host:port, no scheme
    bucket: str
    access_key: str
    secret_key: str
    secure: bool = False   # in-cluster endpoints are plain HTTP
    prefix: str = ""


@dataclass(frozen=True)
class Settings:
    database_url: str
    collection: str
    embedding: Embedding
    source_dir: str | None
    s3: S3 | None
    # Set from COLLECTIONS: each collection is the first part of the file key (<collection>/<file>), and files without a
    # prefix belong to "default". Empty means the old single-collection mode: every file goes to `collection`.
    collections: tuple[str, ...] = ()


COLLECTION_NAME = re.compile(r"^[a-z][a-z0-9_]{0,40}$")
MAX_COLLECTIONS = 20


def _need(env: dict, key: str) -> str:
    v = env.get(key, "").strip()
    if not v:
        raise ConfigError(f"Missing setting {key}")
    return v


def load(env: dict | None = None) -> Settings:
    env = dict(os.environ) if env is None else env
    provider = _need(env, "EMBEDDING_PROVIDER")
    if provider not in EMBEDDING_BASE_URLS:
        raise ConfigError(f"Unsupported embedding provider {provider}")
    try:
        dimension = int(_need(env, "EMBEDDING_DIMENSION"))
    except ValueError:
        raise ConfigError("EMBEDDING_DIMENSION must be a number") from None
    if dimension <= 0:
        raise ConfigError("EMBEDDING_DIMENSION must be positive")
    source_dir = env.get("SOURCE_DIR", "").strip() or None
    s3 = None
    if not source_dir:
        endpoint = _need(env, "SOURCE_S3_ENDPOINT")
        s3 = S3(
            endpoint=endpoint.split("://", 1)[-1].rstrip("/"),
            bucket=_need(env, "SOURCE_S3_BUCKET"),
            access_key=_need(env, "SOURCE_S3_ACCESS_KEY"),
            secret_key=_need(env, "SOURCE_S3_SECRET_KEY"),
            secure=endpoint.startswith("https://"),
            prefix=env.get("SOURCE_S3_PREFIX", "").strip(),
        )
    collections: tuple[str, ...] = ()
    raw = env.get("COLLECTIONS", "").strip()
    if raw:
        names = [n.strip() for n in raw.split(",") if n.strip()]
        for n in names:
            if not COLLECTION_NAME.match(n):
                raise ConfigError("COLLECTIONS holds an invalid collection name")
        collections = tuple(dict.fromkeys(["default", *names]))  # always has default, no duplicates
        if len(collections) > MAX_COLLECTIONS:
            raise ConfigError(f"COLLECTIONS holds more than {MAX_COLLECTIONS} collections")
    return Settings(
        database_url=_need(env, "DATABASE_URL"),
        collection=env.get("COLLECTION", "default").strip() or "default",
        embedding=Embedding(provider, _need(env, "EMBEDDING_MODEL"), dimension, _need(env, "EMBEDDING_API_KEY")),
        source_dir=source_dir,
        s3=s3,
        collections=collections,
    )

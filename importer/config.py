"""Settings come from the workspace's parameter store, which the job runner injects as environment variables."""
import os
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
    return Settings(
        database_url=_need(env, "DATABASE_URL"),
        collection=env.get("COLLECTION", "default").strip() or "default",
        embedding=Embedding(provider, _need(env, "EMBEDDING_MODEL"), dimension, _need(env, "EMBEDDING_API_KEY")),
        source_dir=source_dir,
        s3=s3,
    )

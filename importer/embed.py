"""Embeddings over an OpenAI-style POST /embeddings (Berget, Mistral and OpenAI all offer one)."""
import json
import time
import urllib.error
import urllib.request

from .config import Embedding


class EmbeddingError(Exception):
    """Never carries the response body or the key."""


def _post(url: str, key: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"content-type": "application/json", "authorization": f"Bearer {key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as res:  # noqa: S310 (fixed https provider urls)
        return json.loads(res.read())


def embed(cfg: Embedding, texts: list[str], kind: str = "document", *, timeout: float = 60, retries: int = 3, base_url: str | None = None) -> list[list[float]]:
    if not texts:
        return []
    is_e5 = "e5" in cfg.model
    prefix = ("query: " if kind == "query" else "passage: ") if is_e5 else ""
    url = f"{base_url or cfg.base_url}/embeddings"
    out: list[list[float]] = []
    for i in range(0, len(texts), 64):
        batch = [prefix + t for t in texts[i : i + 64]]
        for attempt in range(retries + 1):
            try:
                data = _post(url, cfg.api_key, {"model": cfg.model, "input": batch}, timeout)
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                    time.sleep(min(2 ** attempt, 8))
                    continue
                raise EmbeddingError(f"Embedding provider {cfg.provider} returned {e.code}") from None
            except (urllib.error.URLError, TimeoutError):
                if attempt < retries:
                    time.sleep(min(2 ** attempt, 8))
                    continue
                raise EmbeddingError(f"Embedding provider {cfg.provider} did not answer") from None
        for item in sorted(data["data"], key=lambda d: d["index"]):
            vec = item["embedding"]
            if len(vec) != cfg.dimension:
                raise EmbeddingError(f"Embedding dimension {len(vec)} != configured {cfg.dimension}")
            out.append(vec)
    return out

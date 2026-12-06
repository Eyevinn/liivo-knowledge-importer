"""Paragraph-aware chunker: split on blank lines, long paragraphs on sentence ends, then hard-wrap."""
import re

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def chunk_text(text: str, max_chars: int = 1200, overlap: int = 150) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n{2,}", text.replace("\r\n", "\n")) if p.strip()]
    pieces: list[str] = []
    for p in paras:
        if len(p) <= max_chars:
            pieces.append(p)
            continue
        cur = ""
        for s in _SENTENCE_END.split(p):
            if len(s) > max_chars:
                if cur:
                    pieces.append(cur)
                    cur = ""
                step = max_chars - overlap
                for i in range(0, len(s), step):
                    pieces.append(s[i : i + max_chars])
            elif len((cur + " " + s).strip()) > max_chars:
                pieces.append(cur)
                cur = s
            else:
                cur = (cur + " " + s).strip()
        if cur:
            pieces.append(cur)

    chunks: list[str] = []
    cur = ""
    for p in pieces:
        if cur and len(cur) + len(p) + 2 > max_chars:
            chunks.append(cur)
            cur = (cur[-overlap:] + "\n\n" + p).strip()
            if len(cur) > max_chars:
                cur = p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return chunks

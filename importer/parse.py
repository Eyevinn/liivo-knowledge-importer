import io
from pypdf import PdfReader

TEXT_EXTENSIONS = (".txt", ".md", ".markdown", ".csv", ".json")
MAX_PAGES = 1000
MAX_CHARS = 10_000_000


class TooComplex(Exception):
    """The message is ours and safe to show."""


class UnsupportedFile(Exception):
    pass


def parse_document(name: str, data: bytes) -> str:
    lower = name.lower()
    if lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        if len(reader.pages) > MAX_PAGES:
            raise TooComplex(f"PDF has more than {MAX_PAGES} pages")
        parts: list[str] = []
        total = 0
        for page in reader.pages:  # stop as soon as the text gets too large, not after extracting everything
            text = (page.extract_text() or "").strip()
            total += len(text)
            if total > MAX_CHARS:
                raise TooComplex("PDF text is larger than 10 million characters")
            parts.append(text)
        return "\n\n".join(parts)
    if lower.endswith(TEXT_EXTENSIONS):
        text = data.decode("utf-8", errors="replace")
        if len(text) > MAX_CHARS:
            raise TooComplex("Text is larger than 10 million characters")
        return text
    raise UnsupportedFile(f"Unsupported file type: {name} (supported: pdf, txt, md, csv, json)")

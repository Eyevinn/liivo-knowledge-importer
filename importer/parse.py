import io
import multiprocessing as mp

from pypdf import PdfReader

TEXT_EXTENSIONS = (".txt", ".md", ".markdown", ".csv", ".json")
MAX_PAGES = 1000
MAX_CHARS = 10_000_000
PARSE_TIMEOUT_S = 120
PARSE_MEMORY_BYTES = 2 * 1024 * 1024 * 1024  # address space of the PDF process (enforced where the platform allows it, i.e. Linux)


class UnsupportedFile(Exception):
    pass


class TooComplex(Exception):
    """The message is ours and safe to show."""


def _pdf_to_text(data: bytes, max_pages: int, max_chars: int) -> str:
    reader = PdfReader(io.BytesIO(data))
    if len(reader.pages) > max_pages:
        raise TooComplex(f"PDF has more than {max_pages} pages")
    total = 0

    def visit(text, _cm, _tm, _font_dict, _font_size):
        # Counted as the text is produced, so one huge page stops here instead of after it has been built.
        nonlocal total
        total += len(text)
        if total > max_chars:
            raise TooComplex("PDF text is larger than 10 million characters")

    parts = [(page.extract_text(visitor_text=visit) or "").strip() for page in reader.pages]
    return "\n\n".join(parts)


def _worker(conn, data: bytes, max_pages: int, max_chars: int) -> None:
    try:
        try:
            import resource

            resource.setrlimit(resource.RLIMIT_AS, (PARSE_MEMORY_BYTES, PARSE_MEMORY_BYTES))
        except (ImportError, ValueError, OSError):
            pass  # not available here (for example macOS): the time limit still applies
        conn.send(("ok", _pdf_to_text(data, max_pages, max_chars)))
    except TooComplex as e:
        conn.send(("complex", str(e)))
    except MemoryError:
        conn.send(("complex", "PDF needs too much memory to read"))
    except Exception as e:  # noqa: BLE001 - only the kind of error, never its text
        conn.send(("error", type(e).__name__))
    finally:
        conn.close()


def parse_pdf(data: bytes, *, timeout: float | None = None) -> str:
    """
    PDFs come from outside, so they are read in a separate process with a time limit and a memory limit: a hostile or
    broken file can only cost its own process, which is killed when it takes too long or dies when it runs out of memory.
    """
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_worker, args=(child, data, MAX_PAGES, MAX_CHARS), daemon=True)
    proc.start()
    child.close()
    try:
        if not parent.poll(PARSE_TIMEOUT_S if timeout is None else timeout):
            raise TooComplex("PDF took too long to read")
        try:
            kind, payload = parent.recv()
        except (EOFError, OSError):  # the process died, for example by running out of memory
            raise TooComplex("PDF could not be read within its limits") from None
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join(5)
        parent.close()
    if kind == "ok":
        return payload
    if kind == "complex":
        raise TooComplex(payload)
    raise ValueError(payload)  # an ordinary parse error: only its kind reaches the summary


def parse_document(name: str, data: bytes) -> str:
    lower = name.lower()
    if lower.endswith(".pdf"):
        return parse_pdf(data)
    if lower.endswith(TEXT_EXTENSIONS):
        text = data.decode("utf-8", errors="replace")
        if len(text) > MAX_CHARS:
            raise TooComplex("Text is larger than 10 million characters")
        return text
    raise UnsupportedFile(f"Unsupported file type: {name} (supported: pdf, txt, md, csv, json)")

"""Read a contract from a .txt, .pdf or .docx file (#53).

The pipeline's offsets are character positions into one contract string, and the
light cleaner is length preserving, so those offsets stay valid all the way to
the clause register. Page and line information therefore cannot be written into
the text: inserting "[page 3]" would shift every offset after it. Instead
extraction returns the text *and* a page map - one ``PageSpan`` per page, giving
the half-open character range that page covers - so any offset can be turned
back into a page and line number afterwards (``locate``). That is what #54 needs
in order to print "page 4, line 12" beside a flagged clause.

    from src.ingest.documents import extract_document, locate

    document = extract_document("contracts/msa.pdf")
    document.text                      # the contract, one string
    locate(document, 18_432)           # (page, line) for a character offset

What each format can actually tell us:

* ``.pdf``   real page boundaries, taken from the PDF's own pages. Needs ``pypdf``.
             Scanned PDFs hold images, not text; there is no OCR here, so a PDF
             with no extractable text is an error rather than an empty contract.
* ``.docx``  no true pagination. Word decides where pages break when it renders,
             and the file records only explicit page breaks plus, if Word has
             saved the document at least once, where it last broke pages. Those
             are used when present, and reported as approximate.
* ``.txt``   no pages, unless the file uses form feeds, as some contract exports
             do.

The pre-2007 binary ``.doc`` format is deliberately not supported: reading it
needs either an abandoned dependency or a LibreOffice install on every machine
that runs the pipeline. A ``.doc`` file gets its own error telling the caller to
save it as .docx or PDF, rather than the generic "unsupported" message.

Every failure raises ``DocumentError`` carrying a message meant for the person
who passed the file, not a stack trace.
"""

import zipfile
from pathlib import Path
from typing import List, NamedTuple, Optional, Tuple
from xml.etree import ElementTree

import pandas as pd

SUPPORTED_SUFFIXES = (".txt", ".pdf", ".docx")

# Word's XML namespace, and a sentinel for "a page break happened here" that is
# kept out of the text itself.
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_PAGE_BREAK = "\x00page-break\x00"

# Typographic characters that PDF and Word files use where CUAD's training text
# has plain ASCII. Every entry is one character for one character, so applying
# this never moves an offset. Only text read from files goes through it; CUAD
# contracts arrive as JSON and are left exactly as the model was trained on.
_PUNCTUATION = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'",   # single quotes
    "′": "'", "´": "'", "ʼ": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"',   # double quotes
    "″": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-",   # dashes
    "—": "-", "―": "-", "−": "-",
    " ": " ", " ": " ", " ": " ", " ": " ",   # fixed spaces
    " ": " ", " ": "\n", " ": "\n",
})

# Ligatures cannot be expanded without changing length, so they are reported
# instead of rewritten.
_LIGATURES = "ﬀﬁﬂﬃﬄﬅﬆ"


class DocumentError(Exception):
    """A contract file could not be read, with a message the caller can show."""


class PageSpan(NamedTuple):
    """One page, as the half-open character range ``[start_char, end_char)``."""
    page_number: int
    start_char: int
    end_char: int


class ExtractedDocument(NamedTuple):
    """Contract text plus whatever location information the format carried.

    ``pages`` is empty when the format records no pagination; callers must handle
    a missing page number rather than inventing one. ``warnings`` holds anything a
    reviewer should know about the extraction, such as pages that came back empty
    or page numbers that are only approximate.
    """
    text: str
    pages: List[PageSpan]
    source_format: str
    warnings: List[str]

    @property
    def n_pages(self) -> int:
        return len(self.pages)


# --- locating an offset --------------------------------------------------------

def page_for_offset(pages, offset: int) -> Optional[int]:
    """Page number containing ``offset``, or None if the format has no pages."""
    for span in pages:
        if span.start_char <= offset < span.end_char:
            return span.page_number
    # An offset at the very end of the text belongs to the last page.
    if pages and offset >= pages[-1].end_char:
        return pages[-1].page_number
    return None


def locate(document: ExtractedDocument, offset: int) -> Tuple[Optional[int], int]:
    """Turn a character offset into ``(page, line)``, both 1-based.

    The line is counted within its page when the format has pages, because that
    is how a reviewer reads a printed contract. Without pages it is counted from
    the start of the document and the page is None.
    """
    if offset < 0 or offset > len(document.text):
        raise ValueError(f"offset {offset} is outside the document (0..{len(document.text)})")
    page = page_for_offset(document.pages, offset)
    base = 0
    if page is not None:
        base = next(s.start_char for s in document.pages if s.page_number == page)
    return page, document.text.count("\n", base, offset) + 1


def pages_frame(document: ExtractedDocument) -> pd.DataFrame:
    """Page map as a frame, for ``store.replace_pages``."""
    return pd.DataFrame(list(document.pages),
                        columns=["page_number", "start_char", "end_char"])


# --- assembling text from pieces ----------------------------------------------

def normalise_punctuation(text: str) -> str:
    """Map typographic punctuation to the ASCII the model was trained on.

    One character for one character, so every offset keeps its meaning. A PDF
    writes "Seller's" with a curly apostrophe where CUAD has a straight one; left
    alone, the same clause tokenises differently depending on which file format
    the contract arrived in, which is precisely what #53 is supposed to prevent.
    """
    normalised = text.translate(_PUNCTUATION)
    if len(normalised) != len(text):        # guard: a future entry changing length
        raise RuntimeError("punctuation normalisation changed text length; "
                           "source offsets would shift")
    return normalised


def _ligature_warning(text: str, name: str) -> List[str]:
    found = sorted({c for c in text if c in _LIGATURES})
    if not found:
        return []
    return [f"{name} contains typographic ligatures ({''.join(found)}); they are "
            f"left as they are, because expanding them would shift the character "
            f"offsets that locate each clause"]


def _assemble(pieces) -> Tuple[str, List[PageSpan]]:
    """Join text pieces, turning _PAGE_BREAK sentinels into page spans.

    Every page is made to end on a line boundary, so a line number counted inside
    a page can never run on into the next one. Page spans tile the text: page 1
    starts at 0, each page ends where the next begins, and the last ends at
    ``len(text)``.
    """
    text_parts, pages, start, offset = [], [], 0, 0
    for piece in pieces:
        if piece == _PAGE_BREAK:
            if offset > start and not text_parts[-1].endswith("\n"):
                text_parts.append("\n")
                offset += 1
            pages.append(PageSpan(len(pages) + 1, start, offset))
            start = offset
            continue
        if piece:
            text_parts.append(piece)
            offset += len(piece)
    text = "".join(text_parts)
    if pages and start < len(text):          # trailing text after the last break
        pages.append(PageSpan(len(pages) + 1, start, len(text)))
    return text, pages


# --- .txt ----------------------------------------------------------------------

def _extract_txt(path: Path) -> ExtractedDocument:
    raw = path.read_text(encoding="utf-8", errors="replace")
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    if not raw.strip():
        raise DocumentError(f"{path.name} contains only whitespace")
    if "\f" not in raw:
        return ExtractedDocument(raw, [], "txt", [])
    pieces = []
    for i, page_text in enumerate(raw.split("\f")):
        if i:
            pieces.append(_PAGE_BREAK)
        pieces.append(page_text)
    text, pages = _assemble(pieces + [_PAGE_BREAK])
    return ExtractedDocument(text, pages, "txt", [])


# --- .pdf ----------------------------------------------------------------------

def _extract_pdf(path: Path) -> ExtractedDocument:
    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise DocumentError(
            "reading PDF contracts needs the pypdf package: pip install pypdf"
        ) from error
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            # A PDF with only an owner password opens with an empty user password.
            if reader.decrypt("") == 0:
                raise DocumentError(
                    f"{path.name} is password protected; open it and save an "
                    f"unprotected copy, then pass that")
        page_texts = [(page.extract_text() or "") for page in reader.pages]
    except DocumentError:
        raise
    except (PdfReadError, OSError, ValueError) as error:
        raise DocumentError(f"{path.name} could not be read as a PDF: {error}") from error

    pieces, empty = [], []
    for number, page_text in enumerate(page_texts, start=1):
        page_text = page_text.replace("\r\n", "\n").replace("\r", "\n")
        if not page_text.strip():
            empty.append(number)
        pieces.append(page_text)
        pieces.append(_PAGE_BREAK)
    text, pages = _assemble(pieces)

    if not text.strip():
        raise DocumentError(
            f"{path.name} has {len(page_texts)} page(s) but no extractable text. "
            f"It is most likely a scan, and this pipeline does not run OCR. Pass a "
            f"text-based PDF, or a .docx export")
    warnings = []
    if empty:
        shown = ", ".join(str(n) for n in empty[:10]) + ("..." if len(empty) > 10 else "")
        warnings.append(f"{len(empty)} of {len(page_texts)} PDF page(s) had no "
                        f"extractable text (page {shown}); they may be scanned images")
    return ExtractedDocument(text, pages, "pdf", warnings)


# --- .docx ---------------------------------------------------------------------

def _docx_pieces(element, pieces):
    """Walk Word's XML in document order, collecting text and page breaks."""
    for child in element:
        tag = child.tag[len(_W):] if child.tag.startswith(_W) else child.tag
        if tag == "p":                       # paragraph: its runs, then a newline
            _docx_pieces(child, pieces)
            pieces.append("\n")
        elif tag == "t":
            pieces.append(child.text or "")
        elif tag == "tab":
            pieces.append("\t")
        elif tag == "br":
            pieces.append(_PAGE_BREAK if child.get(f"{_W}type") == "page" else "\n")
        elif tag == "cr":
            pieces.append("\n")
        elif tag == "lastRenderedPageBreak":
            pieces.append(_PAGE_BREAK)
        else:
            _docx_pieces(child, pieces)


def _extract_docx(path: Path, source_format: str = "docx") -> ExtractedDocument:
    try:
        with zipfile.ZipFile(path) as archive:
            document_xml = archive.read("word/document.xml")
    except KeyError as error:
        raise DocumentError(
            f"{path.name} is a zip file but not a Word document (it has no "
            f"word/document.xml inside)") from error
    except (zipfile.BadZipFile, OSError) as error:
        raise DocumentError(f"{path.name} could not be read as a .docx: {error}") from error

    try:
        root = ElementTree.fromstring(document_xml)
    except ElementTree.ParseError as error:
        raise DocumentError(f"{path.name} has damaged Word XML: {error}") from error

    pieces = []
    _docx_pieces(root, pieces)
    had_breaks = _PAGE_BREAK in pieces
    if had_breaks:
        pieces.append(_PAGE_BREAK)
    text, pages = _assemble(pieces)

    if not text.strip():
        raise DocumentError(
            f"{path.name} contains no text. If the contract is an image pasted "
            f"into Word, this pipeline cannot read it, as there is no OCR here")
    if had_breaks:
        warnings = [f"page numbers for {path.name} are approximate: Word stores "
                    f"only explicit and last-rendered page breaks, not true "
                    f"pagination"]
    else:
        warnings = [f"{path.name} records no page breaks, so flagged clauses will "
                    f"have a line number but no page number. Export to PDF if "
                    f"page numbers are needed"]
    return ExtractedDocument(text, pages, source_format, warnings)


# --- entry point ---------------------------------------------------------------

_EXTRACTORS = {".txt": _extract_txt, ".pdf": _extract_pdf, ".docx": _extract_docx}


def extract_document(path) -> ExtractedDocument:
    """Read a contract file into text plus a page map.

    Raises ``DocumentError`` for anything the caller should be told about: a
    missing or empty file, an unsupported extension, a password protected or
    scanned PDF, a damaged archive.
    """
    path = Path(path)
    if not path.exists():
        raise DocumentError(f"contract file not found: {path}")
    if not path.is_file():
        raise DocumentError(f"{path} is a directory, not a contract file")
    suffix = path.suffix.lower()
    if suffix == ".doc":
        # Worth its own message: .doc and .docx look alike, and the fix is one
        # 'Save As' away.
        raise DocumentError(
            f"{path.name} is in the old binary Word format (.doc), which is not "
            f"supported. Open it in Word, choose 'Save As', and save it as .docx "
            f"or PDF, then pass that file instead")
    if suffix not in _EXTRACTORS:
        shown = ", ".join(SUPPORTED_SUFFIXES)
        got = suffix or "no extension"
        raise DocumentError(
            f"cannot read {path.name}: {got} is not supported. Supported: {shown}")
    if path.stat().st_size == 0:
        raise DocumentError(f"{path.name} is empty (0 bytes)")
    document = _EXTRACTORS[suffix](path)
    # Applied centrally, and after the page map is built: the substitutions are
    # one character for one character, so every page span stays valid.
    text = normalise_punctuation(document.text)
    return document._replace(
        text=text, warnings=document.warnings + _ligature_warning(text, path.name))


def supported_file(path) -> bool:
    """Whether ``extract_document`` would accept this path's extension."""
    return Path(path).suffix.lower() in _EXTRACTORS

"""Extract searchable text from common contract upload formats."""

from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
from pathlib import Path


def extract_document_text(filename: str, content: bytes) -> str:
    """Extract text from TXT, searchable PDF, DOCX, or legacy DOC bytes.

    Legacy ``.doc`` files require the optional system ``antiword`` program.
    Scanned/image-only PDFs need OCR before their text can be classified.
    """
    suffix = Path(filename).suffix.lower()
    if suffix == ".txt":
        return content.decode("utf-8", errors="replace")

    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n\n".join(pages).strip()
        if not text:
            raise ValueError(
                "No selectable text was found in this PDF. It may be scanned; run OCR on it and upload the searchable PDF."
            )
        return text

    if suffix == ".docx":
        from docx import Document
        from docx.oxml import ns
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        document = Document(io.BytesIO(content))
        parts = []
        for element in document.element.body.iterchildren():
            if element.tag == ns.qn("w:p"):
                paragraph = Paragraph(element, document).text
                if paragraph.strip():
                    parts.append(paragraph)
            elif element.tag == ns.qn("w:tbl"):
                table = Table(element, document)
                for row in table.rows:
                    values = [cell.text.replace("\n", " ").strip() for cell in row.cells]
                    if any(values):
                        parts.append(" | ".join(values))
        text = "\n".join(parts).strip()
        if not text:
            raise ValueError("No text was found in this Word document.")
        return text

    if suffix == ".doc":
        antiword = shutil.which("antiword")
        if antiword is None:
            raise ValueError(
                "Legacy .doc files need the antiword utility. Install it (for example, `brew install antiword` on macOS), or save the document as .docx and upload that."
            )
        with tempfile.TemporaryDirectory(prefix="contract-doc-") as temp_dir:
            input_path = Path(temp_dir) / Path(filename).name
            input_path.write_bytes(content)
            result = subprocess.run(
                [antiword, str(input_path)], capture_output=True, timeout=60, check=False
            )
        if result.returncode != 0:
            detail = result.stderr.decode("utf-8", errors="replace").strip()
            raise ValueError(f"Could not extract text from this .doc file: {detail or 'antiword failed'}")
        text = result.stdout.decode("utf-8", errors="replace").strip()
        if not text:
            raise ValueError("No text was found in this Word document.")
        return text

    raise ValueError(f"Unsupported file type: {suffix or '(no extension)'}")

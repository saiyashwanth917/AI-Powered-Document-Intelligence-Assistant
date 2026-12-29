from io import BytesIO
from pathlib import Path

import fitz
from docx import Document
from pptx import Presentation


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx"}


def _pdf_pages(data: bytes):
    output = []
    with fitz.open(stream=data, filetype="pdf") as pdf:
        if pdf.is_encrypted and not pdf.authenticate(""):
            raise ValueError("The PDF is password-protected.")
        for page_no, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                output.append((f"Page {page_no}", text))
    return output


def _docx_paragraphs(data: bytes):
    doc = Document(BytesIO(data))
    parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    text = "\n".join(parts)
    return [("Document body", text)] if text.strip() else []


def _pptx_slides(data: bytes):
    prs = Presentation(BytesIO(data))
    output = []
    for slide_no, slide in enumerate(prs.slides, start=1):
        parts = []
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False) and shape.text.strip():
                parts.append(shape.text.strip())
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        text = "\n".join(parts).strip()
        if text:
            output.append((f"Slide {slide_no}", text))
    return output


def chunk_text(text: str, chunk_words: int = 220, overlap_words: int = 35):
    if chunk_words <= 0 or overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("Chunk size must be positive and overlap must be smaller than chunk size.")
    words = text.split()
    if not words:
        return []
    step = chunk_words - overlap_words
    chunks = []
    for start in range(0, len(words), step):
        piece = " ".join(words[start:start + chunk_words]).strip()
        if piece:
            chunks.append(piece)
        if start + chunk_words >= len(words):
            break
    return chunks


def extract_documents(uploaded_files):
    """Extract supported files into chunk records with source/location metadata."""
    records = []
    errors = []
    for uploaded in uploaded_files:
        filename = getattr(uploaded, "name", "uploaded file")
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            errors.append(f"{filename}: unsupported file type.")
            continue
        try:
            data = uploaded.getvalue()
            if not data:
                errors.append(f"{filename}: file is empty.")
                continue
            if suffix == ".pdf":
                sections = _pdf_pages(data)
            elif suffix == ".docx":
                sections = _docx_paragraphs(data)
            else:
                sections = _pptx_slides(data)

            if not sections:
                errors.append(f"{filename}: no extractable text found (scanned PDFs need OCR).")
                continue

            for location, text in sections:
                for chunk_no, chunk in enumerate(chunk_text(text), start=1):
                    records.append({
                        "source": filename,
                        "location": f"{location}, chunk {chunk_no}",
                        "text": chunk,
                    })
        except Exception as exc:
            errors.append(f"{filename}: {exc}")
    if not records and errors:
        raise ValueError("No documents could be processed. " + " ".join(errors))
    return records

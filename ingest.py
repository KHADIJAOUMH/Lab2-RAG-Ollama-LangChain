"""Extraction PDF et découpage par page, conformément au sujet."""
from io import BytesIO
from pathlib import Path
from typing import Iterator

from pypdf import PdfReader

CHUNK_SIZE = 160
OVERLAP = 32
MAX_BYTES = 25 * 1024 * 1024
MAX_PAGES = 500
MAX_PASSAGES = 3000


def chunks(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> Iterator[str]:
    """Fenêtres de mots; aucun chevauchement entre deux pages."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("size doit être positif et overlap compris entre 0 et size-1")
    words = text.split()
    step = size - overlap
    for start in range(0, len(words), step):
        yield " ".join(words[start:start + size])
        if start + size >= len(words):
            break


def extract_pdf(source: bytes | str | Path, filename: str | None = None):
    """Retourne des tuples (filename, page physique à partir de 1, passage)."""
    if isinstance(source, bytes):
        if len(source) > MAX_BYTES:
            raise ValueError("PDF trop volumineux (maximum 25 MiB).")
        buf = source
        name = filename or "document.pdf"
    else:
        path = Path(source)
        if path.stat().st_size > MAX_BYTES:
            raise ValueError("PDF trop volumineux (maximum 25 MiB).")
        buf = path.read_bytes()
        name = filename or path.name
    name = Path(name.replace("\\", "/")).name
    if not buf[:1024].lstrip().startswith(b"%PDF-"):
        raise ValueError("Le fichier fourni n'est pas un PDF.")
    reader = PdfReader(BytesIO(buf))
    if reader.is_encrypted:
        raise ValueError("Les PDF protégés par mot de passe ne sont pas pris en charge.")
    if len(reader.pages) > MAX_PAGES:
        raise ValueError("PDF trop long (maximum 500 pages).")
    rows = []
    for page_number, page in enumerate(reader.pages, 1):
        for passage in chunks(page.extract_text() or ""):
            rows.append((name, page_number, passage))
            if len(rows) > MAX_PASSAGES:
                raise ValueError("Trop de passages (maximum 3000). Divisez le PDF.")
    if not rows:
        raise ValueError("Aucun texte extractible. Utilisez un PDF avec texte sélectionnable (OCR si nécessaire).")
    return rows

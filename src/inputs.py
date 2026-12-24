"""Build the three input conditions for one document.

A  provided_text : text from the dataset's own JSON (PDF reader, or commercial OCR for scans)
B  our_ocr       : render each page to an image, then run an open-source OCR engine
C  image         : the page images themselves, sent straight to the VLM

All three use every page of the document (TAT-DQA docs have at most 3 pages),
so the conditions differ only in how the page content reaches the model.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

CONDITIONS = ("A", "B", "C")


def _doc_pdf(docs_dir: Path, uid: str) -> Path:
    return Path(docs_dir) / f"{uid}.pdf"


def _doc_json(docs_dir: Path, uid: str) -> Path:
    return Path(docs_dir) / f"{uid}.json"


# ---------- A: dataset-provided text ----------

def provided_text(docs_dir: Path, uid: str) -> str:
    """Join the dataset's blocks page by page, in reading order."""
    data = json.loads(_doc_json(docs_dir, uid).read_text(encoding="utf-8"))
    pages = data.get("pages", data if isinstance(data, list) else [])
    out = []
    for p_idx, page in enumerate(pages, start=1):
        blocks = sorted(page.get("blocks", []), key=lambda b: b.get("order", 0))
        lines = [b.get("text", "").strip() for b in blocks if b.get("text", "").strip()]
        out.append(f"[Page {p_idx}]\n" + "\n".join(lines))
    return "\n\n".join(out)


# ---------- page rendering (used by B and C) ----------

def render_pages(docs_dir: Path, uid: str, cache_dir: Path, dpi: int = 144) -> list[Path]:
    """Render each PDF page to PNG once and reuse the files."""
    import pymupdf  # PyMuPDF

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    with pymupdf.open(_doc_pdf(docs_dir, uid)) as doc:
        for i, page in enumerate(doc, start=1):
            out = cache_dir / f"{uid}_p{i}_{dpi}.png"
            if not out.exists():
                page.get_pixmap(dpi=dpi).save(out)
            paths.append(out)
    return paths


# ---------- B: our own OCR ----------

@lru_cache(maxsize=1)
def _paddle():
    from paddleocr import PaddleOCR  # optional, heavier but better on tables

    return PaddleOCR(use_angle_cls=False, lang="en", show_log=False)


def ocr_text(image_paths: list[Path], engine: str = "tesseract") -> str:
    out = []
    for i, img in enumerate(image_paths, start=1):
        if engine == "tesseract":
            import pytesseract
            from PIL import Image

            text = pytesseract.image_to_string(Image.open(img), config="--psm 6")
        elif engine == "paddle":
            result = _paddle().ocr(str(img), cls=False)
            lines = [line[1][0] for line in (result[0] or [])]
            text = "\n".join(lines)
        else:
            raise ValueError(f"unknown OCR engine: {engine}")
        out.append(f"[Page {i}]\n{text.strip()}")
    return "\n\n".join(out)


# ---------- one entry point ----------

def build_input(condition: str, docs_dir: Path, uid: str, cache_dir: Path,
                ocr_engine: str = "tesseract", dpi: int = 144) -> dict:
    """Return {"text": str|None, "images": [Path]} for the chosen condition."""
    if condition == "A":
        return {"text": provided_text(docs_dir, uid), "images": []}
    images = render_pages(docs_dir, uid, cache_dir, dpi=dpi)
    if condition == "B":
        cache = Path(cache_dir) / f"{uid}_{ocr_engine}_{dpi}.txt"
        if cache.exists():
            text = cache.read_text(encoding="utf-8")
        else:
            text = ocr_text(images, engine=ocr_engine)
            cache.write_text(text, encoding="utf-8")
        return {"text": text, "images": []}
    if condition == "C":
        return {"text": None, "images": images}
    raise ValueError(f"condition must be one of {CONDITIONS}")

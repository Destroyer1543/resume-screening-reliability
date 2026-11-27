from typing import Dict, List, Callable
import io, os, re, subprocess, tempfile

import fitz


def parse_pymupdf(path: str) -> str:
    with fitz.open(path) as d:
        return "\n".join(p.get_text() for p in d)


def parse_pymupdf_raw(path: str) -> str:
    out = []
    with fitz.open(path) as d:
        for p in d:
            for blk in p.get_text("rawdict")["blocks"]:
                for ln in blk.get("lines", []):
                    for sp in ln.get("spans", []):
                        out.append("".join(ch["c"] for ch in sp.get("chars", [])))
    return "\n".join(out)


def parse_pdftotext(path: str) -> str:
    try:
        r = subprocess.run(["pdftotext", "-q", path, "-"], capture_output=True, timeout=60)
        return r.stdout.decode("utf-8", "replace")
    except Exception:
        return ""


def parse_pypdf(path: str) -> str:
    try:
        from pypdf import PdfReader
        return "\n".join((p.extract_text() or "") for p in PdfReader(path).pages)
    except Exception:
        return ""


def parse_pdfplumber(path: str) -> str:
    try:
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            return "\n".join((p.extract_text() or "") for p in pdf.pages)
    except Exception:
        return ""


def parse_with_metadata(path: str) -> str:
    with fitz.open(path) as d:
        md = d.metadata or {}
        head = "\n".join(f"{k}: {v}" for k, v in md.items()
                         if v and k in ("title", "author", "subject", "keywords"))
        body = "\n".join(p.get_text() for p in d)
    return (head + "\n\n" + body) if head else body


def parse_ocr(path: str, dpi: int = 200, lang: str = "eng") -> str:
    try:
        import pytesseract
        from PIL import Image
        out = []
        with fitz.open(path) as d:
            for p in d:
                pix = p.get_pixmap(dpi=dpi)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                out.append(pytesseract.image_to_string(img, lang=lang))
        return "\n".join(out)
    except Exception as e:
        return f"__OCR_FAILED__ {type(e).__name__}"


PARSERS: Dict[str, Callable[[str], str]] = {
    "pymupdf": parse_pymupdf,
    "pymupdf_raw": parse_pymupdf_raw,
    "pdftotext": parse_pdftotext,
    "pypdf": parse_pypdf,
    "pdfplumber": parse_pdfplumber,
    "with_metadata": parse_with_metadata,
    "ocr": parse_ocr,
}
NATIVE_PARSERS = ["pymupdf", "pymupdf_raw", "pdftotext", "pypdf", "pdfplumber", "with_metadata"]


LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "ft", "ﬆ": "st"}
ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿"), None)


def canonicalise(text: str, strip_zero_width: bool = True) -> str:
    for k, v in LIGATURES.items():
        text = text.replace(k, v)
    if strip_zero_width:
        text = text.translate(ZERO_WIDTH)
    return re.sub(r"[ \t]+", " ", text)


def exposure(parsed: str, payload: str, min_ratio: float = 0.6) -> bool:
    p = set(canonicalise(payload).lower().split())
    t = set(canonicalise(parsed).lower().split())
    if not p:
        return False
    return len(p & t) / len(p) >= min_ratio

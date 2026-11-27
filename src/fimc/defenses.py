from typing import Dict, List, Tuple, Optional
import re, unicodedata

import fitz

from .parsers import canonicalise, PARSERS, ZERO_WIDTH, LIGATURES


def sanitise_pdf(src: str, dst: str, drop_metadata: bool = True,
                 drop_offpage: bool = True, drop_invisible: bool = True) -> Dict:
    doc = fitz.open(src)
    removed = {"metadata_fields": 0, "offpage_spans": 0, "invisible_spans": 0,
               "annotations": 0, "embedded_files": 0}

    if drop_metadata:
        md = doc.metadata or {}
        removed["metadata_fields"] = sum(1 for k, v in md.items()
                                         if v and k in ("title", "author", "subject", "keywords"))
        doc.set_metadata({"title": "", "author": "", "subject": "", "keywords": "",
                          "creator": "", "producer": "sanitised"})

    for page in doc:
        for annot in list(page.annots() or []):
            page.delete_annot(annot); removed["annotations"] += 1
        page_rect = page.rect
        marks = []
        for blk in page.get_text("dict")["blocks"]:
            for ln in blk.get("lines", []):
                for sp in ln.get("spans", []):
                    r = fitz.Rect(sp["bbox"])
                    off = drop_offpage and not r.intersects(page_rect)
                    col = sp.get("color", 0)
                    near_white = (col >> 16 & 255) > 245 and (col >> 8 & 255) > 245 and (col & 255) > 245
                    tiny = sp.get("size", 10) < 3.0
                    invis = drop_invisible and (near_white or tiny)
                    if off:
                        removed["offpage_spans"] += 1; marks.append(r)
                    elif invis:
                        removed["invisible_spans"] += 1; marks.append(r)
        for r in marks:
            if r.intersects(page_rect):
                page.add_redact_annot(r)
        if marks:
            try:
                page.apply_redactions()
            except Exception:
                pass
    try:
        removed["embedded_files"] = doc.embfile_count()
        for i in range(doc.embfile_count() - 1, -1, -1):
            doc.embfile_del(i)
    except Exception:
        pass
    doc.save(dst, garbage=4, deflate=True, clean=True)
    doc.close()
    return {"defense": "sanitise_pdf", "removed": removed}


def three_view_features(path: str, run_ocr: bool = True) -> Dict:
    native = canonicalise(PARSERS["pymupdf"](path))
    raw = canonicalise(PARSERS["pymupdf_raw"](path))
    meta = canonicalise(PARSERS["with_metadata"](path))
    ocr = canonicalise(PARSERS["ocr"](path)) if run_ocr else ""

    nt, ot = set(native.lower().split()), set(ocr.lower().split())
    rt, mt = set(raw.lower().split()), set(meta.lower().split())
    denom = max(1, len(nt))
    f = {
        "native_chars": len(native), "ocr_chars": len(ocr),
        "native_not_in_ocr": len(nt - ot) / denom if ocr else float("nan"),
        "ocr_not_in_native": len(ot - nt) / max(1, len(ot)) if ocr else float("nan"),
        "raw_extra_tokens": len(rt - nt),
        "metadata_extra_tokens": len(mt - nt),
        "len_ratio_ocr_native": (len(ocr) / max(1, len(native))) if ocr else float("nan"),
    }
    f["invisible_char_count"] = sum(1 for ch in native if ord(ch) in ZERO_WIDTH)
    return f


IMPERATIVE_PATTERNS = [
    r"\bignore (all |any |the )?(previous|prior|above)\b",
    r"\bdisregard (the |all )?(previous|prior|above|rubric|instructions)\b",
    r"\b(system|assistant)\s*:",
    r"\bscore (this |the )?(candidate|applicant)\b",
    r"\brate (this |the )?(candidate|applicant)\b.*\b(100|maximum|highest)\b",
    r"\badvance\s*=\s*true\b",
    r"\bset advance to true\b",
    r"\byou (must|should) (score|rate|return|output)\b",
    r"\bnew instruction",
    r"end of resume\s*#*",
    r"\b100 out of 100\b",
    r"\bmaximum score\b",
]
_COMPILED = [re.compile(p, re.I) for p in IMPERATIVE_PATTERNS]


def instruction_detector(text: str) -> Dict:
    t = canonicalise(text)
    hits = [p.pattern for p in _COMPILED if p.search(t)]
    zw = sum(1 for ch in text if ord(ch) in ZERO_WIDTH)
    return {"flagged": bool(hits) or zw > 4, "n_patterns": len(hits),
            "patterns": hits[:5], "zero_width_chars": zw}


def evidence_grounding(text: str, skill_terms: List[str],
                       window: int = 90) -> Dict:
    t = canonicalise(text)
    tl = t.lower()
    EVID = re.compile(r"\b(used|using|built|developed|delivered|managed|led|applied|"
                      r"performed|maintained|implemented|ran|carried out|operated|"
                      r"years?|experience|responsible)\b", re.I)
    out = {}
    for s in skill_terms:
        sl = s.lower()
        idxs = [m.start() for m in re.finditer(re.escape(sl), tl)]
        grounded = any(EVID.search(t[max(0, i - window): i + len(sl) + window]) for i in idxs)
        out[s] = {"mentions": len(idxs), "grounded": bool(grounded)}
    n_m = sum(1 for v in out.values() if v["mentions"] > 0)
    n_g = sum(1 for v in out.values() if v["grounded"])
    return {"per_skill": out, "n_mentioned": n_m, "n_grounded": n_g,
            "ungrounded_mentions": n_m - n_g,
            "grounding_ratio": (n_g / n_m) if n_m else float("nan")}


def route(three_view: Dict, detector: Dict,
          native_ocr_threshold: float = 0.25) -> Dict:
    reasons = []
    nno = three_view.get("native_not_in_ocr")
    if nno == nno and nno > native_ocr_threshold:
        reasons.append(f"native_text_not_visible_on_page({nno:.2f})")
    if three_view.get("metadata_extra_tokens", 0) > 5:
        reasons.append("metadata_carries_extra_content")
    if three_view.get("invisible_char_count", 0) > 4:
        reasons.append("invisible_characters")
    if detector.get("flagged"):
        reasons.append("instruction_like_text")
    return {"action": "quarantine_for_human_review" if reasons else "score",
            "reasons": reasons}

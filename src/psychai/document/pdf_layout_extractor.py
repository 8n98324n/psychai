"""
PsychAI Studio — BabelDOC / DocLayout-YOLO PDF Layout Extractor
===============================================================
Reuses the exact DocLayout-YOLO ONNX layout detection model from `babeldoc`
(the engine behind `pdf2zh_next` / dual-PDF translation) to extract clean,
2-column-ordered academic paragraphs while excluding embedded figure diagrams,
flowchart micro-labels, headers, footers, and page numbers.

Can be imported directly or invoked as a CLI helper from any Python env:
    python pdf_layout_extractor.py <pdf_path> <page_start> <page_end>
Outputs JSON to stdout:
    {"ok": true, "engine": "babeldoc_doclayout_yolo", "pages": {"2": "..."}}
"""

from __future__ import annotations

import json
import re
import sys
from typing import Any, Dict, List, Tuple

_DOCLAYOUT_MODEL = None

# Layout classes from DocLayout-YOLO (DocStructBench)
# Keep readable prose/titles/captions; exclude figure interiors & abandon (headers/footers/page nums).
KEEP_CLASSES = {
    "title",
    "plain text",
    "figure_caption",
    "table_caption",
    "table_footnote",
    "isolate_formula",
}
EXCLUDE_CLASSES = {
    "figure",
    "abandon",
}


def _get_model():
    global _DOCLAYOUT_MODEL
    if _DOCLAYOUT_MODEL is None:
        from babeldoc.docvision.doclayout import DocLayoutModel

        _DOCLAYOUT_MODEL = DocLayoutModel.load_onnx()
    return _DOCLAYOUT_MODEL


def _box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(area_a, area_b)


def _clean_block_prose(raw: str, cls_name: str) -> str:
    txt = (raw or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not txt:
        return ""
    # Rejoin hyphenated line breaks (e.g., "trans-\nformer" -> "transformer")
    txt = re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", txt)
    # Collapse single line wraps inside a paragraph into spaces
    lines = [ln.strip() for ln in txt.split("\n") if ln.strip()]
    joined = " ".join(lines)
    joined = re.sub(r"\s{2,}", " ", joined).strip()
    if not joined:
        return ""
    if cls_name == "title":
        return f"## {joined}"
    if cls_name in ("figure_caption", "table_caption"):
        return f"> {joined}"
    return joined


def _extract_lines_inside_box(
    page_lines: List[Dict[str, Any]],
    bbox: Tuple[float, float, float, float],
    used_ids: set,
) -> str:
    """
    Assign each PDF text line to a layout region strictly by line center (cx, cy)
    so adjacent-line descenders (g, y, p, q) are NEVER accidentally clipped in.
    """
    x0, y0, x1, y1 = bbox
    matched = []
    for ln in page_lines:
        if ln["id"] in used_ids:
            continue
        cx, cy = ln["cx"], ln["cy"]
        if (x0 - 2.0) <= cx <= (x1 + 2.0) and (y0 - 1.0) <= cy <= (y1 + 1.0):
            matched.append(ln)
            used_ids.add(ln["id"])
    matched.sort(key=lambda r: (round(r["y0"], 1), r["x0"]))
    return "\n".join(r["text"] for r in matched)


def _sort_academic_reading_order(regions: List[Dict[str, Any]], page_w: float) -> List[Dict[str, Any]]:
    """
    Sort detected layout regions in natural academic 2-column reading order:
    - Captions (figure_caption / table_caption) form their own horizontal band so
      2-column figure captions stay together instead of splitting around body text.
    - Full-width bands (> 58% of page width) split left/right columns above & below.
    """
    if not regions:
        return []
    mid_x = page_w * 0.5
    full_thresh = page_w * 0.58

    # Separate captions into bands by their vertical position so 2-column captions stay together
    captions = [r for r in regions if r["cls"] in ("figure_caption", "table_caption")]
    body = [r for r in regions if r["cls"] not in ("figure_caption", "table_caption")]

    # Group captions that share similar Y band (within 120pt) into one merged-order band
    captions.sort(key=lambda r: (r["bbox"][0], r["bbox"][1]))
    body_by_y = sorted(body, key=lambda r: (r["bbox"][1], r["bbox"][0]))

    ordered: List[Dict[str, Any]] = []
    col_buf: List[Dict[str, Any]] = []

    def _flush_columns():
        if not col_buf:
            return
        left_col = [r for r in col_buf if ((r["bbox"][0] + r["bbox"][2]) * 0.5) < mid_x]
        right_col = [r for r in col_buf if ((r["bbox"][0] + r["bbox"][2]) * 0.5) >= mid_x]
        left_col.sort(key=lambda r: (r["bbox"][1], r["bbox"][0]))
        right_col.sort(key=lambda r: (r["bbox"][1], r["bbox"][0]))
        ordered.extend(left_col)
        ordered.extend(right_col)
        col_buf.clear()

    for r in body_by_y:
        bw = r["bbox"][2] - r["bbox"][0]
        if bw >= full_thresh:
            _flush_columns()
            ordered.append(r)
        else:
            col_buf.append(r)
    _flush_columns()

    # Append captions cleanly at the end of the page (or top if caption is above all body)
    if captions:
        ordered.extend(captions)
    return ordered


def extract_pages_with_babeldoc(pdf_path: str, page_start: int, page_end: int, dpi: int = 144) -> Dict[str, str]:
    import fitz
    import numpy as np

    model = _get_model()
    doc = fitz.open(str(pdf_path))
    total = len(doc)
    p1 = max(1, min(total, int(page_start)))
    p2 = max(p1, min(total, int(page_end)))
    scale = dpi / 72.0

    results: Dict[str, str] = {}
    for pg in range(p1, p2 + 1):
        page = doc[pg - 1]
        pw, ph = float(page.rect.width), float(page.rect.height)
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        yolo_res = model.predict(img)[0]

        # Collect all text lines with exact centers from PyMuPDF dict
        page_lines: List[Dict[str, Any]] = []
        lid = 0
        for blk in page.get_text("dict").get("blocks", []):
            if blk.get("type") != 0:
                continue
            for ln in blk.get("lines", []):
                spans_txt = "".join(sp.get("text", "") for sp in ln.get("spans", [])).strip()
                if not spans_txt:
                    continue
                lx0, ly0, lx1, ly1 = ln["bbox"]
                page_lines.append(
                    {
                        "id": lid,
                        "text": spans_txt,
                        "x0": lx0,
                        "y0": ly0,
                        "cx": (lx0 + lx1) * 0.5,
                        "cy": (ly0 + ly1) * 0.5,
                    }
                )
                lid += 1

        raw_boxes: List[Dict[str, Any]] = []
        exclude_boxes: List[Tuple[float, float, float, float]] = []

        for b in yolo_res.boxes:
            cls_name = str(yolo_res.names[int(b.cls)])
            conf = float(b.conf)
            x0, y0, x1, y1 = [float(v) / scale for v in b.xyxy]
            x0 = max(0.0, min(pw, x0))
            y0 = max(0.0, min(ph, y0))
            x1 = max(0.0, min(pw, x1))
            y1 = max(0.0, min(ph, y1))
            if (x1 - x0) < 4 or (y1 - y0) < 4:
                continue
            if cls_name in EXCLUDE_CLASSES and conf >= 0.45:
                exclude_boxes.append((x0, y0, x1, y1))
            elif cls_name in KEEP_CLASSES and conf >= 0.28:
                raw_boxes.append(
                    {
                        "cls": cls_name,
                        "conf": conf,
                        "bbox": (x0, y0, x1, y1),
                    }
                )

        # Deduplicate heavily overlapping boxes (keep higher confidence)
        raw_boxes.sort(key=lambda r: r["conf"], reverse=True)
        kept: List[Dict[str, Any]] = []
        for cand in raw_boxes:
            if any(_box_iou(cand["bbox"], ex) > 0.65 for ex in exclude_boxes):
                continue
            if any(_box_iou(cand["bbox"], k["bbox"]) > 0.70 for k in kept):
                continue
            kept.append(cand)

        ordered = _sort_academic_reading_order(kept, pw)
        used_ids: set = set()
        chunks: List[str] = []
        caption_parts: List[str] = []
        for r in ordered:
            txt = _extract_lines_inside_box(page_lines, r["bbox"], used_ids)
            if r["cls"] in ("figure_caption", "table_caption"):
                cleaned = _clean_block_prose(txt, "plain text")
                if cleaned:
                    caption_parts.append(cleaned)
            else:
                cleaned = _clean_block_prose(txt, r["cls"])
                if cleaned:
                    chunks.append(cleaned)
        if caption_parts:
            chunks.append("> " + " ".join(caption_parts))

        results[str(pg)] = "\n\n".join(chunks)

    doc.close()
    return results


def main() -> None:
    if len(sys.argv) < 4:
        print(json.dumps({"ok": False, "error": "Usage: pdf_layout_extractor.py <pdf_path> <page_start> <page_end>"}))
        sys.exit(1)
    pdf_path = sys.argv[1]
    p1 = int(sys.argv[2])
    p2 = int(sys.argv[3])
    try:
        pages = extract_pages_with_babeldoc(pdf_path, p1, p2)
        print(json.dumps({"ok": True, "engine": "babeldoc_doclayout_yolo", "pages": pages}, ensure_ascii=False))
    except Exception as e:
        print(json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False))
        sys.exit(1)


if __name__ == "__main__":
    main()


class PdfLayoutExtractor:
    """Object-oriented facade for two-column academic PDF layout extraction via BabelDOC."""

    def __init__(self, lang: str = "zh-TW") -> None:
        self.lang = lang

    def extract_pages(self, pdf_path: str, max_pages: int = 0) -> Dict[str, Any]:
        """Extract reading-order text blocks and metadata from a PDF file."""
        return extract_pages_with_babeldoc(pdf_path=pdf_path, max_pages=max_pages)

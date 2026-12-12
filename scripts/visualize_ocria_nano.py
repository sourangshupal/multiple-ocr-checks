"""
OCRia-nano Visual Inspector
============================
Upload an image or PDF and run it through LlamaIndex's OCRia-nano — a 32M-param
CPU OCR/layout pipeline (line detector, script router, four recognizers and
LayoutNet with a table-grid head) — served through LiteParse. Everything runs
in-process on CPU; no API key, no server.

Model: https://huggingface.co/llamaindex/OCRia-nano (LiteParse code Apache-2.0,
model weights OCRia-nano Model License, Open RAIL-M based). The first run
downloads ~60 MB of models + ONNX Runtime (cached in ~/.cache/liteparse).

Usage:
    streamlit run scripts/visualize_ocria_nano.py
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import time
from pathlib import Path

import pymupdf as fitz
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

# Fixed colors for LiteParse's layout block kinds; unknown kinds get a
# stable hash-derived color.
KIND_COLORS = {
    "heading": (220, 20, 60),
    "paragraph": (30, 144, 255),
    "list_item": (255, 140, 0),
    "code": (0, 139, 139),
    "table": (34, 139, 34),
    "grid_fallback": (34, 139, 34),
    "merged_table": (34, 139, 34),
    "rule": (105, 105, 105),
    "figure": (148, 0, 211),
}
TABLE_KINDS = {"table", "grid_fallback", "merged_table"}
LINE_COLOR = (100, 149, 237)  # faint cornflower blue for text-item boxes
CELL_COLOR = (255, 99, 71)  # tomato for table cell grids

VIEWPORT_DPI = 72.0  # all LiteParse JSON bboxes live in a top-left 72-DPI viewport


# ---------------------------------------------------------------------------
# Model management + parser construction (cached)
# ---------------------------------------------------------------------------
def ocria_models_installed() -> bool:
    try:
        from liteparse import models

        return any(m.name == "ocria-nano" for m in models.list())
    except Exception:
        return False


def pull_ocria_models() -> None:
    from liteparse import models

    models.pull("ocria-nano", quiet=True)


@st.cache_resource(show_spinner=False)
def build_parser(
    output_format: str,
    backend: str,
    dpi: int,
    ocr: bool,
    keep_hf: bool,
    image_mode: str,
    max_pages: int,
):
    """Build a LiteParse parser. Cached per option combination."""
    try:
        from liteparse import LiteParse
    except ImportError as exc:
        raise RuntimeError('liteparse is not installed. Run: uv pip install -e ".[ocria]"') from exc
    return LiteParse(
        ocr_backend=backend,
        output_format=output_format,
        ocr_enabled=ocr,
        dpi=dpi,
        keep_headers_footers=keep_hf,
        image_mode=image_mode,
        max_pages=max_pages or None,
        extract_blocks=True,
        include_complexity=True,
        quiet=True,
    )


# ---------------------------------------------------------------------------
# PDF rendering (cached) — at the parse dpi so 72-DPI boxes align after scaling
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def render_pdf_page(pdf_bytes: bytes, page_idx: int, dpi: int) -> Image.Image:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    page = doc[page_idx]
    zoom = dpi / 72
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csRGB)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    doc.close()
    return img


@st.cache_data(show_spinner=False)
def count_pdf_pages(pdf_bytes: bytes) -> int:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    n = len(doc)
    doc.close()
    return n


# ---------------------------------------------------------------------------
# OCR processing — one JSON pass (structure) + one markdown pass (rendering)
# ---------------------------------------------------------------------------
def block_to_dict(block) -> dict:
    return dataclasses.asdict(block)


def page_to_dict(page, markdown: str) -> dict:
    """Convert a LiteParse page + its rendered markdown to a plain dict."""
    complexity = page.complexity
    needs_ocr = reasons = None
    column_count = ruled_tables = figure_count = None
    if complexity is not None:
        needs_ocr = complexity.needs_ocr
        reasons = list(complexity.reasons or [])
        if complexity.layout is not None:
            column_count = complexity.layout.column_count
            ruled_tables = complexity.layout.ruled_table_count
            figure_count = complexity.layout.figure_count
    return {
        "page_num": page.page_num,
        "width": page.width,
        "height": page.height,
        "markdown": markdown or "",
        "text": page.text or "",
        "needs_ocr": needs_ocr,
        "ocr_reasons": reasons,
        "column_count": column_count,
        "ruled_tables": ruled_tables,
        "figure_count": figure_count,
        "text_items": [
            {
                "text": item.text,
                "bbox": {"x": item.x, "y": item.y, "width": item.width, "height": item.height},
                "confidence": item.confidence,
                "font_name": item.font_name,
                "font_size": item.font_size,
            }
            for item in page.text_items
        ],
        "blocks": [block_to_dict(b) for b in (page.blocks or [])],
    }


def run_parse(file_bytes: bytes, parser_json, parser_md) -> tuple[list[dict], float]:
    """Two-pass parse: JSON for structure/blocks/confidence, markdown for rendering."""
    t0 = time.time()
    result_json = parser_json.parse(file_bytes)
    pages_json = list(result_json.pages)
    # Markdown pass — cheap on top of the OCR pass (born-digital) but a real
    # second render for scans; per-page markdown aligns with the JSON pages.
    result_md = parser_md.parse(file_bytes)
    md_by_num = {p.page_num: (p.markdown or "") for p in result_md.pages}
    elapsed = time.time() - t0
    return [page_to_dict(p, md_by_num.get(p.page_num, "")) for p in pages_json], elapsed


# ---------------------------------------------------------------------------
# Bounding-box overlay drawing
# ---------------------------------------------------------------------------
def _color_for_kind(kind: str) -> tuple[int, int, int]:
    if kind in KIND_COLORS:
        return KIND_COLORS[kind]
    h = int(hashlib.md5(kind.encode()).hexdigest(), 16)
    return (80 + h % 150, 80 + (h // 150) % 150, 80 + (h // 22500) % 150)


def _rect_to_px(bbox: dict, scale: float, w: int, h: int) -> tuple[int, int, int, int] | None:
    if not bbox:
        return None
    x0 = int(bbox["x"] * scale)
    y0 = int(bbox["y"] * scale)
    x1 = int((bbox["x"] + bbox["width"]) * scale)
    y1 = int((bbox["y"] + bbox["height"]) * scale)
    x0, x1 = sorted((max(0, min(x0, w - 1)), max(0, min(x1, w - 1))))
    y0, y1 = sorted((max(0, min(y0, h - 1)), max(0, min(y1, h - 1))))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return x0, y0, x1, y1


def draw_layout(
    pil_image: Image.Image,
    page: dict,
    dpi: int,
    show_lines: bool = True,
    show_labels: bool = True,
    show_cells: bool = True,
) -> Image.Image:
    """
    Overlay layout blocks (color-coded by kind, reading-order index), text-item
    line boxes (faint blue) and table cell grids (tomato). LiteParse boxes are
    in a 72-DPI top-left viewport; we scale by dpi/72 to the rendered image.
    """
    img = pil_image.convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size
    scale = dpi / VIEWPORT_DPI
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    if show_lines:
        for item in page["text_items"]:
            rect = _rect_to_px(item["bbox"], scale, w, h)
            if rect:
                draw.rectangle(rect, outline=LINE_COLOR, width=1)

    for idx, block in enumerate(page["blocks"]):
        color = _color_for_kind(block["kind"])
        rect = _rect_to_px(block["bbox"], scale, w, h)
        if not rect:
            continue
        draw.rectangle(rect, outline=color, width=3)

        if show_cells and block["kind"] in TABLE_KINDS:
            for cell in block.get("header") or []:
                cell_rect = _rect_to_px(cell.get("bbox"), scale, w, h)
                if cell_rect:
                    draw.rectangle(cell_rect, outline=CELL_COLOR, width=1)
            for row in block.get("rows") or []:
                for cell in row:
                    cell_rect = _rect_to_px(cell.get("bbox"), scale, w, h)
                    if cell_rect:
                        draw.rectangle(cell_rect, outline=CELL_COLOR, width=1)

        if show_labels:
            label = f"{idx + 1}: {block['kind']}"
            if block["kind"] == "heading" and block.get("level"):
                label += f" h{block['level']}"
            tx, ty = rect[0] + 3, max(0, rect[1] - 12)
            if font:
                draw.text((tx, ty), label, fill=color, font=font)
    return img


# ---------------------------------------------------------------------------
# Session-state helpers
# ---------------------------------------------------------------------------
def _init_state() -> None:
    defaults = {
        "ocria_file_name": "",
        "ocria_file_bytes": b"",
        "ocria_is_pdf": False,
        "ocria_results": None,  # list[dict] once processed
        "ocria_elapsed": 0.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ---------------------------------------------------------------------------
# Per-page detail tabs (shared by PDF and single-image flows)
# ---------------------------------------------------------------------------
def show_page_tabs(page: dict) -> None:
    tabs = st.tabs(["📝 Markdown", "📄 Text", "📏 Text Items", "🧱 Blocks", "🔧 JSON"])
    with tabs[0]:
        if page["markdown"]:
            st.markdown(page["markdown"])
        else:
            st.info("No markdown for this page.")
    with tabs[1]:
        st.text(page["text"] or "No text for this page.")
    with tabs[2]:
        if not page["text_items"]:
            st.info("No text items.")
        else:
            rows = [
                {
                    "#": i + 1,
                    "text": item["text"],
                    "conf": round(item["confidence"], 3)
                    if item["confidence"] is not None
                    else None,
                    "font": f"{item['font_name']} {item['font_size'] or ''}".strip(),
                    "bbox": [round(v, 1) for v in item["bbox"].values()],
                }
                for i, item in enumerate(page["text_items"])
            ]
            st.dataframe(rows, width="stretch", hide_index=True)
    with tabs[3]:
        if not page["blocks"]:
            st.info("No layout blocks.")
        else:
            rows = []
            for i, b in enumerate(page["blocks"]):
                cells = 0
                if b["kind"] in TABLE_KINDS:
                    cells = len(b.get("header") or []) + sum(len(r) for r in (b.get("rows") or []))
                rows.append(
                    {
                        "order": i + 1,
                        "kind": b["kind"],
                        "detail": f"h{b['level']}"
                        if b.get("level")
                        else (f"{cells} cells" if cells else ""),
                        "text": (b["text"][:120] + "…")
                        if len(b["text"] or "") > 120
                        else b["text"],
                    }
                )
            st.dataframe(rows, width="stretch", hide_index=True)
            for i, b in enumerate(page["blocks"]):
                if b["kind"] in TABLE_KINDS and (b.get("rows") or b.get("header")):
                    with st.expander(f"Table block {i + 1} — {len(b.get('rows') or [])} row(s)"):
                        header = [c["text"] for c in (b.get("header") or [])]
                        rows_text = [[c["text"] for c in row] for row in (b.get("rows") or [])]
                        if header:
                            st.markdown("| " + " | ".join(header) + " |")
                            st.markdown("|" + "---|" * len(header))
                        for row in rows_text:
                            st.markdown("| " + " | ".join(row) + " |")
    with tabs[4]:
        st.code(json.dumps(page, indent=2, ensure_ascii=False), language="json")


def page_stats_caption(page: dict) -> str:
    items = page["text_items"]
    confs = [i["confidence"] for i in items if i["confidence"] is not None]
    avg_conf = sum(confs) / len(confs) if confs else None
    parts = [
        f"**Blocks:** {len(page['blocks'])}",
        f"**Items:** {len(items)}",
        f"**Columns:** {page['column_count'] if page['column_count'] is not None else '—'}",
        f"**Tables:** {page['ruled_tables'] if page['ruled_tables'] is not None else '—'}",
    ]
    if avg_conf is not None:
        parts.append(f"**Avg OCR conf:** {avg_conf:.2f}")
    if page["needs_ocr"] is not None:
        parts.append(f"**Needs OCR:** {'yes' if page['needs_ocr'] else 'no'}")
    if page["ocr_reasons"]:
        parts.append(f"**Reasons:** {', '.join(page['ocr_reasons'])}")
    return "  |  ".join(parts)


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="OCRia-nano Inspector", layout="wide")
    _init_state()

    st.sidebar.title("OCRia-nano Settings")

    # ── Model package (one-time ~60 MB pull) ─────────────────────────────────
    if not ocria_models_installed():
        st.sidebar.warning("OCRia-nano models not downloaded yet.")
        if st.sidebar.button("⬇️ Download models (~60 MB)", width="stretch"):
            with st.spinner("Downloading OCRia-nano models + ONNX Runtime…"):
                pull_ocria_models()
            st.sidebar.success("Models installed.")
            st.rerun()
        st.sidebar.caption("The app needs the models before parsing.")

    backend = st.sidebar.selectbox(
        "OCR backend",
        options=["ocria-nano", "tesseract"],
        index=0,
        help="OCRia-nano is LiteParse's own CPU model package (default once pulled).",
    )
    ocr = st.sidebar.checkbox("OCR enabled", value=True)
    keep_hf = st.sidebar.checkbox("Keep page headers/footers", value=False)
    image_mode = st.sidebar.selectbox(
        "Markdown image mode",
        options=["placeholder", "off", "embed"],
        index=0,
        help="How embedded images appear in the markdown output.",
    )
    dpi = st.sidebar.slider(
        "Render DPI",
        min_value=150,
        max_value=300,
        value=250,
        step=50,
        help="OCRia-nano default is 250; boxes scale to this DPI in the overlay.",
    )
    max_pages = st.sidebar.number_input("Max pages (0 = all)", min_value=0, max_value=1000, value=0)
    show_lines = st.sidebar.checkbox("Show line boxes", value=True)
    show_labels = st.sidebar.checkbox("Show block labels", value=True)
    show_cells = st.sidebar.checkbox("Show table cell grids", value=True)

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Runs fully locally on CPU via [LiteParse](https://github.com/run-llama/liteparse) "
        "+ [OCRia-nano](https://huggingface.co/llamaindex/OCRia-nano)."
    )

    st.title("OCRia-nano Inspector")
    st.caption(
        "32M-param CPU parsing pipeline: line detection, script-routed recognition, "
        "LayoutNet layout classes and table grids — no API key, no server"
    )

    uploaded = st.file_uploader(
        "Upload an image or PDF",
        type=["pdf", "png", "jpg", "jpeg", "bmp", "tiff", "webp"],
    )
    if uploaded is None:
        st.info("Upload a file to begin.")
        return

    if uploaded.name != st.session_state.ocria_file_name:
        st.session_state.ocria_file_name = uploaded.name
        st.session_state.ocria_file_bytes = uploaded.read()
        st.session_state.ocria_results = None
        st.session_state.ocria_elapsed = 0.0

    file_bytes = st.session_state.ocria_file_bytes
    is_pdf = uploaded.type == "application/pdf" or uploaded.name.lower().endswith(".pdf")
    st.session_state.ocria_is_pdf = is_pdf

    parser_json = build_parser("json", backend, dpi, ocr, keep_hf, image_mode, max_pages)
    parser_md = build_parser("markdown", backend, dpi, ocr, keep_hf, image_mode, max_pages)

    # ── PDF ──────────────────────────────────────────────────────────────────
    if is_pdf:
        total_pages = count_pdf_pages(file_bytes)
        st.success(f"Loaded {uploaded.name} — {total_pages} page(s)")

        cols = st.columns(min(4, total_pages))
        for i in range(min(4, total_pages)):
            with cols[i % 4]:
                st.image(render_pdf_page(file_bytes, i, dpi), width="stretch")
        if total_pages > 4:
            st.caption(f"... and {total_pages - 4} more page(s)")

        if st.button("🚀 Run OCR", type="primary", width="stretch"):
            with st.spinner("Parsing with OCRia-nano…"):
                try:
                    results, elapsed = run_parse(file_bytes, parser_json, parser_md)
                    st.session_state.ocria_results = results
                    st.session_state.ocria_elapsed = elapsed
                except Exception as exc:
                    st.error(f"Parse failed: {exc}")

        if not st.session_state.ocria_results:
            return

        results = st.session_state.ocria_results
        st.markdown("---")

        need_ocr = sum(1 for p in results if p["needs_ocr"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Pages", len(results))
        c2.metric("Need OCR", need_ocr)
        c3.metric("Wall time", f"{st.session_state.ocria_elapsed:.1f}s")
        c4.metric(
            "Blocks / Items",
            f"{sum(len(p['blocks']) for p in results)} / "
            f"{sum(len(p['text_items']) for p in results)}",
        )

        left_col, right_col = st.columns([1, 2])
        with left_col:
            st.markdown("#### Page")
            page_options = list(range(len(results)))
            if len(results) <= 20:
                page_idx = st.radio(
                    "Select page",
                    options=page_options,
                    format_func=lambda p: f"Page {p + 1}",
                    label_visibility="collapsed",
                )
            else:
                page_idx = st.selectbox(
                    "Select page",
                    options=page_options,
                    format_func=lambda p: f"Page {p + 1}",
                    label_visibility="collapsed",
                )
            page = results[page_idx]
            st.caption(page_stats_caption(page))
            show_page_tabs(page)

        with right_col:
            pil_img = render_pdf_page(file_bytes, page_idx, dpi)
            annotated = draw_layout(pil_img, page, dpi, show_lines, show_labels, show_cells)
            st.image(
                annotated,
                width="stretch",
                caption=f"{len(page['blocks'])} block(s), {len(page['text_items'])} text item(s)",
            )
            legend = "  ·  ".join(
                f"■ {kind}" for kind in dict.fromkeys(b["kind"] for b in page["blocks"])
            )
            if legend:
                st.caption(legend)

        combined_md = "\n\n---\n\n".join(
            f"## Page {i + 1}\n\n{p['markdown']}" for i, p in enumerate(results)
        )
        st.markdown("---")
        st.markdown("#### Combined Markdown Output")
        st.markdown(combined_md)

        stem = Path(uploaded.name).stem
        d1, d2 = st.columns(2)
        d1.download_button(
            "📥 Download Markdown (.md)",
            data=combined_md,
            file_name=f"{stem}_ocria_nano.md",
            mime="text/markdown",
            width="stretch",
        )
        d2.download_button(
            "📥 Download JSON (.json)",
            data=json.dumps(results, indent=2, ensure_ascii=False),
            file_name=f"{stem}_ocria_nano.json",
            mime="application/json",
            width="stretch",
        )

    # ── Single image ─────────────────────────────────────────────────────────
    else:
        image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        col1, col2 = st.columns([1, 1])
        with col1:
            st.image(image, caption="Uploaded image", width="stretch")
        with col2:
            st.write(f"**Name:** {uploaded.name}")
            st.write(f"**Size:** {image.size[0]}×{image.size[1]} px")

        if st.button("🚀 Run OCR", type="primary", width="stretch"):
            with st.spinner("Parsing with OCRia-nano…"):
                try:
                    results, elapsed = run_parse(file_bytes, parser_json, parser_md)
                    st.session_state.ocria_results = results
                    st.session_state.ocria_elapsed = elapsed
                except Exception as exc:
                    st.error(f"Parse failed: {exc}")

        if not st.session_state.ocria_results:
            return

        page = st.session_state.ocria_results[0]
        st.success(f"✅ Parse completed in {st.session_state.ocria_elapsed:.1f}s")
        st.caption(page_stats_caption(page))
        if page["ocr_reasons"]:
            st.caption(f"_Reasons: {', '.join(page['ocr_reasons'])}_")

        annotated = draw_layout(image, page, dpi, show_lines, show_labels, show_cells)
        st.image(
            annotated,
            width="stretch",
            caption=f"{len(page['blocks'])} block(s), {len(page['text_items'])} text item(s)",
        )

        show_page_tabs(page)

        stem = Path(uploaded.name).stem
        d1, d2, d3 = st.columns(3)
        d1.download_button(
            "📥 Markdown",
            data=page["markdown"],
            file_name=f"{stem}_ocria_nano.md",
            mime="text/markdown",
            width="stretch",
        )
        d2.download_button(
            "📥 Text",
            data=page["text"],
            file_name=f"{stem}_ocria_nano.txt",
            mime="text/plain",
            width="stretch",
        )
        d3.download_button(
            "📥 JSON",
            data=json.dumps(page, indent=2, ensure_ascii=False),
            file_name=f"{stem}_ocria_nano.json",
            mime="application/json",
            width="stretch",
        )

    st.markdown("---")
    st.caption(
        "Powered by [llamaindex/OCRia-nano](https://huggingface.co/llamaindex/OCRia-nano) "
        "(LiteParse Apache-2.0, weights Open RAIL-M based) | Runs on CPU via ONNX Runtime"
    )


if __name__ == "__main__":
    main()

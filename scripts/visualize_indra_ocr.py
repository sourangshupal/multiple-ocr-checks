"""
Indra OCR Visual Inspector
===========================
Upload an image or PDF and run it through Indra OCR
(datalab-to/indra-ocr) — a CPU-only ONNX pipeline with layout blocks,
per-line boxes, confidences and reading order. Everything runs in-process;
no API key, no server. The first run downloads ~114 MB of models from
Hugging Face (cached afterwards).

Model: https://huggingface.co/datalab-to/indra-ocr (code Apache-2.0,
model weights modified OpenRAIL-M).

Usage:
    streamlit run scripts/visualize_indra_ocr.py
"""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import time
from pathlib import Path

import pymupdf as fitz
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

PDF_TYPES = {"application/pdf"}

# Fixed colors for Indra's layout block labels; unknown labels get a
# stable hash-derived color.
LABEL_COLORS = {
    "Text": (30, 144, 255),
    "Section-Header": (220, 20, 60),
    "Page-Header": (105, 105, 105),
    "Page-Footer": (105, 105, 105),
    "List-Group": (255, 140, 0),
    "Table": (34, 139, 34),
    "Caption": (148, 0, 211),
    "Footnote": (218, 112, 214),
    "Table-Of-Contents": (0, 139, 139),
    "Form": (184, 134, 11),
}
LINE_COLOR = (100, 149, 237)  # faint cornflower blue for line boxes


# ---------------------------------------------------------------------------
# Model loading (cached)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading Indra OCR models (first run downloads ~114 MB)…")
def load_converter(mode: str, math: bool, furniture: bool, dpi: int, threads: int):
    """Load the Indra OCR converter. Cached per option combination."""
    try:
        import indra_ocr
    except ImportError as exc:
        raise RuntimeError('indra-ocr is not installed. Run: uv pip install -e ".[indra]"') from exc
    return indra_ocr.load(threads=threads, mode=mode, math=math, furniture=furniture, dpi=dpi)


# ---------------------------------------------------------------------------
# PDF rendering (cached) — must match the converter dpi for bbox alignment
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
# OCR processing
# ---------------------------------------------------------------------------
def page_to_dict(page) -> dict:
    """Convert an indra_ocr Page dataclass to a plain JSON-safe dict."""
    return {
        "markdown": page.markdown or "",
        "text": page.text or "",
        "source": page.source,
        "note": page.note or "",
        "rotation": page.rotation,
        "skew": page.skew,
        "vertical": page.vertical,
        "timings": dict(page.timings),
        "lines": [
            {"box": [float(v) for v in line.box], "text": line.text, "conf": float(line.conf)}
            for line in page.lines
        ],
        "blocks": [
            {
                "label": b.get("label", ""),
                "bbox": [float(v) for v in b.get("bbox", [])],
                "text": b.get("text", ""),
            }
            for b in (page.blocks or [])
        ],
    }


def run_ocr(
    file_bytes: bytes,
    suffix: str,
    converter,
    total_pages: int,
    progress_bar,
    status_box,
) -> list[dict]:
    """
    Run Indra OCR on an uploaded file. Indra's convert() takes a file path,
    so the upload is written to a temp file first. Yields one result dict
    per page in reading order.
    """
    results: list[dict] = []
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(file_bytes)
        tmp.flush()
        # convert() yields (page_index, Page) tuples, already in page order
        for page_idx, page in converter.convert(tmp.name):
            status_box.write(f"⏳ Processing page {page_idx + 1} of {total_pages}…")
            results.append(page_to_dict(page))
            progress_bar.progress((page_idx + 1) / max(1, total_pages))
    return results


# ---------------------------------------------------------------------------
# Bounding-box overlay drawing
# ---------------------------------------------------------------------------
def _color_for_label(label: str) -> tuple[int, int, int]:
    if label in LABEL_COLORS:
        return LABEL_COLORS[label]
    h = int(hashlib.md5(label.encode()).hexdigest(), 16)
    return (80 + h % 150, 80 + (h // 150) % 150, 80 + (h // 22500) % 150)


def draw_layout(
    pil_image: Image.Image,
    blocks: list[dict],
    lines: list[dict],
    show_lines: bool = True,
    show_labels: bool = True,
) -> Image.Image:
    """
    Overlay layout blocks (color-coded by label, reading-order index) and
    line boxes (faint blue) on the page image. Boxes are in image pixels,
    so the image must be rendered at the same dpi the converter used.
    """
    img = pil_image.convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    def _clamp(box: list[float]) -> tuple[int, int, int, int] | None:
        if len(box) != 4:
            return None
        x0, y0, x1, y1 = (int(v) for v in box)
        x0, x1 = sorted((max(0, min(x0, w - 1)), max(0, min(x1, w - 1))))
        y0, y1 = sorted((max(0, min(y0, h - 1)), max(0, min(y1, h - 1))))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None
        return x0, y0, x1, y1

    if show_lines:
        for line in lines:
            rect = _clamp(line["box"])
            if rect:
                draw.rectangle(rect, outline=LINE_COLOR, width=1)

    for idx, block in enumerate(blocks):
        color = _color_for_label(block["label"])
        rect = _clamp(block["bbox"])
        if not rect:
            continue
        draw.rectangle(rect, outline=color, width=3)
        if show_labels:
            label = f"{idx + 1}: {block['label']}"
            tx, ty = rect[0] + 3, max(0, rect[1] - 12)
            if font:
                draw.text((tx, ty), label, fill=color, font=font)
    return img


# ---------------------------------------------------------------------------
# Session-state helpers
# ---------------------------------------------------------------------------
def _init_state() -> None:
    defaults = {
        "indra_file_name": "",
        "indra_file_bytes": b"",
        "indra_is_pdf": False,
        "indra_results": None,  # list[dict] once processed
        "indra_total_time": 0.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ---------------------------------------------------------------------------
# Per-page detail tabs (shared by PDF and single-image flows)
# ---------------------------------------------------------------------------
def show_page_tabs(page: dict) -> None:
    tabs = st.tabs(["📝 Markdown", "📄 Text", "📏 Lines", "🧱 Blocks", "⏱️ Timings", "🔧 JSON"])
    with tabs[0]:
        if page["markdown"]:
            st.markdown(page["markdown"])
        else:
            st.info("No markdown for this page.")
    with tabs[1]:
        st.text(page["text"] or "No text for this page.")
    with tabs[2]:
        if not page["lines"]:
            st.info("No lines detected.")
        else:
            rows = [
                {
                    "#": i + 1,
                    "text": line["text"],
                    "conf": round(line["conf"], 3),
                    "box": [round(v) for v in line["box"]],
                }
                for i, line in enumerate(page["lines"])
            ]
            st.dataframe(rows, width="stretch", hide_index=True)
    with tabs[3]:
        if not page["blocks"]:
            st.info("No layout blocks detected.")
        else:
            rows = [
                {
                    "order": i + 1,
                    "label": b["label"],
                    "bbox": [round(v) for v in b["bbox"]],
                    "text": (b["text"][:120] + "…") if len(b["text"]) > 120 else b["text"],
                }
                for i, b in enumerate(page["blocks"])
            ]
            st.dataframe(rows, width="stretch", hide_index=True)
    with tabs[4]:
        if page["timings"]:
            st.dataframe(
                [{"stage": k, "ms": round(v, 1)} for k, v in page["timings"].items()],
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No timings recorded.")
    with tabs[5]:
        st.code(json.dumps(page, indent=2, ensure_ascii=False), language="json")


def page_stats_caption(page: dict) -> str:
    lines = page["lines"]
    avg_conf = sum(line["conf"] for line in lines) / len(lines) if lines else 0.0
    parts = [
        f"**Blocks:** {len(page['blocks'])}",
        f"**Lines:** {len(lines)}",
        f"**Avg conf:** {avg_conf:.2f}",
        f"**Source:** {page['source']}",
    ]
    if page["rotation"]:
        parts.append(f"**Rotation:** {page['rotation']}°")
    if page["skew"]:
        parts.append(f"**Skew:** {page['skew']:.1f}°")
    if page["vertical"]:
        parts.append("**Vertical:** yes")
    return "  |  ".join(parts)


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="Indra OCR Inspector", layout="wide")
    _init_state()

    st.sidebar.title("Indra OCR Settings")

    mode = st.sidebar.radio(
        "Mode",
        options=["auto", "ocr", "text"],
        index=0,
        help="auto: read the PDF text layer where it passes checks, OCR the rest. "
        "ocr: always OCR. text: always use the text layer.",
    )
    math = st.sidebar.checkbox("Math recognition (LaTeX)", value=True)
    furniture = st.sidebar.checkbox("Keep page headers/footers", value=False)
    dpi = st.sidebar.slider("PDF render DPI", min_value=150, max_value=300, value=200, step=50)
    threads = st.sidebar.slider("Threads", min_value=1, max_value=8, value=4)
    show_lines = st.sidebar.checkbox("Show line boxes", value=True)
    show_labels = st.sidebar.checkbox("Show block labels", value=True)

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Runs fully locally on CPU ([indra-ocr](https://huggingface.co/datalab-to/indra-ocr)). "
        "First run downloads ~114 MB of models."
    )

    st.title("Indra OCR Inspector")
    st.caption(
        "CPU document parsing with layout blocks, line boxes, confidences and reading order — "
        "no API key, no server"
    )

    uploaded = st.file_uploader(
        "Upload an image or PDF",
        type=["pdf", "png", "jpg", "jpeg", "bmp", "tiff", "webp"],
    )
    if uploaded is None:
        st.info("Upload a file to begin.")
        return

    if uploaded.name != st.session_state.indra_file_name:
        st.session_state.indra_file_name = uploaded.name
        st.session_state.indra_file_bytes = uploaded.read()
        st.session_state.indra_results = None
        st.session_state.indra_total_time = 0.0

    file_bytes = st.session_state.indra_file_bytes
    is_pdf = uploaded.type in PDF_TYPES or uploaded.name.lower().endswith(".pdf")
    st.session_state.indra_is_pdf = is_pdf
    suffix = ".pdf" if is_pdf else Path(uploaded.name).suffix

    # ── PDF: thumbnail preview + process-all ─────────────────────────────────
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
            converter = load_converter(mode, math, furniture, dpi, threads)
            progress = st.progress(0.0)
            status = st.empty()
            start = time.time()
            try:
                results = run_ocr(file_bytes, suffix, converter, total_pages, progress, status)
                st.session_state.indra_results = results
                st.session_state.indra_total_time = time.time() - start
            except Exception as exc:
                st.error(f"OCR failed: {exc}")
            finally:
                progress.empty()
                status.empty()

        if not st.session_state.indra_results:
            return

        results = st.session_state.indra_results
        st.markdown("---")

        total_ms = sum(p["timings"].get("total_ms", 0) for p in results)
        sources = {}
        for p in results:
            sources[p["source"]] = sources.get(p["source"], 0) + 1
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Pages", len(results))
        c2.metric("Avg ms/page", f"{total_ms / max(1, len(results)):.0f}")
        c3.metric("Wall time", f"{st.session_state.indra_total_time:.1f}s")
        c4.metric("Sources", ", ".join(f"{k}:{v}" for k, v in sorted(sources.items())))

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
            if page["note"]:
                st.caption(f"_Note: {page['note']}_")
            show_page_tabs(page)

        with right_col:
            pil_img = render_pdf_page(file_bytes, page_idx, dpi)
            annotated = draw_layout(pil_img, page["blocks"], page["lines"], show_lines, show_labels)
            st.image(
                annotated,
                width="stretch",
                caption=f"{len(page['blocks'])} layout block(s), {len(page['lines'])} line(s)",
            )
            legend = "  ·  ".join(
                f"■ {label}" for label in dict.fromkeys(b["label"] for b in page["blocks"])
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
            file_name=f"{stem}_indra_ocr.md",
            mime="text/markdown",
            width="stretch",
        )
        d2.download_button(
            "📥 Download JSON (.json)",
            data=json.dumps(results, indent=2, ensure_ascii=False),
            file_name=f"{stem}_indra_ocr.json",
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
            converter = load_converter(mode, math, furniture, dpi, threads)
            start = time.time()
            try:
                results = run_ocr(file_bytes, suffix, converter, 1, st.progress(1.0), st.empty())
                st.session_state.indra_results = results
                st.session_state.indra_total_time = time.time() - start
            except Exception as exc:
                st.error(f"OCR failed: {exc}")

        if not st.session_state.indra_results:
            return

        page = st.session_state.indra_results[0]
        st.success(
            f"✅ OCR completed in {st.session_state.indra_total_time:.1f}s "
            f"({page['timings'].get('total_ms', 0):.0f} ms page time)"
        )
        st.caption(page_stats_caption(page))
        if page["note"]:
            st.caption(f"_Note: {page['note']}_")

        annotated = draw_layout(image, page["blocks"], page["lines"], show_lines, show_labels)
        st.image(
            annotated,
            width="stretch",
            caption=f"{len(page['blocks'])} layout block(s), {len(page['lines'])} line(s)",
        )

        show_page_tabs(page)

        stem = Path(uploaded.name).stem
        d1, d2, d3 = st.columns(3)
        d1.download_button(
            "📥 Markdown",
            data=page["markdown"],
            file_name=f"{stem}_indra_ocr.md",
            mime="text/markdown",
            width="stretch",
        )
        d2.download_button(
            "📥 Text",
            data=page["text"],
            file_name=f"{stem}_indra_ocr.txt",
            mime="text/plain",
            width="stretch",
        )
        d3.download_button(
            "📥 JSON",
            data=json.dumps(page, indent=2, ensure_ascii=False),
            file_name=f"{stem}_indra_ocr.json",
            mime="application/json",
            width="stretch",
        )

    st.markdown("---")
    st.caption(
        "Powered by [datalab-to/indra-ocr](https://huggingface.co/datalab-to/indra-ocr) "
        "(code Apache-2.0, weights modified OpenRAIL-M) | Runs on CPU via ONNX Runtime"
    )


if __name__ == "__main__":
    main()

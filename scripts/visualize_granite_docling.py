"""
Granite Docling V2 500M Visual Inspector
=========================================
Upload an image or PDF and run it through IBM's Granite Docling V2 500M — a
500M-param vision-language model that converts a page image into DocLang, a
markup where every element (headings, text, lists, tables with cell structure,
LaTeX formulas, pictures with captions) carries its type, bounding box on a
512x512 grid and reading order. Runs in-process via Hugging Face Transformers
on Apple silicon (MPS); no API key, no server.

Model: https://huggingface.co/ibm-granite/granite-docling-v2-500m (Apache-2.0).
The first run downloads ~1.1 GB of weights (cached afterwards).

Usage:
    streamlit run scripts/visualize_granite_docling.py
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import time
from pathlib import Path

import pymupdf as fitz
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

MODEL_ID = "ibm-granite/granite-docling-v2-500m"
LOCATION_GRID = 512.0  # DocLang location tokens live on a 512x512 top-left grid

PROMPT_OPTIONS = {
    "<doclang>": "Full page (every element)",
    "<doclang> [<table>]": "Tables only",
    "<doclang> [<formula>]": "Formulas only",
    "<doclang> [<table>, <formula>]": "Tables + formulas",
    "<doclang> [<ocr>, <layout>]": "Text with location tokens",
    "<doclang> [<detailed>]": "Full page + picture descriptions",
}

# Fixed colors for DocLang element labels; unknown labels get a stable
# hash-derived color.
LABEL_COLORS = {
    "text": (30, 144, 255),
    "title": (220, 20, 60),
    "section_header": (220, 20, 60),
    "list_item": (255, 140, 0),
    "table": (34, 139, 34),
    "picture": (148, 0, 211),
    "chart": (148, 0, 211),
    "formula": (218, 112, 214),
    "code": (0, 139, 139),
    "caption": (184, 134, 11),
    "page_header": (105, 105, 105),
    "page_footer": (105, 105, 105),
    "footnote": (105, 105, 105),
}
CELL_COLOR = (255, 99, 71)  # tomato for table cell grids

# <location value="41"/> — the decoded form of DocLang location tokens.
LOCATION_RE = re.compile(r'<location value="(\d+)"/>')


# ---------------------------------------------------------------------------
# Model loading (cached)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading Granite Docling 500M (~1.1 GB on first run)…")
def load_model():
    """Load processor + model on Apple silicon MPS (bf16, float32 fallback)."""
    try:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
    except ImportError as exc:
        raise RuntimeError(
            'granite-docling deps missing. Run: uv pip install -e ".[granite]"'
        ) from exc
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID, dtype=torch.bfloat16, device_map="mps"
        )
    except (RuntimeError, ValueError):
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID, dtype=torch.float32, device_map="mps"
        )
    model.eval()
    return model, processor


def _router_fine_route(model, processor, image) -> bool:
    """Density router: one vision-encoder pass; True = dense page (256 tok/tile)."""
    import torch

    inputs = processor.image_processor(images=[[image]], return_tensors="pt")
    with torch.inference_mode():
        return bool(
            model.model.predict_fine_route(
                inputs["pixel_values"].to(model.device),
                inputs["pixel_attention_mask"].to(model.device),
            )[0]
        )


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
def generate_doclang(
    image: Image.Image,
    model,
    processor,
    prompt: str,
    route: str,  # "auto" | "fine" | "coarse"
    max_new_tokens: int,
) -> tuple[str, int, float, bool]:
    """
    Run one page through Granite Docling. Returns (doclang, tokens, seconds,
    fine_route_used). Decode keeps special tokens — DocLang tags and location
    tokens ARE special tokens and vanish otherwise.
    """
    import torch

    fine = route == "fine"
    if route == "auto":
        fine = _router_fine_route(model, processor, image)

    messages = [
        {
            "role": "user",
            "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}],
        }
    ]
    kwargs = {
        "add_generation_prompt": True,
        "tokenize": True,
        "return_dict": True,
        "return_tensors": "pt",
    }
    if fine:
        kwargs["processor_kwargs"] = {"fine_route": True}
    inputs = processor.apply_chat_template(messages, **kwargs)
    inputs = inputs.to(model.device)

    t0 = time.time()
    with torch.inference_mode():
        # fine_route must be passed to BOTH the processor (prompt token expansion)
        # and the model (connector path) — mismatching them raises
        # "Image features and image tokens do not match".
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False, fine_route=fine
        )
    elapsed = time.time() - t0

    prompt_len = inputs["input_ids"].shape[1]
    n_tokens = int(output.shape[1] - prompt_len)
    doclang = processor.decode(output[0, prompt_len:], skip_special_tokens=False)
    doclang = doclang.removesuffix(processor.tokenizer.eos_token)
    return doclang, n_tokens, elapsed, fine


# ---------------------------------------------------------------------------
# DocLang parsing — docling-core first, regex fallback
# ---------------------------------------------------------------------------
def _parse_with_docling(doclang: str) -> dict:
    from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer

    document = DocLangDocDeserializer().deserialize_str(doclang)
    markdown = document.export_to_markdown()
    elements = []
    table_grids = []
    for item, _level in document.iterate_items():
        label = getattr(item, "label", None) or type(item).__name__
        text = getattr(item, "text", "") or ""
        bbox = None
        prov = getattr(item, "prov", None)
        if prov:
            p0 = prov[0] if isinstance(prov, list) else prov
            b = getattr(p0, "bbox", None)
            if b is not None:
                bbox = [float(b.l), float(b.t), float(b.r), float(b.b)]
        elements.append({"label": str(label), "text": str(text), "bbox": bbox})
        # Table cells keep their own grid bboxes when the model emitted them
        # (OTSL output often carries only the whole-table bbox — then skip).
        data = getattr(item, "data", None)
        cells = getattr(data, "table_cells", None) if data is not None else None
        if cells:
            grid = [
                [float(c.bbox.l), float(c.bbox.t), float(c.bbox.r), float(c.bbox.b)]
                for c in cells
                if getattr(c, "bbox", None) is not None
            ]
            if grid:
                table_grids.append(grid)
    return {
        "markdown": markdown,
        "elements": elements,
        "table_grids": table_grids,
        "json": json.dumps(document.export_to_dict(), default=str, indent=2),
    }


def _parse_with_regex(doclang: str) -> dict:
    """Fallback: pull (label, bbox, text) straight from the DocLang string."""
    elements = []
    for m in re.finditer(r"<(\w+)>(.*?)(?=<(\w+)>|</doclang>|$)", doclang, re.DOTALL):
        label, body = m.group(1), m.group(2)
        if label == "doclang":
            continue
        locs = [int(v) for v in LOCATION_RE.findall(body[:400])]
        text = LOCATION_RE.sub("", body)
        text = re.sub(r'<layer value="[^"]*"/>', "", text).strip()
        bbox = (
            [float(locs[0]), float(locs[1]), float(locs[2]), float(locs[3])]
            if len(locs) >= 4
            else None
        )
        elements.append({"label": label, "text": text[:2000], "bbox": bbox})
    return {
        "markdown": "",
        "elements": elements,
        "table_grids": [],
        "json": json.dumps({"doclang": doclang}, indent=2),
    }


def parse_doclang(doclang: str) -> dict:
    try:
        return _parse_with_docling(doclang)
    except Exception:
        return _parse_with_regex(doclang)


# ---------------------------------------------------------------------------
# PDF rendering (cached)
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
# Bounding-box overlay drawing — DocLang grid (512x512) → image pixels
# ---------------------------------------------------------------------------
def _color_for_label(label: str) -> tuple[int, int, int]:
    if label in LABEL_COLORS:
        return LABEL_COLORS[label]
    h = int(hashlib.md5(label.encode()).hexdigest(), 16)
    return (80 + h % 150, 80 + (h // 150) % 150, 80 + (h // 22500) % 150)


def _grid_to_px(bbox: list, w: int, h: int) -> tuple[int, int, int, int] | None:
    if not bbox or len(bbox) != 4:
        return None
    gl, gt, gr, gb = (float(v) / LOCATION_GRID for v in bbox)
    x0, x1 = sorted((max(0, min(int(gl * w), w - 1)), max(0, min(int(gr * w), w - 1))))
    y0, y1 = sorted((max(0, min(int(gt * h), h - 1)), max(0, min(int(gb * h), h - 1))))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return x0, y0, x1, y1


def draw_layout(
    pil_image: Image.Image,
    elements: list[dict],
    table_grids: list[list] | None = None,
    show_labels: bool = True,
    show_cells: bool = True,
) -> Image.Image:
    """Overlay DocLang elements (color-coded by label, reading-order index) and
    optional table cell grids. Bboxes are 512-grid; the image maps 1:1 to the page."""
    img = pil_image.convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for idx, element in enumerate(elements):
        color = _color_for_label(element["label"])
        rect = _grid_to_px(element["bbox"], w, h)
        if not rect:
            continue
        draw.rectangle(rect, outline=color, width=3)
        if show_labels:
            label = f"{idx + 1}: {element['label']}"
            tx, ty = rect[0] + 3, max(0, rect[1] - 12)
            if font:
                draw.text((tx, ty), label, fill=color, font=font)

    if show_cells:
        for grid in table_grids or []:
            for row in grid:
                for cell in row:
                    rect = _grid_to_px(cell, w, h)
                    if rect:
                        draw.rectangle(rect, outline=CELL_COLOR, width=1)
    return img


# ---------------------------------------------------------------------------
# Session-state helpers
# ---------------------------------------------------------------------------
def _init_state() -> None:
    defaults = {
        "granite_file_name": "",
        "granite_file_bytes": b"",
        "granite_is_pdf": False,
        "granite_results": None,  # list[dict] once processed
        "granite_total_time": 0.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ---------------------------------------------------------------------------
# Per-page detail tabs (shared by PDF and single-image flows)
# ---------------------------------------------------------------------------
def show_page_tabs(page: dict) -> None:
    if page.get("error"):
        st.error(f"Generation failed for this page: {page['error']}")
    tabs = st.tabs(["📝 Markdown", "🔤 DocLang", "🧱 Elements", "🔧 JSON"])
    with tabs[0]:
        if page["markdown"]:
            st.markdown(page["markdown"])
        else:
            st.info("No markdown export (run the full-page <doclang> prompt).")
    with tabs[1]:
        st.code(page["doclang"] or "Empty DocLang output.", language="xml")
    with tabs[2]:
        elements = page["elements"]
        if not elements:
            st.info("No elements parsed.")
        else:
            rows = [
                {
                    "order": i + 1,
                    "label": e["label"],
                    "bbox": [round(v) for v in e["bbox"]] if e["bbox"] else None,
                    "text": (e["text"][:120] + "…") if len(e["text"] or "") > 120 else e["text"],
                }
                for i, e in enumerate(elements)
            ]
            st.dataframe(rows, width="stretch", hide_index=True)
    with tabs[3]:
        text = page["json"]
        st.code(text[:50000] + ("\n… (truncated)" if len(text) > 50000 else ""), language="json")


def page_stats_caption(page: dict) -> str:
    parts = [
        f"**Elements:** {len(page['elements'])}",
        f"**Tokens:** {page['tokens']}",
        f"**Time:** {page['elapsed']:.1f}s",
    ]
    if page["fine_route"] is not None:
        parts.append(f"**Vision route:** {'256 tok/tile' if page['fine_route'] else '64 tok/tile'}")
    return "  |  ".join(parts)


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="Granite Docling Inspector", layout="wide")
    _init_state()

    st.sidebar.title("Granite Docling Settings")

    prompt = st.sidebar.selectbox(
        "Prompt",
        options=list(PROMPT_OPTIONS.keys()),
        format_func=lambda p: f"{p} — {PROMPT_OPTIONS[p]}",
        index=0,
    )
    route = st.sidebar.radio(
        "Vision route",
        options=["coarse", "auto", "fine"],
        index=1,
        format_func=lambda r: {
            "coarse": "64 tok/tile (fast)",
            "auto": "auto (density router)",
            "fine": "256 tok/tile (dense pages)",
        }[r],
        help="The density router scores the page and picks vision tokens per tile; "
        "auto runs one extra encoder pass per page to decide.",
    )
    dpi = st.sidebar.slider(
        "Render DPI",
        min_value=96,
        max_value=300,
        value=144,
        step=12,
        help="Model card recommends 144 DPI for page renders.",
    )
    max_tokens = st.sidebar.slider(
        "Max output tokens", min_value=1024, max_value=16384, value=8192, step=1024
    )
    show_labels = st.sidebar.checkbox("Show element labels", value=True)
    show_cells = st.sidebar.checkbox("Show table cell grids", value=True)

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Runs locally on Apple silicon (MPS) via Transformers — "
        "[ibm-granite/granite-docling-v2-500m](https://huggingface.co/ibm-granite/granite-docling-v2-500m) "
        "(Apache-2.0). Expect seconds to a few minutes per page."
    )

    st.title("Granite Docling V2 500M Inspector")
    st.caption(
        "Page image → DocLang: every element with type, 512-grid bounding box and reading order — "
        "tables with cell structure, LaTeX formulas, pictures with captions. No API key, no server."
    )

    uploaded = st.file_uploader(
        "Upload an image or PDF",
        type=["pdf", "png", "jpg", "jpeg", "bmp", "tiff", "webp"],
    )
    if uploaded is None:
        st.info("Upload a file to begin.")
        return

    if uploaded.name != st.session_state.granite_file_name:
        st.session_state.granite_file_name = uploaded.name
        st.session_state.granite_file_bytes = uploaded.read()
        st.session_state.granite_results = None
        st.session_state.granite_total_time = 0.0

    file_bytes = st.session_state.granite_file_bytes
    is_pdf = uploaded.type == "application/pdf" or uploaded.name.lower().endswith(".pdf")
    st.session_state.granite_is_pdf = is_pdf

    model, processor = load_model()

    def process_pages(pages: list[Image.Image]) -> list[dict]:
        results = []
        progress = st.progress(0.0)
        status = st.empty()
        start_all = time.time()
        for i, pil_img in enumerate(pages):
            status.write(f"⏳ Generating DocLang for page {i + 1} of {len(pages)}…")
            try:
                doclang, tokens, elapsed, fine = generate_doclang(
                    pil_img, model, processor, prompt, route, max_tokens
                )
                parsed = parse_doclang(doclang)
                results.append(
                    {
                        "doclang": doclang,
                        "tokens": tokens,
                        "elapsed": elapsed,
                        "fine_route": fine if route == "auto" else None,
                        "error": "",
                        **parsed,
                    }
                )
            except Exception as exc:  # keep partial results — one bad page shouldn't kill the run
                results.append(
                    {
                        "doclang": "",
                        "tokens": 0,
                        "elapsed": 0.0,
                        "fine_route": None,
                        "error": str(exc),
                        "markdown": "",
                        "elements": [],
                        "table_grids": [],
                        "json": "",
                    }
                )
            progress.progress((i + 1) / len(pages))
        progress.empty()
        status.empty()
        st.session_state.granite_total_time = time.time() - start_all
        return results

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

        if st.button("🚀 Run Docling", type="primary", width="stretch"):
            pages = [render_pdf_page(file_bytes, i, dpi) for i in range(total_pages)]
            try:
                st.session_state.granite_results = process_pages(pages)
            except Exception as exc:
                st.error(f"Generation failed: {exc}")

        if not st.session_state.granite_results:
            return

        results = st.session_state.granite_results
        st.markdown("---")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Pages", len(results))
        c2.metric("Wall time", f"{st.session_state.granite_total_time:.1f}s")
        c3.metric("Tokens", sum(p["tokens"] for p in results))
        c4.metric("Elements", sum(len(p["elements"]) for p in results))
        failed_pages = [i + 1 for i, p in enumerate(results) if p["error"]]
        if failed_pages:
            first_err = results[failed_pages[0] - 1]["error"]
            st.warning(
                f"Page(s) {failed_pages} failed ({first_err[:180]}). "
                "Other pages are intact — select a failed page for details."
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
            annotated = draw_layout(
                pil_img, page["elements"], page["table_grids"], show_labels, show_cells
            )
            st.image(
                annotated,
                width="stretch",
                caption=f"{len(page['elements'])} element(s) on the 512-grid",
            )
            legend = "  ·  ".join(
                f"■ {label}" for label in dict.fromkeys(e["label"] for e in page["elements"])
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
        d1, d2, d3 = st.columns(3)
        d1.download_button(
            "📥 Download Markdown (.md)",
            data=combined_md,
            file_name=f"{stem}_granite_docling.md",
            mime="text/markdown",
            width="stretch",
        )
        d2.download_button(
            "📥 Download DocLang (.xml)",
            data="\n\n---\n\n".join(
                f"<!-- PAGE {i + 1} -->\n" + p["doclang"] for i, p in enumerate(results)
            ),
            file_name=f"{stem}_granite_docling.doclang.xml",
            mime="application/xml",
            width="stretch",
        )
        d3.download_button(
            "📥 Download JSON (.json)",
            data=json.dumps(
                [{"elements": p["elements"], "tokens": p["tokens"]} for p in results],
                indent=2,
                ensure_ascii=False,
            ),
            file_name=f"{stem}_granite_docling.json",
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

        if st.button("🚀 Run Docling", type="primary", width="stretch"):
            try:
                st.session_state.granite_results = process_pages([image])
            except Exception as exc:
                st.error(f"Generation failed: {exc}")

        if not st.session_state.granite_results:
            return

        page = st.session_state.granite_results[0]
        st.success(f"✅ Generated in {page['elapsed']:.1f}s ({page['tokens']} tokens)")
        st.caption(page_stats_caption(page))

        annotated = draw_layout(
            image, page["elements"], page["table_grids"], show_labels, show_cells
        )
        st.image(
            annotated,
            width="stretch",
            caption=f"{len(page['elements'])} element(s) on the 512-grid",
        )

        show_page_tabs(page)

        stem = Path(uploaded.name).stem
        d1, d2, d3 = st.columns(3)
        d1.download_button(
            "📥 Markdown",
            data=page["markdown"],
            file_name=f"{stem}_granite_docling.md",
            mime="text/markdown",
            width="stretch",
        )
        d2.download_button(
            "📥 DocLang",
            data=page["doclang"],
            file_name=f"{stem}_granite_docling.doclang.xml",
            mime="application/xml",
            width="stretch",
        )
        d3.download_button(
            "📥 JSON",
            data=page["json"],
            file_name=f"{stem}_granite_docling.json",
            mime="application/json",
            width="stretch",
        )

    st.markdown("---")
    st.caption(
        "Powered by [ibm-granite/granite-docling-v2-500m](https://huggingface.co/ibm-granite/granite-docling-v2-500m) "
        "(Apache-2.0) | DocLang → Markdown/JSON via docling-core | Runs on Apple silicon (MPS)"
    )


if __name__ == "__main__":
    main()

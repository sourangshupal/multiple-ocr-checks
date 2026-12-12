# CLAUDE.md

Guidance for working in this repository: five standalone Streamlit OCR inspectors sharing one repo and venv.

## Environment Setup

```bash
# Activate the pre-existing venv (Python 3.12, managed by uv)
source .venv/bin/activate

# One-shot install of ALL engines' dependencies (pinned, incl. torch/onnxruntime)
uv pip install -r requirements.txt
```

`.env` keys (only engines 1 and 2 need any configuration):

```
MISTRAL_API_KEY=...        # Engine 1 — Mistral OCR (https://console.mistral.ai)
UNLIMITED_OCR_URL=...      # Engine 2 — vLLM OpenAI-compatible endpoint for Baidu Unlimited-OCR
```

Regenerate `requirements.txt` after changing `pyproject.toml`:

```bash
uv pip compile pyproject.toml --all-extras --python-version 3.12 --universal -o requirements.txt
```

Per-engine extras exist if a lighter install is wanted (`uv pip install -e ".[indra]"` etc.), but the supported student path is the full `requirements.txt`. The `mistralai` pin is `>=2,<3` — the app imports the legacy `mistralai.client` module, removed in mistralai 3.x.

## Commands

**Lint:**
```bash
ruff check scripts/ unlimited_ocr/
ruff format --check scripts/ unlimited_ocr/
```

**Streamlit apps (one per engine):**
```bash
streamlit run scripts/visualize_mistral_ocr.py     # Engine 1 — Mistral OCR (cloud API)
streamlit run unlimited_ocr/app.py                 # Engine 2 — Unlimited-OCR (self-hosted vLLM)
streamlit run scripts/visualize_indra_ocr.py       # Engine 3 — Indra OCR (local CPU)
streamlit run scripts/visualize_ocria_nano.py      # Engine 4 — OCRia-nano / LiteParse (local CPU)
streamlit run scripts/visualize_granite_docling.py # Engine 5 — Granite Docling 500M (Apple silicon MPS)
```

There is no test suite — apps are exercised manually. Verify changes with ruff plus a headless boot check (`streamlit run <app> --server.headless true`, expect HTTP 200).

## Architecture

Five **independent, standalone** Streamlit inspectors. No shared imports between apps (each is a single file, except `unlimited_ocr/` which has its own README). All follow the same shape: sidebar options → file upload (PDF and/or image) → run → per-page results with a bounding-box overlay drawn with PIL, per-page tabs (markdown / raw / elements / JSON) and download buttons. Session-state keys are prefixed per app (`uo_`, `indra_`, `ocria_`, `granite_`) and reset when the uploaded file changes.

### Engine 1 — Mistral OCR (`scripts/visualize_mistral_ocr.py`)
Whole-document OCR in one `client.ocr.process()` call (`mistralai` 2.x legacy client). Only **image regions** get coordinate overlays, not text blocks. PDF limit 50 MB. Needs `MISTRAL_API_KEY` (sidebar or `.env`).

### Engine 2 — Unlimited-OCR (`unlimited_ocr/`)
Baidu `Unlimited-OCR` (MIT) on a **self-hosted vLLM** server (`UNLIMITED_OCR_URL`, auth `EMPTY`). The prompt MUST start with the literal `<image>` token; single images use `document parsing.` (window_size 128), PDF pages use `Multi page parsing.` (window_size 1024). Raw output wraps pages in `<PAGE>` and inlines `<|det|>label [x1,y1,x2,y2]<|/det|>` grounding blocks — coordinates normalized **0–999**, parsed by `parse_refs()`, stripped by `clean_ocr_output()`. Without the dedicated `vllm/vllm-openai:unlimited-ocr` image and the `--logits_processors ... NGramPerReqLogitsProcessor` flag, grounding tokens are missing. See `unlimited_ocr/README.md`.

### Engine 3 — Indra OCR (`scripts/visualize_indra_ocr.py`)
[datalab-to/indra-ocr](https://huggingface.co/datalab-to/indra-ocr) (code Apache-2.0, weights OpenRAIL-M), in-process on CPU via ONNX Runtime; requires the `".[indra]"` extra. `indra_ocr.load(threads, mode, math, furniture, dpi)` is cached with `@st.cache_resource`; **`convert()` needs a file path**, so uploads are written to a temp file. `convert()` yields `(page_index, Page)` tuples. `Page.blocks` (`label`/`bbox`/`text`) and `Page.lines` (`box`/`text`/`conf`) are structured; **boxes are in image pixels at the converter's DPI**, so display pages must be rendered at the same DPI for the overlay to align. First run downloads ~114 MB.

### Engine 4 — OCRia-nano (`scripts/visualize_ocria_nano.py`)
[llamaindex/OCRia-nano](https://huggingface.co/llamaindex/OCRia-nano) via [LiteParse](https://github.com/run-llama/liteparse) (LiteParse Apache-2.0, weights OpenRAIL-M based), in-process on CPU; requires the `".[ocria]"` extra. Models pulled once via `liteparse.models.pull("ocria-nano")` (~60 MB + ONNX Runtime; the app shows a download button until installed). `LiteParse.parse()` accepts **bytes directly**. The app parses **twice per run** — `output_format="json"` with `extract_blocks=True, include_complexity=True` for structure, and `output_format="markdown"` for rendering (per-page `.markdown` is empty in json mode). All JSON bboxes (`text_items`, layout `blocks`, table cells) are in a **top-left 72-DPI viewport** — the overlay scales by `dpi/72`. Table-kind blocks can come back as `merged_table` — treat it as a table (colors, cell grids, tab logic). `page.complexity` gives the per-page `needs_ocr` verdict and reasons. In dataframes, keep `None` (not `"—"`) for missing confidence — mixed-type columns break Arrow (`st.dataframe`).

### Engine 5 — Granite Docling 500M (`scripts/visualize_granite_docling.py`)
[ibm-granite/granite-docling-v2-500m](https://huggingface.co/ibm-granite/granite-docling-v2-500m) (Apache-2.0), in-process on **Apple silicon via Transformers + MPS** (bf16, float32 fallback; needs the `".[granite]"` extra — transformers>=5.23 pulls in `accelerate` for `device_map`). First run downloads ~1.1 GB. Pages render at 144 DPI default; each page generates DocLang with a **fixed prompt** (`<doclang>` or task prompts like `[<table>]`, `[<detailed>]`) and **must be decoded with `skip_special_tokens=False`** — DocLang tags and `<location value="N"/>` tokens are special tokens. **`fine_route` must go to BOTH the processor (`processor_kwargs` in `apply_chat_template`) AND `model.generate`** — the prompt's image-token expansion and the connector path must match, else "Image features and image tokens do not match". The density router (`model.model.predict_fine_route`) picks 64 vs 256 tokens/tile. DocLang is parsed with `docling-core`'s `DocLangDocDeserializer` (`doc.iterate_items()` → items with `.label`, `.text`, `.prov[0].bbox` as `l/t/r/b` on a **512×512 top-left grid**; markdown via `export_to_markdown()`; JSON via `export_to_dict()` — there is **no** `export_to_json`). A regex fallback (`_parse_with_regex`) parses `<location value="N"/>` directly if docling-core fails. Table cells usually carry only the whole-table bbox. Generation is sequential with a per-page progress bar; one failed page is recorded with an `error` field and does not abort the run.

## API quirks (cross-engine)

- `streamlit>=1.55`: use `width="stretch"`, not the deprecated `use_container_width` (engines 1–2 still use the old kwarg; migrate when touching them).
- Each app rasterizes PDFs with PyMuPDF and must render display pages at the same DPI / coordinate space its engine's bboxes use (per-app notes above) or the overlay misaligns.

# Multiple OCR Checks

Five OCR / document-parsing engines, each with its own **Streamlit visual inspector** — upload a document and compare how different engines read the same page: text, layout blocks, tables, bounding boxes and reading order.

Every inspector is standalone. Engines 3–5 run **fully locally** (no API key, no server); engine 1 is a cloud API; engine 2 runs on your own GPU server.

| # | Engine | Where it runs | Needs | Works offline | License |
|---|---|---|---|---|---|
| 1 | **Mistral OCR** (`mistral-ocr-latest`) | Mistral cloud | `MISTRAL_API_KEY` | No | Commercial API |
| 2 | **Unlimited-OCR** (Baidu, 3B) | Your GPU host via vLLM | `UNLIMITED_OCR_URL` (no key) | Yes | MIT (model) |
| 3 | **Indra OCR** (datalab-to, 1M-param pipeline) | Local CPU | nothing | Yes | Code Apache-2.0, weights OpenRAIL-M |
| 4 | **OCRia-nano** (LlamaIndex, 32M-param pipeline) | Local CPU | nothing | Yes | LiteParse Apache-2.0, weights OpenRAIL-M based |
| 5 | **Granite Docling V2 500M** (IBM, VLM) | Apple silicon (MPS) | nothing | Yes | Apache-2.0 |

> The original NVIDIA Nemotron-Parse pipeline was removed: its hosted API reached end-of-life on 2026-11-16 (HTTP 410).

---

## Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.12+ | managed by `uv` below |
| uv | [docs.astral.sh/uv](https://docs.astral.sh/uv/getting-started/installation/) |
| ~8 GB free disk | one-shot install includes PyTorch (~2 GB) |
| Apple silicon Mac | only engine 5 needs it; engines 1–4 run on any OS |
| GPU host + Docker | only engine 2 needs it (for the vLLM server) |

---

## Setup (one shot)

```bash
# 1. Clone
git clone https://github.com/sourangshupal/multiple-ocr-checks.git
cd multiple-ocr-checks

# 2. Create the virtual environment (Python 3.12)
uv venv --python 3.12
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install EVERYTHING — all five engines' dependencies in one command
uv pip install -r requirements.txt
```

### 4. Configure `.env` (only if you use engines 1 and 2)

Create a `.env` file in the repo root:

```dotenv
# Engine 1 — Mistral OCR (https://console.mistral.ai)
MISTRAL_API_KEY=...

# Engine 2 — Unlimited-OCR, your vLLM server (https://<host>:8000/v1)
UNLIMITED_OCR_URL=http://localhost:8000/v1
```

Engines 3, 4 and 5 need **no keys and no configuration** — models download automatically on first use.

---

## Running the inspectors

Each engine is one command; the app opens at `http://localhost:8501` (Streamlit picks the next free port if you run several). Then upload a document and press the run button in the sidebar.

### 1 — Mistral OCR (cloud)

```bash
streamlit run scripts/visualize_mistral_ocr.py
```

Upload a PDF (≤ 50 MB). The whole document is processed in one API call; per page you get the markdown, extracted images and tables, and image-region overlays. Requires `MISTRAL_API_KEY` in `.env` (or paste it in the sidebar).

### 2 — Unlimited-OCR (self-hosted vLLM, GPU host)

```bash
# Start the model server once (GPU host — see unlimited_ocr/README.md for details)
docker run -d --gpus all --privileged --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  --name unlimited-ocr \
  vllm/vllm-openai:unlimited-ocr \
  baidu/Unlimited-OCR \
  --trust-remote-code \
  --logits_processors vllm.model_executor.models.unlimited_ocr:NGramPerReqLogitsProcessor \
  --no-enable-prefix-caching \
  --mm-processor-cache-gb 0 \
  --tensor-parallel-size 1

# Then, on any machine that can reach the server:
streamlit run unlimited_ocr/app.py
```

Upload an image or PDF. Per page you get clean or raw markdown (raw keeps the `<|det|>` grounding tokens) and color-coded bounding boxes per element type. If no boxes appear, see the troubleshooting section in `unlimited_ocr/README.md`.

### 3 — Indra OCR (local CPU)

```bash
streamlit run scripts/visualize_indra_ocr.py
```

Upload an image or PDF. **First run downloads ~114 MB of models** (cached afterwards). Sidebar controls: text-layer mode, math recognition, headers/footers, DPI, threads. Per page: layout blocks color-coded by label with reading order, line boxes with OCR confidence, and tabs for markdown / text / lines / blocks / timings / JSON. A typical page takes well under a second on CPU.

### 4 — OCRia-nano (local CPU)

```bash
streamlit run scripts/visualize_ocria_nano.py
```

Upload an image or PDF. On first launch, press **⬇️ Download models (~60 MB)** in the sidebar. Per page: layout blocks by kind, text-item line boxes with OCR confidence, per-cell table grids, a **needs-OCR verdict** per page, and tabs for markdown / text / text items / blocks / JSON. Several pages per second on CPU.

### 5 — Granite Docling 500M (Apple silicon)

```bash
streamlit run scripts/visualize_granite_docling.py
```

Upload an image or PDF. **First run downloads ~1.1 GB of weights** (cached afterwards). Each page is converted by the VLM into **DocLang** — every element with its type and a 512×512-grid bounding box. The sidebar selects the prompt (full page, tables only, formulas only, text with locations, or + picture descriptions) and the vision route (auto density router / 64 / 256 tokens per tile). Expect seconds to a few minutes per page on an M1/M2/M3. Per page: elements overlaid on the render, markdown export, raw DocLang, element table and JSON.

---

## Comparing engines on the same document

1. Pick a document with a table and a picture, e.g. a paper from [arXiv](https://arxiv.org).
2. Run it through engines 3, 4 and 5 (all local, no setup) and compare:
   - **Boxes**: do the layout blocks line up with what you see? (Each app draws them over the rendered page.)
   - **Tables**: engine 4 draws per-cell grids; engine 5 keeps merged/header cells in its table structure; engine 3 writes tables as HTML.
   - **Speed**: engines 3–4 are CPU-fast, engine 5 is VLM-slow but structure-rich.
   - **Picture content**: only engines 2 and 5 read the text printed inside pictures/captions.

---

## Development

```bash
ruff check scripts/ unlimited_ocr/
ruff format --check scripts/ unlimited_ocr/
```

There is no test suite; each app is exercised manually through the browser.

## Project structure

```
multiple-ocr-checks/
├── pyproject.toml                  # deps + per-engine extras ([indra], [ocria], [granite])
├── requirements.txt                # pinned, all extras — the one-shot install
├── scripts/
│   ├── visualize_mistral_ocr.py    # Engine 1 — Mistral OCR (cloud)
│   ├── visualize_indra_ocr.py      # Engine 3 — Indra OCR (local CPU)
│   ├── visualize_ocria_nano.py     # Engine 4 — OCRia-nano / LiteParse (local CPU)
│   └── visualize_granite_docling.py# Engine 5 — Granite Docling 500M (Apple silicon MPS)
└── unlimited_ocr/
    ├── app.py                      # Engine 2 — Unlimited-OCR (self-hosted vLLM)
    └── README.md                   # server setup + troubleshooting
```

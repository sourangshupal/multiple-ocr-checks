<div align="center">

# 🔍 Multiple OCR Checks

**Five OCR & document-parsing engines, side by side — each with its own interactive Streamlit inspector.**

Upload the same document to different engines and watch how each one reads it: text, layout blocks, tables, bounding boxes and reading order — drawn right on the page. 🖼️

[![Python](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python&logoColor=white)](https://www.python.org)
[![uv](https://img.shields.io/badge/uv-package%20manager-6e28fa?logo=astral&logoColor=white)](https://docs.astral.sh/uv/)
[![Streamlit](https://img.shields.io/badge/Streamlit-inspectors-ff4b4b?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Platform](https://img.shields.io/badge/Platform-macOS%20%C2%B7%20Linux%20%C2%B7%20Windows-lightgrey)]()
[![License](https://img.shields.io/badge/License-mixed%20per%20engine-yellow)]()

</div>

---

## ✨ Why?

Every OCR engine makes different trade-offs — accuracy vs. speed, cloud vs. local, structured boxes vs. plain text. This repo lets you **compare them on your own documents** with zero glue code: one virtual environment, one install command, one Streamlit app per engine.

> 📌 **Note:** the original NVIDIA Nemotron-Parse pipeline was removed — its hosted API reached end-of-life on 2026-11-16 (HTTP 410 Gone).

---

## 🧭 The Five Engines at a Glance

| # | Engine | ☁️ / 💻 | What it needs | ⚡ Speed | 🔓 Offline |
|---|---|---|---|---|---|
| 1 | 🌩️ **Mistral OCR** | Cloud API | `MISTRAL_API_KEY` | Very fast | ❌ |
| 2 | 🖥️ **Unlimited-OCR** (Baidu, 3B) | Your GPU host (vLLM) | `UNLIMITED_OCR_URL` (no key) | Fast on GPU | ✅ |
| 3 | ⚡ **Indra OCR** (datalab-to, 1M-pipeline) | Local CPU | nothing | ~sub-second/page | ✅ |
| 4 | 🦙 **OCRia-nano** (LlamaIndex, 32M-pipeline) | Local CPU | nothing | several pages/s | ✅ |
| 5 | 🪨 **Granite Docling 500M** (IBM, VLM) | Apple silicon (MPS) | nothing | seconds–min/page | ✅ |

Engines 3–5 are **fully local** — no API key, no server, models download automatically on first use. 🔑

---

## 🚀 Getting Started

### 📋 Prerequisites

| Requirement | Notes |
|---|---|
| 🐍 Python 3.12+ | managed automatically by `uv` |
| 📦 uv | [install guide](https://docs.astral.sh/uv/getting-started/installation/) |
| 💾 ~8 GB free disk | the one-shot install includes PyTorch (~2 GB) |
| 🍎 Apple silicon Mac | only engine 5 needs it; engines 1–4 run anywhere |
| 🎮 GPU host + Docker | only engine 2 needs it (runs the vLLM server) |

### ⚙️ One-Shot Setup

```bash
# 1️⃣ Clone
git clone https://github.com/sourangshupal/multiple-ocr-checks.git
cd multiple-ocr-checks

# 2️⃣ Create the virtual environment (Python 3.12)
uv venv --python 3.12
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3️⃣ Install EVERYTHING — all five engines in one command ✨
uv pip install -r requirements.txt
```

That's it — every engine's dependencies (Streamlit, PyTorch, ONNX Runtime, LiteParse, …) land in one shot. 🎉

### 🔑 Configuration (only for engines 1 & 2)

Create a `.env` file in the repo root:

```dotenv
# 🌩️ Engine 1 — Mistral OCR (key from https://console.mistral.ai)
MISTRAL_API_KEY=...

# 🖥️ Engine 2 — Unlimited-OCR, your vLLM server endpoint
UNLIMITED_OCR_URL=http://localhost:8000/v1
```

Engines 3, 4 and 5 need **no keys and no configuration**. 🎈

---

## 📖 Running the Inspectors

Each engine is **one command** — the app opens at `http://localhost:8501` (Streamlit picks the next free port if you run several at once). Upload a document, press the run button in the sidebar. ▶️

### 1️⃣ 🌩️ Mistral OCR — cloud

```bash
streamlit run scripts/visualize_mistral_ocr.py
```

Upload a PDF (≤ 50 MB). The whole document is processed in a **single API call** — per page you get the markdown, extracted images and tables, with image-region overlays.

### 2️⃣ 🖥️ Unlimited-OCR — self-hosted vLLM (GPU)

```bash
# 🐳 Start the model server once, on a GPU host (details: unlimited_ocr/README.md)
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

# 🚀 Then, from any machine that can reach the server:
streamlit run unlimited_ocr/app.py
```

Upload an image or PDF. Per page: **clean or raw markdown** (raw keeps the `<|det|>` grounding tokens) and color-coded bounding boxes per element type. Missing boxes? → troubleshooting in [`unlimited_ocr/README.md`](unlimited_ocr/README.md).

### 3️⃣ ⚡ Indra OCR — local CPU

```bash
streamlit run scripts/visualize_indra_ocr.py
```

Upload an image or PDF. **First run downloads ~114 MB of models** (cached afterwards). Sidebar controls: text-layer mode, math recognition, headers/footers, DPI, threads.

Per page: layout blocks 🧱 color-coded by label with reading order, line boxes with OCR confidence 🎯, and tabs for markdown / text / lines / blocks / timings / JSON. A typical page takes **well under a second** on CPU. 😮‍💨

### 4️⃣ 🦙 OCRia-nano — local CPU

```bash
streamlit run scripts/visualize_ocria_nano.py
```

Upload an image or PDF. On first launch, press **⬇️ Download models (~60 MB)** in the sidebar.

Per page: layout blocks by kind, text-item line boxes with OCR confidence, **per-cell table grids** 🧮, a **needs-OCR verdict** per page ✅, and tabs for markdown / text / text items / blocks / JSON. Several pages per second on CPU. 🏎️

### 5️⃣ 🪨 Granite Docling 500M — Apple silicon

```bash
streamlit run scripts/visualize_granite_docling.py
```

Upload an image or PDF. **First run downloads ~1.1 GB of weights** (cached afterwards).

Each page is converted by the VLM into **DocLang** — every element (text, headings, lists, tables with merged cells, LaTeX formulas, pictures with captions 🖼️) carries its type and a 512×512-grid bounding box. The sidebar picks the **prompt** (full page / tables only / formulas only / text with locations / + picture descriptions) and the **vision route** (auto density router / 64 / 256 tokens per tile). ⏱️ Expect seconds to a few minutes per page on an M1/M2/M3.

---

## 🆚 Compare the Engines Yourself

1. 📄 Grab a document with a **table and a picture** — e.g. a paper from [arXiv](https://arxiv.org).
2. 🔄 Run it through engines 3, 4 and 5 (all local, zero setup) and compare:
   - 📐 **Boxes** — do the layout blocks line up with what you see? (Every app draws them over the rendered page.)
   - 🧮 **Tables** — engine 4 draws per-cell grids, engine 5 keeps merged/header cells, engine 3 writes tables as HTML.
   - ⏱️ **Speed** — engines 3–4 are CPU-fast; engine 5 is VLM-slow but structure-rich.
   - 🖼️ **Picture content** — only engines 2 and 5 read the text printed *inside* pictures and captions.

---

## 🛠️ Development

```bash
ruff check scripts/ unlimited_ocr/        # lint
ruff format --check scripts/ unlimited_ocr/
```

No test suite — each app is exercised manually through the browser. 🧪

## 📁 Project Structure

```
multiple-ocr-checks/
├── 📄 pyproject.toml                     # deps + per-engine extras ([indra], [ocria], [granite])
├── 📄 requirements.txt                   # pinned, all extras — the one-shot install
├── 📂 scripts/
│   ├── 🌩️ visualize_mistral_ocr.py      # Engine 1 — Mistral OCR (cloud)
│   ├── ⚡ visualize_indra_ocr.py         # Engine 3 — Indra OCR (local CPU)
│   ├── 🦙 visualize_ocria_nano.py        # Engine 4 — OCRia-nano / LiteParse (local CPU)
│   └── 🪨 visualize_granite_docling.py   # Engine 5 — Granite Docling 500M (Apple silicon)
└── 📂 unlimited_ocr/
    ├── 🖥️ app.py                         # Engine 2 — Unlimited-OCR (self-hosted vLLM)
    └── 📄 README.md                      # server setup + troubleshooting
```

## 📜 Licenses

Engine licenses differ — check the table above and each model's card: Mistral (commercial API), Unlimited-OCR (MIT), Indra OCR (Apache-2.0 code / OpenRAIL-M weights), OCRia-nano (Apache-2.0 LiteParse / Open RAIL-M-based weights), Granite Docling (Apache-2.0).

---

<div align="center">

**Built for comparing OCR engines in the classroom** 🎓
If this repo helps you, give it a ⭐!

</div>

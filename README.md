<div align="center">

# FaceLotus

**Experimental local portrait-to-"lotus" visual matching studio.**

Upload a portrait photo and retrieve the closest visually matching **"lotus"** references from a private local gallery — **100% offline**, zero cloud uploads.

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT_(code_only)-2ea44f.svg)](LICENSE)
[![100% Local](https://img.shields.io/badge/Privacy-100%25_Local-5b3a82)](#privacy--anonymity)
[![18+ Only](https://img.shields.io/badge/Audience-18%2B-c26d8a)](#important-disclaimer)
[![HF Models](https://img.shields.io/badge/Hugging_Face-Models-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/hola-go/FaceLotus-models)
[![HF Dataset](https://img.shields.io/badge/Hugging_Face-Dataset-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/hola-go/FaceLotus-dataset)

[Disclaimer](#important-disclaimer) · [Privacy](#privacy--anonymity) · [How It Works](#how-it-works) · [Features](#key-features) · [Quick Start](#quick-start) · [Scripts](#included-scripts) · [Licenses](#licenses)

</div>

---

FaceLotus is an experimental computer-vision project centered on a simple idea: exploring cross-domain visual correspondence between facial portraits and intimate feminine imagery — softly referred to throughout this repository as **"lotus"**.

The underlying neural networks (**DINOv3** and **SigLIP 2**) serve strictly as search tools powering the visual comparison under the hood.

> [!NOTE]
> **Intent & Respect Statement:** This project is **not intended to offend, demean, stereotype, objectify, or make judgments about any individual or group**. It is published strictly as an exploratory machine-learning experiment intended for adult audiences (`18+`) and lawful, consenting datasets only.

---

## Important Disclaimer

> [!WARNING]
> **DO NOT TRUST OR RELY ON THESE RESULTS.**
>
> **The outputs of FaceLotus are NOT accurate, NOT scientifically validated, and MUST NOT be treated as any form of reference, anatomical standard, benchmark, diagnostic assessment, or fact.**

Please understand the fundamental scientific and statistical limitations of this software:

1. **Low Empirical Correlation & Forced Nearest-Neighbor Bias**
   Cross-domain embedding retrieval exhibits low predictive reliability. Even when no genuine similarity exists, nearest-neighbor search is mathematically forced to rank and return the closest available items (`#1`–`#10`) from a finite database. A top rank or similarity score reflects only **relative mathematical distance inside the gallery**, not biological reality.
2. **Independent Genetic, Developmental & Phenotypic Variation**
   Human morphology is shaped by complex, largely independent polygenic, embryological, hormonal, epigenetic, and environmental pathways. Wide natural diversity — including **genetic, congenital, and atypical phenotypic variations** — cannot be determined or inferred from facial structure and frequently falls completely outside the distribution of any finite image database (*out-of-distribution* cases).
3. **No Anatomical Standard or Factual Validity**
   No result returned by FaceLotus represents a biological norm, anatomical standard, or factual depiction of any real person. Outputs should be regarded strictly as arbitrary, speculative algorithmic pairings.

---

## Privacy & Anonymity

> [!IMPORTANT]
> - **No Facial Imagery in `dataset/bodys.bin`:** The gallery container stores **no faces**, making it impossible to visually recognize or identify any individual from the database.
> - **100% Local Offline Execution:** Uploaded portrait photos are processed strictly on your own PC — nothing is uploaded, transmitted, logged, or added to the gallery.

---
<img width="1280" height="640" alt="Untitled-1" src="https://github.com/user-attachments/assets/81061186-5c22-4224-844f-7342fe027146" />
## How It Works

| Step | Action | Details |
| :---: | --- | --- |
| **1** | **Upload a Portrait** | Drag & drop a photo, paste from clipboard (`Ctrl+V`), or select from `input_faces/`. |
| **2** | **Frame the Face** | Adjust the interactive `400×535` crop, pan, and zoom frame directly in the browser. |
| **3** | **Get Ranked Candidates** | FaceLotus compares visual embeddings (proportions, contours, symmetry, tone, and texture) and outputs the nearest matches from `dataset/bodys.bin`, optionally saving them to `output_matche/`. |

---

## Key Features

- **Local Browser Studio (`scripts/web_ui.py`)**
  - Interactive upload, paste (`Ctrl+V`), crop, pan & zoom (`400×535` frame).
  - Adjustable match count (`TOP_K`), ensemble weight slider, Z-score normalization toggle, and optional similarity scores.
  - Instant switching between `Ensemble` (recommended), `DINOv3`, `SigLIP2`, and side-by-side `Compare All 3` views.
  - One-click clearing of UI results and saved files in `output_matche/`.
  - Built-in **Tools** tab with a live console to run batch matching, evaluation, gallery packing, and fine-tuning directly from the browser.
- **Zero-Unpack Binary Gallery (`dataset/bodys.bin`)**
  - Stores the entire gallery in a single binary container with fast `O(1)` offset-based random access — no extracting thousands of loose files.
- **Batch Processing & Evaluation**
  - Match whole folders of input portraits (`find_ensemble.py`, `find_DINOv3.py`, `find_SigLIP2.py`).
  - Score same-domain visual consistency on a `0–100` scale and generate `similarity_report.txt` (`evaluate_matches.py`).
- **Custom Fine-Tuning Pipeline**
  - Fine-tune both embedding encoders on custom paired `faces ↔ bodys` datasets (`train_DINOv3.py`, `train_SigLIP2.py`).

### Under the Hood

FaceLotus combines two complementary vision encoders through **Z-score ensemble fusion** (with auto-calibrated weights stored in `features/ensemble_weights.json`):

| Engine | Primary Visual Focus | Preprocessing |
| --- | --- | --- |
| **DINOv3** | Global shape, contours, and proportions | Clean RGB + proportion-preserving letterbox |
| **SigLIP 2** | Color tone, surface texture, and local details | LAB-CLAHE enhancement + letterbox |

---

## Pretrained Assets

All pretrained assets are hosted on Hugging Face and synced automatically by `setup.bat` / `update.bat`:

| Asset | Repository | Contents |
| --- | --- | --- |
| **Models & Indexes** | [`hola-go/FaceLotus-models`](https://huggingface.co/hola-go/FaceLotus-models) | `features/` and `models_trained/` |
| **Gallery Container** | [`hola-go/FaceLotus-dataset`](https://huggingface.co/datasets/hola-go/FaceLotus-dataset) | `dataset/bodys.bin` (no faces) |

---

## Quick Start

1. Install **Python 3.11** (make sure to check **Add python.exe to PATH**).
2. Run **`setup.bat`** and select an installation mode:

   | Mode | Option | Approximate Size | What It Does |
   | :---: | --- | :---: | --- |
   | `1` | **Search Only** | ~6–7 GB | Creates `.venv` and downloads `features/`, `models_trained/`, and `dataset/bodys.bin`. |
   | `2` | **Search + Training** | ~8–9 GB | Also creates training folders and downloads base `siglip2-base` & `dinov3-vitb16` weights (*Meta DINOv3 requires approved HF access & token*). |
   | `3` | **Update** | Fast sync | Updates `features/`, `models_trained/`, and `dataset/bodys.bin` from Hugging Face. |

3. Choose your hardware mode in `setup.bat`:
   - **1** — NVIDIA GPU (`torch 2.6.0` + CUDA 12.4)
   - **2** — NVIDIA RTX 50xx (latest `torch` + CUDA 12.8)
   - **3** — CPU only
4. Launch **`run_WebUI.bat`** (or **`run.bat`** for the CLI menu).
5. Run **`update.bat`** anytime to check for GitHub code updates and sync Hugging Face assets.

---

## Included Scripts

| Script | Purpose |
| --- | --- |
| `scripts/web_ui.py` & `scripts/web_ui.html` | Local browser studio for interactive portrait-to-"lotus" matching and running tools |
| `scripts/find_ensemble.py` | Batch ensemble search on `input_faces/` (auto-calibrates weights if `dataset/faces/` exists) |
| `scripts/find_DINOv3.py` | Batch search using shape/proportion embeddings (`DINOv3`) |
| `scripts/find_SigLIP2.py` | Batch search using tone/texture embeddings (`SigLIP 2`) |
| `scripts/evaluate_matches.py` | Evaluates `*_0` vs `*_1..` matches in `output_matche/` and writes `similarity_report.txt` |
| `scripts/pack_dataset.py` | Packs `dataset/bodys/` into `dataset/bodys.bin` and verifies container integrity |
| `scripts/train_DINOv3.py` | Fine-tunes `DINOv3` on paired `dataset/faces/` ↔ `dataset/bodys/` |
| `scripts/train_SigLIP2.py` | Fine-tunes `SigLIP 2` vision tower on paired `dataset/faces/` ↔ `dataset/bodys/` |
| `scripts/install_assets.py` | Creates required folders and syncs pretrained assets from Hugging Face |
| `scripts/update_all.py` | Checks GitHub updates and syncs Hugging Face assets |

---

## Project Structure

```text
FaceLotus/
├── scripts/                 # Search, training, evaluation, packing & WebUI
├── setup.bat                # Installer & Hugging Face sync
├── update.bat               # GitHub + Hugging Face update checker
├── run_WebUI.bat            # Launch WebUI in browser
├── LICENSE                  # MIT License (source code only)
└── README.md
```

---

## Licenses

Source code in this repository is licensed under the **[MIT License](LICENSE)**. This license does **not** cover third-party model weights or dataset imagery:

- **DINOv3** (`facebook/dinov3-vitb16-pretrain-lvd1689m`) — Meta DINOv3 License
- **SigLIP 2** (`google/siglip2-base-patch16-224`) — Apache-2.0
- **`dataset/bodys.bin`** — excluded from the MIT code license; provided separately on Hugging Face.

---

## Scientific Note

> [!NOTE]
> *Empirical studies and current scientific literature have **not confirmed** any reliable correlation or causal correspondence between human facial morphology and intimate ("lotus") anatomy. Individual anatomical traits vary widely and independently of facial appearance, and no machine-learning model or embedding similarity search can validly predict one from the other.*

<div align="center">
<sub>FaceLotus · Local Experimental Project · No Cloud Uploads · 18+</sub>
</div>

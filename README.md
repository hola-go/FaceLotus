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

[Disclaimer](#important-disclaimer) · [Privacy](#privacy--anonymity) · [How It Works](#how-it-works) · [Features](#key-features) · [Quick Start](#quick-start) · [Custom .bin & Models](#custom-gallery-bin--custom-models-models_custom) · [Scripts](#included-scripts) · [Licenses](#licenses)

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

<div align="center">
<img width="1280" height="640" alt="Untitled-1" src="https://github.com/user-attachments/assets/81061186-5c22-4224-844f-7342fe027146" />
</div>

## How It Works

| Step | Action | Details |
| :---: | --- | --- |
| **1** | **Upload a Portrait** | Drag & drop a photo, paste from clipboard (`Ctrl+V`), or select from `input_faces/`. |
| **2** | **Frame the Face** | Adjust the interactive `400×535` crop, pan, and zoom frame directly in the browser. |
| **3** | **Get Ranked Candidates** | FaceLotus compares visual embeddings (proportions, contours, symmetry, tone, and texture) across all loaded `dataset/*.bin` galleries and outputs the nearest matches, optionally saving them to `output_matche/`. |

---

## Key Features

- **Local Browser Studio (`scripts/web_ui.py`)**
  - Interactive upload, paste (`Ctrl+V`), crop, pan & zoom (`400×535` frame).
  - Live **Models & Gallery (`.bin`)** status bar directly above **Matched Results** showing the active `DINOv3`/`SigLIP2` models, every loaded `.bin` file (image count + size), and a **Refresh** button.
  - Switch between `Official` and any custom trained models in `models_custom/` independently for **DINOv3** and **SigLIP2**.
  - Adjustable match count (`TOP_K`), ensemble weight slider, Z-score normalization toggle, and optional similarity scores.
  - Instant switching between `Ensemble` (recommended), `DINOv3`, `SigLIP2`, and side-by-side `Compare All 3` views.
  - Source `.bin` badge shown on result cards whenever multiple `.bin` galleries are loaded.
  - Built-in **Tools** tab with a live console to run batch matching, evaluation, named `.bin` packing, and custom fine-tuning directly from the browser.
- **Multi-Container Zero-Unpack Gallery (`dataset/*.bin`)**
  - `dataset/bodys.bin` remains the main official container (synced via `update.bat`).
  - Drop in any extra `*.bin` files and search automatically loads all of them with collision-free keys (`<bin_name>::<filename>`).
  - **Incremental Indexing:** adding a new `.bin` encodes only the new images without rebuilding the cached `bodys.bin` index.
- **Batch Processing & Evaluation**
  - Match whole folders of input portraits (`find_ensemble.py`, `find_DINOv3.py`, `find_SigLIP2.py`) using selected models across all `dataset/*.bin`.
  - Score same-domain visual consistency on a `0–100` scale and generate `similarity_report.txt` (`evaluate_matches.py`).
- **Custom Fine-Tuning Pipeline (`models_custom/`)**
  - Fine-tune `DINOv3` and/or `SigLIP 2` directly from `models_trained/` (**no `models_base/` or Meta token required**) and save safely to `models_custom/<name>/` without overwriting official weights.

### Under the Hood

FaceLotus combines two complementary vision encoders through **Z-score ensemble fusion** (with auto-calibrated weights stored in `features/ensemble_weights.json`):

| Engine | Primary Visual Focus | Preprocessing |
| --- | --- | --- |
| **DINOv3** | Global shape, contours, and proportions | Clean RGB + proportion-preserving letterbox |
| **SigLIP 2** | Color tone, surface texture, and local details | LAB-CLAHE enhancement + letterbox |

Because fusion happens strictly at search time (Z-score late fusion), **DINOv3** and **SigLIP 2** are independent — you can use a custom `DINOv3` together with the official `SigLIP 2`, or vice versa.

---

## Pretrained Assets

All official pretrained assets are hosted on Hugging Face and synced automatically by `setup.bat` / `update.bat`:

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
   | `2` | **Search + Custom Training** | ~6–7 GB | Same download, plus creates `dataset/faces/`, `dataset/bodys/`, and `models_custom/` for creating custom `.bin` galleries and fine-tuning from `models_trained/` (*no `models_base/` or Meta token needed*). |
   | `3` | **Update** | Fast sync | Updates `features/`, `models_trained/`, and `dataset/bodys.bin` from Hugging Face without touching your custom `*.bin` or `models_custom/`. |

3. Choose your hardware mode in `setup.bat`:
   - **1** — NVIDIA GPU (`torch 2.6.0` + CUDA 12.4)
   - **2** — NVIDIA RTX 50xx (latest `torch` + CUDA 12.8)
   - **3** — CPU only
4. Launch **`run_WebUI.bat`** (or **`run.bat`** for the CLI menu).
5. Run **`update.bat`** anytime to check for GitHub code updates and sync official Hugging Face assets.

---

## Custom Gallery (`.bin`) & Custom Models (`models_custom/`)

### 1. Creating and Adding Your Own `.bin` Gallery

`dataset/bodys.bin` is the main official gallery and is updated automatically by `update.bat`. Your own `.bin` files live right alongside it in `dataset/` and are **never overwritten by updates**.

#### Step-by-step
1. Put your images (`.jpg`, `.jpeg`, `.png`, or `.webp`) into **`dataset/bodys/`**.
   *(Tip: for privacy, use simple numeric filenames like `0001.jpg`, `0002.jpg`, because filenames are stored in the `.bin` header.)*
2. Pack the folder into a named `.bin` file:
   - **Via WebUI:** open **Tools (Scripts)** → **Pack Gallery to .bin** → enter a name (e.g. `my_pack`) → click **Run `pack_dataset.py`**.
     - Leaving the field empty creates `dataset/bodys_custom.bin`.
     - Entering `bodys` overwrites the main `dataset/bodys.bin` *(for maintainers)*.
   - **Via CLI:**
     ```bat
     .venv\Scripts\python.exe -B scripts\pack_dataset.py --name my_pack
     ```
     You can also pack any custom folder directly with `--source`:
     ```bat
     .venv\Scripts\python.exe -B scripts\pack_dataset.py --name my_pack --source D:\path\to\images
     ```
3. **Automatic Detection & Indexing:**
   - The script verifies the new container and writes `dataset/my_pack.bin`. Your source files in `dataset/bodys/` remain untouched.
   - Open the **Search** tab (or click **Refresh** above **Matched Results**): the new `.bin` appears automatically alongside `bodys.bin`.
   - On your next search, FaceLotus performs **incremental indexing** — it reuses all cached vectors from `bodys.bin` and only encodes the newly added images from `my_pack.bin`.
   - To **remove** a custom gallery, simply delete `dataset/my_pack.bin` and click **Refresh** (the index updates on the next search).

> [!TIP]
> Adding a new `.bin` gallery without retraining expands the candidate pool using the existing model. That works well when the new images share a similar framing/style and the underlying model generalizes beyond its training set (check `test_metrics` in `training_report.json` compared to random guessing `1 / pairs`).

---

### 2. Fine-Tuning Your Own Model (`models_custom/`)

Custom training creates an **independent fork** inside `models_custom/<name>/` starting from `models_trained/` (full backbone + existing `projection_heads.pt`). You **do not need `models_base/` or a Meta HF token**.

#### Step-by-step
1. Prepare paired datasets with **matching image counts** (minimum **20 pairs** required for train/val/test split):
   - **`dataset/faces/`** — portrait images
   - **`dataset/bodys/`** — corresponding gallery images
   *(Strongly recommended: use matching filename stems, e.g. `0001.jpg` ↔ `0001.jpg`, so pairing is exact rather than alphabetical.)*
2. Start training:
   - **Via WebUI:** open **Tools (Scripts)** → **Train DINOv3** or **Train SigLIP2**:
     - **Start from model:** select `Official (dinov3_geom)` / `Official (siglip2_geom)` (or an existing `Custom: ...` model to continue further).
     - **Save as folder in models_custom/:** enter a name (e.g. `dinov3_custom_v1` / `siglip2_custom_v1`).
     - Click **Run**.
   - **Via CLI:**
     ```bat
     .venv\Scripts\python.exe -B scripts\train_DINOv3.py --base-model official --save-name dinov3_custom_v1
     .venv\Scripts\python.exe -B scripts\train_SigLIP2.py --base-model official --save-name siglip2_custom_v1
     ```
   When continuing from an existing trained model, the script automatically loads its `head_face` + `head_body` weights, uses gentler learning rates (`2e-6` backbone / `5e-5` heads), and prints **`Baseline (BEFORE)`** validation metrics so you can compare against the new best epoch.
3. **Check Results:**
   - Every custom run saves a complete checkpoint (`config.json`, `model.safetensors`, `preprocessor_config.json`, `projection_heads.pt`) plus **`training_report.json`** inside `models_custom/<name>/`.
   - Always check `baseline_metrics`, `best_val_mrr`, and `test_metrics` — **if a small dataset lowers validation quality compared to the baseline, keep using `Official`!**
4. **Use Your Custom Model:**
   - In the WebUI **Search** tab under **2. Model & Options**, pick your model in **`DINOv3 Model`** and/or **`SigLIP2 Model`**.
   - The status bar directly above **3. Matched Results** updates immediately to show which models are active.
   - Batch search scripts in **Tools** automatically use the models currently selected in the WebUI (or pass them via CLI):
     ```bat
     .venv\Scripts\python.exe -B scripts\find_ensemble.py --dino-model custom:dinov3_custom_v1 --siglip-model custom:siglip2_custom_v1
     ```
   - Each custom model maintains its own separate cache file in `features/` (`body_index_*_custom_*.npz`), so switching between `Official` and `Custom` never overwrites the official index.

#### What Happens When Official Models Update (`v1` → `v2`)?
- **`update.bat`** updates only `models_trained/`, `features/` (official indexes), and `dataset/bodys.bin`.
- **Custom `*.bin` galleries** are kept untouched and automatically re-indexed for `v2` on the next search.
- **`models_custom/` checkpoints** are kept untouched and remain independent; they do **not** automatically merge `v2` changes. To combine your data with `v2`, simply run fine-tuning again starting from the updated `official` model.

<details>
<summary><b>Maintainer / Author-Only CLI Options</b></summary>

- To download the original base weights (`models_base/siglip2-base` and gated `models_base/dinov3-vitb16`), run:
  ```bat
  .venv\Scripts\python.exe -B scripts\install_assets.py --mode train --author-base
  ```
- To train directly from `models_base/` and save into the official `models_trained/` folder:
  ```bat
  .venv\Scripts\python.exe -B scripts\train_DINOv3.py --base-model base --save-name official
  .venv\Scripts\python.exe -B scripts\train_SigLIP2.py --base-model base --save-name official
  ```
</details>

---

## Included Scripts

| Script | Purpose |
| --- | --- |
| `scripts/web_ui.py` & `scripts/web_ui.html` | Local browser studio for search, model/`.bin` selection, status bar, and running tools |
| `scripts/model_registry.py` | Discovers `Official`, `Custom`, and `Base` checkpoints and manages isolated index caches |
| `scripts/pack_dataset.py` | Packs `dataset/bodys/` into named `dataset/<name>.bin` containers and handles multi-`.bin` loading |
| `scripts/find_ensemble.py` | Batch ensemble search across all `dataset/*.bin` (supports `--dino-model` / `--siglip-model`) |
| `scripts/find_DINOv3.py` | Batch search using shape/proportion embeddings (`DINOv3`) across all `dataset/*.bin` |
| `scripts/find_SigLIP2.py` | Batch search using tone/texture embeddings (`SigLIP 2`) across all `dataset/*.bin` |
| `scripts/evaluate_matches.py` | Evaluates `*_0` vs `*_1..` matches in `output_matche/` and writes `similarity_report.txt` |
| `scripts/train_DINOv3.py` | Fine-tunes `DINOv3` from `--base-model` and saves to `models_custom/<name>/` (or `official`) |
| `scripts/train_SigLIP2.py` | Fine-tunes `SigLIP 2` from `--base-model` and saves to `models_custom/<name>/` (or `official`) |
| `scripts/install_assets.py` | Creates required folders and syncs official pretrained assets from Hugging Face |
| `scripts/update_all.py` | Checks GitHub updates and syncs official Hugging Face assets |

---

## Project Structure

```text
FaceLotus/
├── scripts/                 # Search, training, registry, evaluation, packing & WebUI
├── dataset/                 # bodys.bin (official) + any custom *.bin (+ faces/ & bodys/ for training)
├── models_trained/          # Official models synced from Hugging Face
├── models_custom/           # User fine-tuned models (never overwritten by update.bat)
├── features/                # Cached gallery indexes (*.npz) & ensemble weights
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
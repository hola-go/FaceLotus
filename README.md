# FaceLotus

Cross-domain visual matching and reference-guided synthesis studio powered by **DINOv3**, **SigLIP 2**, **Qwen3-VL**, **Qwen-Image 2.1**, and **FLUX.2 [klein]**.

## Features
- **Cross-Domain Retrieval (`DINOv3` + `SigLIP2` + `Ensemble`)**: Dual-head contrastive matching with proportion-preserving letterbox preprocessing and Z-score ensemble fusion.
- **Zero-Unpack Gallery (`bodys.bin`)**: Fast O(1) offset-based random access without extracting files.
- **Browser Studio (`scripts/web_ui.py`)**:
  - Drag & drop / clipboard (`Ctrl+V`) upload with interactive `400x535` crop & zoom frame.
  - Instant comparison tabs (`Ensemble`, `DINOv3`, `SigLIP2`, `Compare All 3`).
  - Dynamic multi-reference synthesis (`Qwen-Image 2.1` / `FLUX.2 [klein]` + `LoRA` previews) with live progress bar.
  - Built-in **Tools** tab to run batch matching, evaluation, packing, and training from the browser.
  
<img width="1280" height="640" alt="pr" src="https://github.com/user-attachments/assets/7b486498-b23c-4423-9e92-6ea645a8120d" />

## Pretrained Assets (Hugging Face)
- Trained models & feature indexes: [`hola-go/FaceLotus-models`](https://huggingface.co/hola-go/FaceLotus-models)
- Gallery container (`dataset/bodys.bin`): [`hola-go/FaceLotus-dataset`](https://huggingface.co/datasets/hola-go/FaceLotus-dataset)

## Quick Start
1. Install **Python 3.11** (check *Add python.exe to PATH*).
2. Run **`setup.bat`** and choose a mode:
   - **1 - Search Only (~6-7 GB)**: `.venv`, `features/`, `models_trained/`, `dataset/bodys.bin`.
   - **2 - Search + Training (~8-9 GB)**: also creates training folders and downloads `siglip2-base` & `dinov3-vitb16` (Meta DINOv3 requires HF access approval & token).
   - **3 - Search + Training + Qwen (~9-11 GB)**: full setup including `bin/sd/`, `bin/llama/`, and `models/` directories.
   - **4 - Update**: fast sync of updated `features/`, `models_trained/`, and `dataset/bodys.bin` from Hugging Face.
3. Launch **`run_WebUI.bat`** (or **`run.bat`** for CLI menu). Use **`update.bat`** to check GitHub and Hugging Face updates.

## Project Structure
```text
FaceLotus/
├── scripts/                 # Python modules & WebUI frontend
├── setup.bat                # Installer & HuggingFace sync
├── update.bat               # GitHub + HuggingFace update checker
├── run_WebUI.bat            # Launch WebUI in browser
├── LICENSE                  # MIT License
└── README.md
```

## Licenses
Code in this repository is licensed under the [MIT License](LICENSE). Third-party weights and binaries are downloaded separately under their upstream licenses:
- **DINOv3** (`facebook/dinov3-vitb16-pretrain-lvd1689m`) — Meta DINOv3 License
- **SigLIP 2** (`google/siglip2-base-patch16-224`) & **Qwen3 / Qwen-Image** — Apache-2.0
- **llama.cpp** & **stable-diffusion.cpp** — MIT
- **FLUX.2 [klein] 9B** — FLUX Non-Commercial License

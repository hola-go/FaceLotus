# FaceLotus

**Upload a portrait photo — explore visually matched "lotus" references locally.**

FaceLotus is an experimental offline application that takes an uploaded face photo and searches a local gallery (`dataset/bodys.bin`) for the closest visually matching intimate feminine references — softly referred to here as **"lotus"**. DINOv3 and SigLIP 2 are used strictly as the underlying search engines.

Everything runs **100% locally** on your PC. **`dataset/bodys.bin` contains no facial images**, so it is impossible to recognize or identify any person from the gallery.

> **No Offense Intended:** This project is not intended to offend, demean, stereotype, or judge anyone. It is published strictly as an exploratory machine-learning experiment (`18+`, lawful/consenting datasets only).

## ⚠️ Do Not Trust or Rely on Results
**Outputs are NOT accurate, NOT an anatomical standard, and NOT a reliable prediction.**
- Matching accuracy is low: a nearest-neighbor search is always forced to return the closest available items (`#1`–`#10`) from a finite database, even when no real similarity exists.
- Individual genetic, developmental, congenital, and atypical phenotypic variations are independent of facial structure and frequently fall outside any dataset.
- Scientific research conducted to date has **not confirmed** any reliable correspondence between facial morphology and intimate ("lotus") anatomy.

## Quick Start
1. Install **Python 3.11** (check *Add python.exe to PATH*).
2. Run **`setup.bat`** (choose `1` Search Only, `2` Search + Training, or `3` Update).
3. Launch **`run_WebUI.bat`** (or **`run.bat`**). Use **`update.bat`** to check updates.

## Assets & License
- Models & indexes: [hola-go/FaceLotus-models](https://huggingface.co/hola-go/FaceLotus-models)
- Gallery (`dataset/bodys.bin`): [hola-go/FaceLotus-dataset](https://huggingface.co/datasets/hola-go/FaceLotus-dataset)
- Code is licensed under the [MIT License](LICENSE) (third-party weights **DINOv3** / **SigLIP 2** and dataset imagery remain under their own licenses).

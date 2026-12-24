import os
import sys

sys.dont_write_bytecode = True

import json
import zipfile
import shutil
import argparse
import urllib.request
from pathlib import Path

_ROOT_ENV = Path(__file__).resolve().parent.parent
os.environ["HF_HOME"] = str(_ROOT_ENV / "huggingface_cache")
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"

from huggingface_hub import snapshot_download, hf_hub_download

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent

HF_USER_REPO = "hola-go/FaceLotus-models"
HF_DATASET_REPO = "hola-go/FaceLotus-dataset"

BASE_SIGLIP_REPO = "google/siglip2-base-patch16-224"
BASE_DINO_REPO = "facebook/dinov3-vitb16-pretrain-lvd1689m"

SEARCH_DIRS = [
    "dataset",
    "input_faces",
    "features",
    "models_trained/dinov3_geom",
    "models_trained/siglip2_geom",
    "output_matche/DINOv3",
    "output_matche/SigLIP2",
    "output_matche/ensemble",
]

TRAIN_DIRS = [
    "dataset/faces",
    "dataset/bodys",
    "models_base/dinov3-vitb16",
    "models_base/siglip2-base",
]

QWEN_DIRS = [
    "models/Qwen-Image-2.1",
    "models/FLUX-2-Klein",
    "models/LoRa",
    "bin/llama",
    "bin/sd",
    "output_qwen",
]


def ensure_dirs(need_train: bool = False, need_qwen: bool = False):
    dirs = list(SEARCH_DIRS)
    if need_train:
        dirs.extend(TRAIN_DIRS)
    if need_qwen:
        dirs.extend(QWEN_DIRS)
    for rel in dirs:
        (ROOT / rel).mkdir(parents=True, exist_ok=True)
    print("[OK] Required project directories ready.")


def _http_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "FaceLotus-Installer/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(url: str, dst: Path):
    print(f"  Downloading {dst.name}...")
    req = urllib.request.Request(url, headers={"User-Agent": "FaceLotus-Installer/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dst, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        width = 28
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            mb_done = done / (1024 * 1024)
            if total > 0:
                mb_tot = total / (1024 * 1024)
                ratio = min(1.0, done / total)
                filled = int(width * ratio)
                bar = "#" * filled + "-" * (width - filled)
                print(f"\r  [{bar}] {int(ratio * 100):3d}% ({mb_done:.1f}/{mb_tot:.1f} MB)", end="", flush=True)
            else:
                print(f"\r  Downloaded {mb_done:.1f} MB...", end="", flush=True)
    print()


def _extract_bins_flat(zip_path: Path, target_dir: Path):
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            fname = Path(info.filename).name
            if not fname.lower().endswith((".exe", ".dll")):
                continue
            out_path = target_dir / fname
            with zf.open(info, "r") as src, open(out_path, "wb") as dst:
                shutil.copyfileobj(src, dst)


def install_github_release_bins(repo: str, target_dir: Path, exe_check: str, hw_mode: str, is_sd: bool):
    if (target_dir / exe_check).is_file():
        print(f"[SKIP] {target_dir.name}/{exe_check} already exists.")
        return

    print(f"\n[BIN] Fetching release from {repo}...")
    releases = _http_json(f"https://api.github.com/repos/{repo}/releases?per_page=10")
    if isinstance(releases, dict):
        releases = [releases]

    urls = []
    for rel in releases:
        assets = rel.get("assets", [])
        if not assets:
            continue
        found = []
        if hw_mode in ("cu124", "cu128"):
            if is_sd:
                main_zips = [a for a in assets if "win-cuda" in a["name"].lower() and a["name"].lower().endswith("-x64.zip")]
                rt_zips = [a for a in assets if "cudart" in a["name"].lower() and "win-cu" in a["name"].lower() and a["name"].lower().endswith("-x64.zip")]
                if main_zips:
                    found.append((main_zips[0]["name"], main_zips[0]["browser_download_url"]))
                    if rt_zips:
                        found.append((rt_zips[0]["name"], rt_zips[0]["browser_download_url"]))
            else:
                # Prefer CUDA 12.4 if present, otherwise pick any latest win-cuda-*-x64.zip + matching cudart
                c12 = [a for a in assets if "bin-win-cuda-12.4-x64.zip" in a["name"].lower()]
                r12 = [a for a in assets if "cudart-llama-bin-win-cuda-12.4-x64.zip" in a["name"].lower()]
                if c12:
                    found.append((c12[0]["name"], c12[0]["browser_download_url"]))
                    if r12:
                        found.append((r12[0]["name"], r12[0]["browser_download_url"]))
                else:
                    c_any = [a for a in assets if "bin-win-cuda-" in a["name"].lower() and "cudart" not in a["name"].lower() and a["name"].lower().endswith("-x64.zip")]
                    r_any = [a for a in assets if "cudart-llama-bin-win-cuda-" in a["name"].lower() and a["name"].lower().endswith("-x64.zip")]
                    if c_any:
                        found.append((c_any[0]["name"], c_any[0]["browser_download_url"]))
                        if r_any:
                            found.append((r_any[0]["name"], r_any[0]["browser_download_url"]))
        else:
            for a in assets:
                n = a["name"].lower()
                if is_sd and ("win-avx2-x64.zip" in n or "win-cpu-x64.zip" in n):
                    found.append((a["name"], a["browser_download_url"]))
                elif (not is_sd) and "bin-win-cpu-x64.zip" in n:
                    found.append((a["name"], a["browser_download_url"]))
        if found:
            urls = found
            break

    if not urls:
        print(f"[WARN] Could not auto-detect Windows ZIP asset in {repo}. Download manually into {target_dir}")
        return

    tmp_dir = ROOT / "_tmp_dl"
    tmp_dir.mkdir(exist_ok=True)
    try:
        for name, url in urls:
            zpath = tmp_dir / name
            _download_file(url, zpath)
            _extract_bins_flat(zpath, target_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if (target_dir / exe_check).is_file():
        print(f"[OK] Installed {target_dir.name}/{exe_check}")
    else:
        print(f"[WARN] Extracted {repo}, but {exe_check} not found in {target_dir}")


def download_user_hf(hf_repo: str, token: str | None) -> str | None:
    if not hf_repo or "YOUR_HF_USERNAME" in hf_repo:
        print("\n[SKIP] HF_USER_REPO is not set.")
        return token
    print(f"\n[HF] Syncing features/ and models_trained/ from {hf_repo}...")
    try:
        snapshot_download(
            repo_id=hf_repo,
            local_dir=str(ROOT),
            allow_patterns=["features/*", "models_trained/*"],
            token=token or None,
        )
        print("[OK] features/ and models_trained/ are up to date.")
        return token
    except Exception as e:
        if not token:
            entered = input("Private/gated models repo? Enter HuggingFace READ token (hf_..., or Enter to skip): ").strip() or None
            if entered:
                try:
                    snapshot_download(
                        repo_id=hf_repo,
                        local_dir=str(ROOT),
                        allow_patterns=["features/*", "models_trained/*"],
                        token=entered,
                    )
                    print("[OK] features/ and models_trained/ are up to date.")
                    return entered
                except Exception as e2:
                    e = e2
        print(f"[WARN] Could not sync {hf_repo}: {e}")
        return token


def download_base_models(token: str | None):
    siglip_dir = ROOT / "models_base" / "siglip2-base"
    if not (siglip_dir / "config.json").is_file():
        print(f"\n[HF] Downloading {BASE_SIGLIP_REPO}...")
        snapshot_download(repo_id=BASE_SIGLIP_REPO, local_dir=str(siglip_dir), token=token or None)
        print("[OK] siglip2-base ready.")
    else:
        print("[SKIP] models_base/siglip2-base already exists.")

    dino_dir = ROOT / "models_base" / "dinov3-vitb16"
    if not (dino_dir / "config.json").is_file():
        print(f"\n[HF] Downloading {BASE_DINO_REPO} (gated Meta repo)...")
        tok = token or os.environ.get("HF_TOKEN") or ""
        if not tok:
            tok = input("Enter HF_TOKEN with approved access to facebook/dinov3-vitb16 (or Enter to skip): ").strip()
        if not tok:
            print("[SKIP] Skipped dinov3-vitb16 (no HF token).")
            return
        try:
            snapshot_download(repo_id=BASE_DINO_REPO, local_dir=str(dino_dir), token=tok)
            print("[OK] dinov3-vitb16 ready.")
        except Exception as e:
            print(f"[WARN] Could not download dinov3-vitb16: {e}")
    else:
        print("[SKIP] models_base/dinov3-vitb16 already exists.")


def download_dataset_bin(dataset_repo: str, token: str | None) -> str | None:
    dst = ROOT / "dataset" / "bodys.bin"
    if not dataset_repo:
        return token
    print(f"\n[HF] Syncing dataset/bodys.bin from {dataset_repo}...")
    try:
        hf_hub_download(
            repo_id=dataset_repo,
            filename="dataset/bodys.bin",
            repo_type="dataset",
            local_dir=str(ROOT),
            token=token or None,
        )
        print("[OK] dataset/bodys.bin is up to date.")
        return token
    except Exception as e:
        if not token:
            entered = input("Dataset gated/private. Enter HuggingFace READ token (hf_..., or Enter to skip): ").strip() or None
            if entered:
                try:
                    hf_hub_download(
                        repo_id=dataset_repo,
                        filename="dataset/bodys.bin",
                        repo_type="dataset",
                        local_dir=str(ROOT),
                        token=entered,
                    )
                    print("[OK] dataset/bodys.bin is up to date.")
                    return entered
                except Exception as e2:
                    e = e2
        if dst.is_file():
            print(f"[WARN] Could not check HF update ({e}); keeping local dataset/bodys.bin.")
        else:
            print(f"[WARN] Could not download dataset/bodys.bin: {e}")
        return token


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["search", "train", "train_qwen", "update"], default="search")
    parser.add_argument("--hw", choices=["cu124", "cu128", "cpu"], default="cu124")
    parser.add_argument("--hf-repo", default=HF_USER_REPO)
    parser.add_argument("--hf-dataset-repo", default=HF_DATASET_REPO)
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""))
    args = parser.parse_args()

    need_train = args.mode in ("train", "train_qwen")
    need_qwen = (args.mode == "train_qwen")

    if args.mode != "update":
        ensure_dirs(need_train=need_train, need_qwen=need_qwen)

    tok = args.hf_token or None
    tok = download_user_hf(args.hf_repo, tok)
    tok = download_dataset_bin(args.hf_dataset_repo, tok)

    if need_qwen:
        install_github_release_bins("leejet/stable-diffusion.cpp", ROOT / "bin" / "sd", "sd-cli.exe", args.hw, is_sd=True)
        install_github_release_bins("ggml-org/llama.cpp", ROOT / "bin" / "llama", "llama-mtmd-cli.exe", args.hw, is_sd=False)

    if need_train:
        download_base_models(tok)

    print("\n[OK] Asset setup finished.")
    if need_qwen:
        print("Note: Place Qwen/FLUX2/LoRA weights into models/Qwen-Image-2.1/, models/FLUX-2-Klein/, models/LoRa/.")


if __name__ == "__main__":
    main()

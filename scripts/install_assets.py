import os
import sys

sys.dont_write_bytecode = True

import argparse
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
    "models_custom",
    "output_matche/DINOv3",
    "output_matche/SigLIP2",
    "output_matche/ensemble",
]

TRAIN_DIRS = [
    "dataset/faces",
    "dataset/bodys",
    "models_custom/dinov3_geom",
    "models_custom/siglip2_geom",
]


def ensure_dirs(need_train: bool = False):
    dirs = list(SEARCH_DIRS)
    if need_train:
        dirs.extend(TRAIN_DIRS)
    for rel in dirs:
        (ROOT / rel).mkdir(parents=True, exist_ok=True)
    print("[OK] Required project directories ready.")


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


def download_base_models_author_only(token: str | None):
    """Author-only helper (not invoked by setup.bat)."""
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["search", "train", "update"], default="search")
    parser.add_argument("--author-base", action="store_true", help="Author only: also download models_base/")
    parser.add_argument("--hf-repo", default=HF_USER_REPO)
    parser.add_argument("--hf-dataset-repo", default=HF_DATASET_REPO)
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""))
    args = parser.parse_args()

    need_train = (args.mode == "train")

    if args.mode != "update":
        ensure_dirs(need_train=need_train)

    tok = args.hf_token or None
    tok = download_user_hf(args.hf_repo, tok)
    tok = download_dataset_bin(args.hf_dataset_repo, tok)

    if args.author_base:
        download_base_models_author_only(tok)

    print("\n[OK] Asset setup finished.")
    if need_train and not args.author_base:
        print("Note: Custom training uses models_trained/ as starting point and saves to models_custom/.")


if __name__ == "__main__":
    main()

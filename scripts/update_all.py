import os
import sys

sys.dont_write_bytecode = True

import json
import shutil
import zipfile
import subprocess
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
for _p in (str(SCRIPT_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ["HF_HOME"] = str(ROOT / "huggingface_cache")

import install_assets

GITHUB_REPO = "hola-go/FaceLotus"
GITHUB_BRANCH = "main"


def _http_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "FaceLotus-Updater/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_zip(url: str, dst: Path):
    print(f"  Downloading {dst.name}...")
    req = urllib.request.Request(url, headers={"User-Agent": "FaceLotus-Updater/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dst, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        width = 28
        while True:
            chunk = resp.read(1024 * 128)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            mb_done = done / (1024 * 1024)
            if total > 0:
                ratio = min(1.0, done / total)
                filled = int(width * ratio)
                bar = "#" * filled + "-" * (width - filled)
                print(f"\r  [{bar}] {int(ratio * 100):3d}% ({mb_done:.1f}/{total / (1024 * 1024):.1f} MB)", end="", flush=True)
            else:
                print(f"\r  Downloaded {mb_done:.1f} MB...", end="", flush=True)
    print()


def check_and_update_github():
    print(f"\n[1/3] Checking GitHub ({GITHUB_REPO})...")
    git_dir = ROOT / ".git"
    if git_dir.is_dir() and shutil.which("git"):
        try:
            subprocess.run(["git", "fetch", "origin", GITHUB_BRANCH], cwd=ROOT, check=True, capture_output=True, text=True)
            cnt_res = subprocess.run(
                ["git", "rev-list", "--count", f"HEAD..origin/{GITHUB_BRANCH}"],
                cwd=ROOT, check=True, capture_output=True, text=True,
            )
            behind = int(cnt_res.stdout.strip() or "0")
            if behind == 0:
                print("[OK] GitHub code is up to date.")
                return

            print(f"[UPDATE] {behind} new commit(s) available on GitHub.")
            ans = input("Pull updates now? (y/n): ").strip().lower()
            if ans != "y":
                print("[SKIP] Skipped GitHub pull.")
                return

            pull_res = subprocess.run(
                ["git", "pull", "--ff-only", "origin", GITHUB_BRANCH],
                cwd=ROOT, capture_output=True, text=True,
            )
            if pull_res.returncode == 0:
                print("[OK] GitHub code updated.")
            else:
                print("[WARN] Could not fast-forward pull (local changes present):")
                print(pull_res.stderr or pull_res.stdout)
            return
        except Exception as e:
            print(f"[WARN] Git check failed: {e}")
            return

    # Fallback when downloaded as ZIP (no .git folder)
    sha_cache = ROOT / "features" / ".github_sha"
    try:
        info = _http_json(f"https://api.github.com/repos/{GITHUB_REPO}/commits/{GITHUB_BRANCH}")
        remote_sha = info["sha"][:12]
        commit_msg = (info.get("commit", {}).get("message") or "").splitlines()[0]
    except Exception as e:
        print(f"[WARN] Could not check GitHub API: {e}")
        return

    local_sha = sha_cache.read_text(encoding="utf-8").strip() if sha_cache.is_file() else ""
    if local_sha == remote_sha:
        print(f"[OK] GitHub code is up to date ({remote_sha}).")
        return

    print(f"[UPDATE] GitHub latest commit: {remote_sha} ({commit_msg})")
    ans = input("Download and update scripts from GitHub? (y/n): ").strip().lower()
    if ans != "y":
        print("[SKIP] Skipped GitHub update.")
        return

    tmp_zip = ROOT / "_tmp_github.zip"
    try:
        _download_zip(f"https://github.com/{GITHUB_REPO}/archive/refs/heads/{GITHUB_BRANCH}.zip", tmp_zip)
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                parts = Path(member.filename).parts
                if len(parts) < 2:
                    continue
                rel = Path(*parts[1:])
                if rel.name == "update.bat":
                    continue  # Avoid overwriting currently running .bat
                dst = ROOT / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src, open(dst, "wb") as out:
                    shutil.copyfileobj(src, out)
        sha_cache.parent.mkdir(parents=True, exist_ok=True)
        sha_cache.write_text(remote_sha, encoding="utf-8")
        print(f"[OK] Scripts updated to {remote_sha}.")
    except Exception as e:
        print(f"[WARN] GitHub ZIP update failed: {e}")
    finally:
        tmp_zip.unlink(missing_ok=True)


def main():
    print("==================================================")
    print("  FaceLotus - Update Checker (GitHub + HF)")
    print("==================================================")

    check_and_update_github()

    tok = os.environ.get("HF_TOKEN") or None
    print(f"\n[2/3] Checking HF models ({install_assets.HF_USER_REPO})...")
    tok = install_assets.download_user_hf(install_assets.HF_USER_REPO, tok)

    print(f"\n[3/3] Checking HF dataset ({install_assets.HF_DATASET_REPO})...")
    install_assets.download_dataset_bin(install_assets.HF_DATASET_REPO, tok)

    print("\n[OK] All update checks finished!")


if __name__ == "__main__":
    main()

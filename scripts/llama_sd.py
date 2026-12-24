import os
import sys

sys.dont_write_bytecode = True

import re
import random
import threading
import json
import subprocess
from pathlib import Path
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent

MODELS_ROOT = ROOT / "models"
QWEN_DIR = MODELS_ROOT / "Qwen-Image-2.1"
FLUX_DIR = MODELS_ROOT / "FLUX-2-Klein"
LORA_DIR = MODELS_ROOT / "LoRa"

OUTPUT_MATCHE_DIR = ROOT / "output_matche"
OUTPUT_DIR = ROOT / "output_qwen"

LLAMA_CLI = ROOT / "bin" / "llama" / "llama-mtmd-cli.exe"
SD_CLI = ROOT / "bin" / "sd" / "sd-cli.exe"

VIGGLE_TURBO_SIGMAS = "1.0,0.9375,0.875,0.75,0.5,0.25,0.0"
QWEN_TURBO_8_SIGMAS = "1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568,0.0"

DEFAULT_GEN_W, DEFAULT_GEN_H = 512, 672
FINAL_SIZE = (400, 525)
DEFAULT_SD_REFS = 3
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
LANCZOS = getattr(getattr(Image, "Resampling", Image), "LANCZOS")


def _normalize_family(raw_family: str) -> str:
    fam = str(raw_family or "").strip().lower()
    if not fam:
        return ""
    if "flux" in fam:
        return "flux"
    if "qwen" in fam:
        return "qwen"
    return fam


def _is_non_diffusion_gguf(filename: str) -> bool:
    low = filename.lower()
    if any(t in low for t in ("mmproj", "-vl", "_vl", "instruct", "text_encoder", "clip", "t5")):
        return True
    if re.search(r"qwen\d*[-_.]?\d+b\b", low):
        return True
    return False


def _find_first(folder: Path, patterns: tuple[str, ...]) -> Path | None:
    if not folder.is_dir():
        return None
    for pat in patterns:
        found = sorted(folder.glob(pat))
        if found:
            return found[0]
    return None


def find_vlm_files() -> tuple[Path | None, Path | None]:
    search_dirs = [d for d in (QWEN_DIR, MODELS_ROOT) if d.is_dir()]
    if MODELS_ROOT.is_dir():
        for sub in sorted(MODELS_ROOT.iterdir()):
            if sub.is_dir() and sub.name.lower() != "lora" and sub not in search_dirs:
                search_dirs.append(sub)

    vlm_path = None
    mmproj_path = None

    for folder in search_dirs:
        for jpath in sorted(folder.glob("*.json")):
            try:
                meta = json.loads(jpath.read_text(encoding="utf-8"))
            except Exception:
                continue
            role = str(meta.get("role") or "").strip().lower()
            fname = str(meta.get("filename") or jpath.with_suffix(".gguf").name).strip()
            fpath = folder / fname
            if not fpath.is_file():
                continue
            if role == "vlm" and vlm_path is None:
                vlm_path = fpath
            elif role == "mmproj" and mmproj_path is None:
                mmproj_path = fpath

    for folder in search_dirs:
        if mmproj_path is None:
            mmproj_path = _find_first(folder, ("*mmproj*.gguf",))
        if vlm_path is None:
            for p in sorted(folder.glob("*.gguf")):
                low = p.name.lower()
                if "mmproj" not in low and ("vl" in low or "vlm" in low):
                    vlm_path = p
                    break
        if vlm_path and mmproj_path:
            break

    return vlm_path, mmproj_path


def get_diffusion_models() -> dict[str, dict]:
    models: dict[str, dict] = {}
    vlm_global, mmproj_global = find_vlm_files()

    scan_dirs: list[tuple[Path, str]] = []
    if QWEN_DIR.is_dir():
        scan_dirs.append((QWEN_DIR, "qwen"))
    if FLUX_DIR.is_dir():
        scan_dirs.append((FLUX_DIR, "flux"))
    if MODELS_ROOT.is_dir():
        for sub in sorted(MODELS_ROOT.iterdir()):
            if sub.is_dir() and sub.name.lower() != "lora" and sub not in (QWEN_DIR, FLUX_DIR):
                scan_dirs.append((sub, _normalize_family(sub.name) or "qwen"))

    def build_entry(folder: Path, mpath: Path, default_fam: str, meta: dict | None = None) -> dict:
        meta = meta or {}
        fam = _normalize_family(meta.get("family") or mpath.name) or default_fam
        if fam not in ("qwen", "flux"):
            fam = default_fam
        low = mpath.name.lower()

        vae = None
        if meta.get("vae") and (folder / str(meta["vae"])).is_file():
            vae = folder / str(meta["vae"])
        if vae is None:
            vae = _find_first(folder, ("*vae*.safetensors", "*.safetensors"))

        llm = None
        if meta.get("llm") and (folder / str(meta["llm"])).is_file():
            llm = folder / str(meta["llm"])
        if llm is None:
            if fam == "flux":
                llm = _find_first(folder, ("*Qwen3*8B*.gguf", "*Qwen*B*.gguf", "*text_encoder*.gguf", "*llm*.gguf"))
                if llm is None:
                    for p in sorted(folder.glob("*.gguf")):
                        if p != mpath and _is_non_diffusion_gguf(p.name) and "mmproj" not in p.name.lower():
                            llm = p
                            break
            else:
                llm = _find_first(folder, ("*VL*.gguf", "*Instruct*.gguf"))
                if llm and "mmproj" in llm.name.lower():
                    llm = None
                if llm is None:
                    llm = vlm_global

        mmproj = None
        if meta.get("mmproj") and (folder / str(meta["mmproj"])).is_file():
            mmproj = folder / str(meta["mmproj"])
        elif fam == "qwen":
            mmproj = _find_first(folder, ("*mmproj*.gguf",)) or mmproj_global

        is_turbo = any(t in low for t in ("viggle", "turbo", "lightning"))
        if meta.get("steps") is not None:
            steps = int(meta["steps"])
        elif fam == "flux":
            steps = 4
        elif "viggle" in low:
            steps = 6
        elif is_turbo:
            steps = 8
        else:
            steps = 20

        if meta.get("cfg") is not None:
            cfg_val = float(meta["cfg"])
        elif fam == "flux" or is_turbo:
            cfg_val = 1.0
        else:
            cfg_val = 2.0

        sigmas = meta.get("sigmas")
        if sigmas is None and fam == "qwen" and is_turbo:
            if "viggle" in low and steps == 6:
                sigmas = VIGGLE_TURBO_SIGMAS
            elif steps == 8:
                sigmas = QWEN_TURBO_8_SIGMAS

        return {
            "type": fam,
            "path": mpath,
            "vae": vae,
            "llm": llm,
            "mmproj": mmproj,
            "steps": steps,
            "cfg": cfg_val,
            "sigmas": sigmas,
            "display_name": str(meta.get("name") or mpath.name).strip(),
        }

    for folder, default_fam in scan_dirs:
        declared_non_diff = set()
        for jpath in sorted(folder.glob("*.json")):
            try:
                meta = json.loads(jpath.read_text(encoding="utf-8"))
            except Exception:
                continue
            role = str(meta.get("role") or "").strip().lower()
            fname = str(meta.get("filename") or jpath.with_suffix(".gguf").name).strip()
            if role and role != "diffusion":
                declared_non_diff.add(fname)
                continue
            mpath = folder / fname
            if role == "diffusion" and mpath.is_file() and fname not in models:
                models[fname] = build_entry(folder, mpath, default_fam, meta)

        for mpath in sorted(folder.glob("*.gguf")):
            if mpath.name in models or mpath.name in declared_non_diff:
                continue
            if _is_non_diffusion_gguf(mpath.name):
                continue
            jmeta = {}
            jpath = mpath.with_suffix(".json")
            if jpath.is_file():
                try:
                    jmeta = json.loads(jpath.read_text(encoding="utf-8"))
                except Exception:
                    jmeta = {}
            models[mpath.name] = build_entry(folder, mpath, default_fam, jmeta)

    return models


def list_diffusion_models() -> list[str]:
    return list(get_diffusion_models().keys())


def list_diffusion_models_info() -> list[dict]:
    return [
        {
            "filename": name,
            "name": cfg.get("display_name") or name,
            "family": cfg["type"],
        }
        for name, cfg in get_diffusion_models().items()
    ]


def list_loras() -> list[str]:
    if not LORA_DIR.is_dir():
        return []
    return sorted(p.name for p in LORA_DIR.glob("*.safetensors"))


def list_loras_info() -> list[dict]:
    if not LORA_DIR.is_dir():
        return []
    items = []
    for p in sorted(LORA_DIR.glob("*.safetensors")):
        info = {
            "name": p.name,
            "model": "",
            "description": "",
            "trigger": "",
            "preview": "",
            "default_weight": 1.0,
        }
        jpath = p.with_suffix(".json")
        if jpath.is_file():
            try:
                data = json.loads(jpath.read_text(encoding="utf-8"))
                info["model"] = _normalize_family(data.get("model") or "")
                info["description"] = str(data.get("description") or "").strip()
                info["trigger"] = str(data.get("trigger") or "").strip()
                if data.get("default_weight") is not None:
                    info["default_weight"] = float(data.get("default_weight"))
                prev = str(data.get("preview") or "").strip()
                if prev and (LORA_DIR / prev).is_file():
                    info["preview"] = prev
            except Exception:
                pass
        if not info["model"]:
            stem_fam = _normalize_family(p.stem)
            if stem_fam in ("qwen", "flux"):
                info["model"] = stem_fam
        if not info["preview"]:
            for ext in (".jpg", ".jpeg", ".png", ".webp"):
                for cand in (p.with_suffix(ext), p.with_name(f"{p.stem}.preview{ext}")):
                    if cand.is_file():
                        info["preview"] = cand.name
                        break
                if info["preview"]:
                    break
        items.append(info)
    return items


def check_files() -> list[str]:
    missing = [str(p) for p in (LLAMA_CLI, SD_CLI) if not p.exists()]
    vlm, mmproj = find_vlm_files()
    if vlm is None:
        missing.append(f"No VLM .gguf found in {QWEN_DIR}")
    if mmproj is None:
        missing.append(f"No mmproj .gguf found in {QWEN_DIR}")
    if not list_diffusion_models():
        missing.append(f"No diffusion models (*.gguf) found in {MODELS_ROOT}")
    return missing


def is_qwen_ready() -> bool:
    return len(check_files()) == 0


def natural_sort_key(path: Path) -> list:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.stem)]


def find_default_input_dir() -> Path:
    for sub in ("ensemble", "DINOv3", "SigLIP2"):
        p = OUTPUT_MATCHE_DIR / sub
        if p.is_dir() and any(f.is_file() and f.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"} for f in p.iterdir()):
            return p
    return OUTPUT_MATCHE_DIR


def get_images(input_dir: Path | None = None, limit: int = 3) -> list[Path]:
    folder = input_dir or find_default_input_dir()
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    files = sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts and not p.stem.endswith("_0")),
        key=natural_sort_key,
    )
    if not files:
        raise FileNotFoundError(f"Folder {folder} has no reference images (*_1, *_2...).")
    return files[:limit]


def _stream_lines(pipe, on_line):
    buf = bytearray()
    while True:
        ch = pipe.read(1)
        if not ch:
            if buf:
                on_line(buf.decode("utf-8", errors="replace"))
            break
        if ch in (b"\r", b"\n"):
            if buf:
                on_line(buf.decode("utf-8", errors="replace"))
                buf.clear()
        else:
            buf.extend(ch)


def analyze_images(images: list[Path], on_progress=None) -> str:
    missing = check_files()
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))

    vlm_path, mmproj_path = find_vlm_files()
    vlm_images = images[:3]
    n_imgs = len(vlm_images)
    if on_progress:
        on_progress(12, f"VLM: comparing {n_imgs} references...")

    numbered_refs = "\n".join(f"Picture {i}: <__media__>" for i in range(1, n_imgs + 1))
    pic_names = ", ".join(f"Picture {i}" for i in range(1, n_imgs + 1))

    task = (
        f"You are given {n_imgs} real unedited reference photographs:\n"
        f"{numbered_refs}\n\n"
        f"Write a multi-image fusion instruction for {pic_names} so the image model creates a NEW blended composite "
        "instead of copying Picture 1.\n"
        "Compare Picture 1, Picture 2, and Picture 3 (if present): proportions, width, skin undertone, pores, lighting, angle.\n"
        f"In your final output, explicitly reference {pic_names} by name, explaining what to take from Picture 1 "
        "and what to blend from Picture 2 and Picture 3. Keep it candid, unretouched, natural everyday photography.\n"
        "Output ONLY that final instruction inside [OUT] and [/OUT] tags."
    )

    cmd = [str(LLAMA_CLI), "-m", str(vlm_path), "--mmproj", str(mmproj_path)]
    for p in vlm_images:
        cmd.extend(["--image", str(p)])
    cmd.extend(["-p", task, "-ngl", "99", "-c", "12288", "-n", "768", "--temp", "0.35"])

    stdout_lines, stderr_lines = [], []
    pct_state = {"pct": 14}
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0, creationflags=NO_WINDOW)

    def on_err(line: str):
        stderr_lines.append(line)
        if on_progress and ("encode" in line.lower() or "image" in line.lower()):
            pct_state["pct"] = max(pct_state["pct"], 24)
            on_progress(pct_state["pct"], f"VLM: encoding {n_imgs} photos...")

    def on_out(line: str):
        stdout_lines.append(line)
        if on_progress:
            pct_state["pct"] = min(37, max(pct_state["pct"] + 1, 28))
            on_progress(pct_state["pct"], f"VLM: building blend prompt ({n_imgs} photos)...")

    t_out = threading.Thread(target=_stream_lines, args=(proc.stdout, on_out), daemon=True)
    t_err = threading.Thread(target=_stream_lines, args=(proc.stderr, on_err), daemon=True)
    t_out.start(); t_err.start()
    rc = proc.wait()
    t_out.join(); t_err.join()

    if rc != 0:
        raise RuntimeError("llama-mtmd-cli error:\n" + "\n".join(stderr_lines[-20:]))
    raw_out = "\n".join(stdout_lines).strip()
    text = re.sub(r"<think>.*?</think>", "", raw_out, flags=re.DOTALL).strip()
    matches = re.findall(r"\[OUT\](.*?)\[/OUT\]", text, flags=re.DOTALL)
    prompt = matches[-1].strip() if matches else (text.splitlines()[-1].strip() if text else "")
    if not prompt:
        raise RuntimeError("VLM returned an empty response.")
    if on_progress:
        on_progress(38, "VLM: prompt ready, starting sd-cli...")
    return prompt


def generate_image(
    prompt: str,
    images: list[Path],
    diffusion_name: str = "",
    lora_rel_path: str = "",
    mode: str = "hybrid",
    gen_w: int = DEFAULT_GEN_W,
    gen_h: int = DEFAULT_GEN_H,
    steps: int | None = None,
    cfg_scale: float | None = None,
    sd_refs_count: int = DEFAULT_SD_REFS,
    seed: int | None = None,
    out_prefix: str = "result",
    on_progress=None,
) -> Path:
    models_map = get_diffusion_models()
    if not models_map:
        raise FileNotFoundError("No diffusion models available.")

    models = list(models_map.keys())
    chosen_name = diffusion_name if diffusion_name in models_map else models[0]
    cfg = models_map[chosen_name]

    if not cfg.get("vae") or not Path(cfg["vae"]).is_file():
        raise FileNotFoundError(f"VAE file not found for {chosen_name}")
    if not cfg.get("llm") or not Path(cfg["llm"]).is_file():
        raise FileNotFoundError(f"LLM text encoder file not found for {chosen_name}")

    steps = cfg["steps"] if steps is None else int(steps)
    cfg_scale = cfg["cfg"] if cfg_scale is None else float(cfg_scale)
    used_seed = random.randint(1, 2_147_483_647) if (seed is None or seed < 0) else int(seed)

    gen_w = max(256, (int(gen_w) // 32) * 32)
    gen_h = max(256, (int(gen_h) // 32) * 32)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_out = OUTPUT_DIR / f"_temp_{out_prefix}.png"
    final_out = OUTPUT_DIR / f"{out_prefix}_{FINAL_SIZE[0]}x{FINAL_SIZE[1]}.png"

    lora_path = LORA_DIR / lora_rel_path if lora_rel_path else None
    has_lora = bool(lora_path and lora_path.is_file())

    realism_prefix = (
        "Documentary-style candid smartphone photograph, unretouched real human skin with visible pores, "
        "uneven natural skin tone, everyday indoor lighting, no beauty filter, no smoothing. "
    )
    final_prompt = f"{realism_prefix}{prompt}"
    if has_lora:
        lora_weight = 1.0
        lora_trigger = ""
        for _linfo in list_loras_info():
            if _linfo["name"] == lora_path.name:
                lora_weight = float(_linfo.get("default_weight", 1.0))
                lora_trigger = str(_linfo.get("trigger") or "").strip()
                break
        if lora_trigger:
            final_prompt = f"{lora_trigger}, {final_prompt}"
        final_prompt = f"{final_prompt} <lora:{lora_path.stem}:{lora_weight}>"

    cmd = [
        str(SD_CLI),
        "--diffusion-model", str(cfg["path"]),
        "--vae", str(cfg["vae"]),
        "--llm", str(cfg["llm"]),
        "--prompt", final_prompt,
        "--width", str(gen_w),
        "--height", str(gen_h),
        "--steps", str(steps),
        "--cfg-scale", str(cfg_scale),
        "--seed", str(used_seed),
        "--sampling-method", "euler",
        "--flash-attn", "off,diffusion=on",
        "--offload-to-cpu",
        "-o", str(raw_out),
    ]

    if cfg["mmproj"] is not None:
        cmd.extend(["--llm_vision", str(cfg["mmproj"])])

    if has_lora:
        cmd.extend(["--lora-model-dir", str(LORA_DIR)])

    if cfg_scale > 1.05:
        cmd.extend([
            "--negative-prompt",
            "plastic skin, airbrushed, smooth skin, doll, toy, wax figure, CGI, 3d render, beautify filter, studio lighting, blurry, lowres",
        ])

    if cfg["sigmas"] and not has_lora and steps == cfg["steps"]:
        cmd.extend(["--sigmas", cfg["sigmas"]])
    elif cfg["type"] == "qwen":
        cmd.extend(["--scheduler", "simple", "--flow-shift", "3"])
    else:
        cmd.extend(["--scheduler", "simple"])

    sd_refs = images[:max(1, min(3, int(sd_refs_count)))]
    for img in sd_refs:
        cmd.extend(["-r", str(img)])

    print(f"[llama_sd] {chosen_name} | LoRA: {lora_rel_path or 'none'} | {gen_w}x{gen_h} | Refs: {len(sd_refs)} | Steps: {steps} | Seed: {used_seed}")
    if on_progress:
        on_progress(40, f"sd-cli ({chosen_name}, {steps} steps): loading...")

    logs, pct_state = [], {"pct": 40}
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0, creationflags=NO_WINDOW)

    def on_sd_line(line: str):
        logs.append(line)
        if not on_progress:
            return
        m_step = re.search(r"\b(\d+)\s*/\s*(\d+)\b", line)
        if m_step:
            cur, tot = int(m_step.group(1)), int(m_step.group(2))
            if tot == steps and 0 <= cur <= tot:
                pct = 46 + int(47 * (cur / max(1, tot)))
                pct_state["pct"] = max(pct_state["pct"], pct)
                on_progress(pct_state["pct"], f"sd-cli: step {cur}/{tot}...")
                return
        low = line.lower()
        if "decoding" in low:
            pct_state["pct"] = max(pct_state["pct"], 94)
            on_progress(pct_state["pct"], "sd-cli: VAE decoding...")
        elif "loading" in low or "tensor" in low:
            pct_state["pct"] = min(44, pct_state["pct"] + 1)
            on_progress(pct_state["pct"], "sd-cli: loading weights...")

    _stream_lines(proc.stdout, on_sd_line)
    rc = proc.wait()
    if rc != 0 or not raw_out.exists():
        raise RuntimeError("sd-cli error:\n" + "\n".join(logs[-25:]))

    with Image.open(raw_out) as im:
        rgb_im = im.convert("RGB")
        if rgb_im.size != FINAL_SIZE:
            rgb_im = rgb_im.resize(FINAL_SIZE, LANCZOS)
        rgb_im.save(final_out, quality=98)
    raw_out.unlink(missing_ok=True)
    if on_progress:
        on_progress(100, "Done!")
    return final_out

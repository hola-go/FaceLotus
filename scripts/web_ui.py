import os
import sys

sys.dont_write_bytecode = True

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
for _p in (SCRIPT_DIR, BASE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ["HF_HOME"] = os.path.join(BASE_DIR, "huggingface_cache")
os.environ["TORCH_HOME"] = os.path.join(BASE_DIR, "torch_cache")
os.environ["HF_HUB_OFFLINE"] = "1"

import gc
import io
import json
import time
import uuid
import shutil
import base64
import codecs
import ctypes
import subprocess
import threading
import webbrowser
from pathlib import Path
from urllib.parse import urlparse, parse_qs
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoProcessor, AutoModel

from pack_dataset import (
    IMAGE_EXTS,
    resolve_image_source,
    read_container_index,
    list_source_images,
    open_pil_from_source,
    save_source_original,
    save_source_as_jpg,
)
import llama_sd

HTML_PATH = os.path.join(SCRIPT_DIR, "web_ui.html")
BODY_DIR = os.path.join(BASE_DIR, "dataset", "bodys")
BODY_BIN = os.path.join(BASE_DIR, "dataset", "bodys.bin")
FACE_INPUT_DIR = os.path.join(BASE_DIR, "input_faces")
FEATURES_DIR = os.path.join(BASE_DIR, "features")
WEIGHTS_CACHE_JSON = os.path.join(FEATURES_DIR, "ensemble_weights.json")

BASE_DINO_DIR = os.path.join(BASE_DIR, "models_base", "dinov3-vitb16")
BASE_SIGLIP_DIR = os.path.join(BASE_DIR, "models_base", "siglip2-base")
DINO_DIR = os.path.join(BASE_DIR, "models_trained", "dinov3_geom")
SIGLIP_DIR = os.path.join(BASE_DIR, "models_trained", "siglip2_geom")

OUTPUT_DIRS = {
    "dino": os.path.join(BASE_DIR, "output_matche", "DINOv3"),
    "siglip": os.path.join(BASE_DIR, "output_matche", "SigLIP2"),
    "ensemble": os.path.join(BASE_DIR, "output_matche", "ensemble"),
}

HOST = "127.0.0.1"
START_PORT = 7860
INDEX_BATCH_SIZE = 32
DEFAULT_W_DINO = 0.70
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BICUBIC = getattr(getattr(Image, "Resampling", Image), "BICUBIC")

MODEL_LOCK = threading.Lock()
LOADED_MODELS = {}
BODY_SOURCE_CACHE = {}

QWEN_LOCK = threading.Lock()
QWEN_JOBS = {}

TOOL_SCRIPTS = {
    "find_ensemble": {"file": "find_ensemble.py", "gpu": True, "refresh_body": False},
    "find_dinov3": {"file": "find_DINOv3.py", "gpu": True, "refresh_body": False},
    "find_siglip2": {"file": "find_SigLIP2.py", "gpu": True, "refresh_body": False},
    "evaluate_matches": {"file": "evaluate_matches.py", "gpu": True, "refresh_body": False},
    "pack_dataset": {"file": "pack_dataset.py", "gpu": False, "refresh_body": True},
    "train_dinov3": {"file": "train_DINOv3.py", "gpu": True, "refresh_body": False},
    "train_siglip2": {"file": "train_SigLIP2.py", "gpu": True, "refresh_body": False},
}
TOOL_LOCK = threading.Lock()
TOOL_STATE = {
    "running": False,
    "tool_id": "",
    "script": "",
    "status": "idle",
    "returncode": None,
    "lines": [],
    "cur_line": "",
    "started_at": 0.0,
    "elapsed_sec": 0.0,
    "stop_requested": False,
}
TOOL_PROC = None


class ProjectionHead(nn.Module):
    def __init__(self, in_dim, out_dim=256, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, out_dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def load_image_processor(model_dir):
    try:
        return AutoImageProcessor.from_pretrained(model_dir, local_files_only=True)
    except Exception:
        proc = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        return getattr(proc, "image_processor", proc)


def preprocess_pil(img, target_w=224, target_h=224, use_lab_clahe=False):
    img = img.convert("RGB")
    if use_lab_clahe:
        arr = np.asarray(img)
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        arr = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)
        img = Image.fromarray(arr)

    img = ImageOps.contain(img, (target_w, target_h), method=BICUBIC)
    dw = target_w - img.width
    dh = target_h - img.height
    padding = (dw // 2, dh // 2, dw - dw // 2, dh - dh // 2)
    return ImageOps.expand(img, padding, fill=(128, 128, 128))


def extract_dino_features(model, pixel_values):
    outputs = model(pixel_values=pixel_values)
    hidden = outputs.last_hidden_state
    cls_tok = F.normalize(hidden[:, 0, :], p=2, dim=-1)
    n_register = getattr(model.config, "num_register_tokens", 4)
    patch_tokens = hidden[:, 1 + n_register:, :]
    if patch_tokens.shape[1] == 0:
        patch_tokens = hidden[:, 1:, :]
    patch_mean = F.normalize(patch_tokens.mean(dim=1), p=2, dim=-1)
    return torch.cat([cls_tok, patch_mean], dim=-1)


def extract_siglip_features(vision_model, inputs):
    if "spatial_shapes" in inputs:
        outputs = vision_model(
            pixel_values=inputs["pixel_values"],
            attention_mask=inputs.get("pixel_attention_mask"),
            spatial_shapes=inputs["spatial_shapes"],
        )
    else:
        outputs = vision_model(pixel_values=inputs["pixel_values"])

    pooler = getattr(outputs, "pooler_output", None)
    hidden = getattr(outputs, "last_hidden_state", None)
    if hidden is not None:
        mask = inputs.get("pixel_attention_mask")
        if mask is not None and mask.ndim == 2 and mask.shape[1] == hidden.shape[1]:
            m = mask.unsqueeze(-1).to(hidden.dtype)
            patch_mean = (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        else:
            patch_mean = hidden.mean(dim=1)
        patch_mean = F.normalize(patch_mean, p=2, dim=-1)
    else:
        patch_mean = F.normalize(pooler, p=2, dim=-1)

    pooler_norm = F.normalize(pooler, p=2, dim=-1) if pooler is not None else patch_mean
    return torch.cat([pooler_norm, patch_mean], dim=-1)


def get_body_source():
    if "info" not in BODY_SOURCE_CACHE:
        src_type, src_path = resolve_image_source(BODY_DIR, BODY_BIN)
        if src_type is None:
            raise FileNotFoundError(f"Neither {BODY_BIN} nor {BODY_DIR} found")
        idx = read_container_index(src_path) if src_type == "bin" else None
        files = list_source_images(src_type, src_path, idx)
        BODY_SOURCE_CACHE["info"] = (src_type, src_path, idx, files)
    return BODY_SOURCE_CACHE["info"]


def read_source_bytes(source_type, source_path, filename, container_index, bin_f=None):
    if source_type == "dir":
        with open(os.path.join(source_path, filename), "rb") as f:
            return f.read()
    offset, size = container_index[filename]
    if bin_f is not None:
        bin_f.seek(offset)
        return bin_f.read(size)
    with open(source_path, "rb") as f:
        f.seek(offset)
        return f.read(size)


def bytes_to_data_url(raw_bytes, filename):
    ext = os.path.splitext(filename)[1].lower()
    mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}.get(ext, "image/jpeg")
    return f"data:{mime};base64,{base64.b64encode(raw_bytes).decode('ascii')}"


def is_model_available(model_type):
    trained_dir = DINO_DIR if model_type == "dino" else SIGLIP_DIR
    base_dir = BASE_DINO_DIR if model_type == "dino" else BASE_SIGLIP_DIR
    return os.path.isfile(os.path.join(trained_dir, "projection_heads.pt")) and (
        os.path.isfile(os.path.join(trained_dir, "config.json")) or os.path.isdir(base_dir)
    )


def get_default_w_dino():
    if os.path.isfile(WEIGHTS_CACHE_JSON):
        try:
            with open(WEIGHTS_CACHE_JSON, "r", encoding="utf-8") as fp:
                return float(json.load(fp).get("w_dino", DEFAULT_W_DINO))
        except Exception:
            pass
    return DEFAULT_W_DINO


def _get_ram_gb() -> float:
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return stat.ullTotalPhys / (1024 ** 3)
    except Exception:
        pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / (1024 ** 2)
    except Exception:
        pass
    return 0.0


def get_pc_capability() -> str:
    ram_gb = _get_ram_gb()
    ram_txt = f", {ram_gb:.0f} GB RAM" if ram_gb > 0 else ""
    if not torch.cuda.is_available():
        return f"CPU (no CUDA{ram_txt}) — search works, synthesis very slow"
    try:
        gpu_name = torch.cuda.get_device_name(0)
        for prefix in ("NVIDIA GeForce ", "NVIDIA "):
            if gpu_name.startswith(prefix):
                gpu_name = gpu_name[len(prefix):]
                break
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    except Exception:
        return f"CUDA{ram_txt} — running on GPU"
    if vram_gb >= 15.5:
        verdict = "great"
    elif vram_gb >= 11.5:
        verdict = "solid"
    elif vram_gb >= 7.5:
        verdict = "moderate (512x672 recommended)"
    else:
        verdict = "tight VRAM (CPU offload)"
    return f"CUDA · {gpu_name} ({vram_gb:.0f} GB VRAM{ram_txt}) — {verdict}"


def _append_tool_text(chunk: str) -> None:
    with TOOL_LOCK:
        for ch in chunk:
            if ch == "\r":
                if TOOL_STATE["cur_line"]:
                    TOOL_STATE["cur_line"] = ""
            elif ch == "\n":
                TOOL_STATE["lines"].append(TOOL_STATE["cur_line"])
                TOOL_STATE["cur_line"] = ""
                if len(TOOL_STATE["lines"]) > 350:
                    TOOL_STATE["lines"] = TOOL_STATE["lines"][-350:]
            else:
                TOOL_STATE["cur_line"] += ch


def _run_tool_worker(tool_id: str, meta: dict) -> None:
    global TOOL_PROC
    script_path = os.path.join(SCRIPT_DIR, meta["file"])
    t0 = time.perf_counter()
    try:
        if meta.get("gpu"):
            _append_tool_text("[WebUI] Freeing GPU VRAM...\n")
            unload_torch_models()
        _append_tool_text(f"[WebUI] Starting {meta['file']}...\n\n")
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            [sys.executable, "-u", "-B", script_path],
            cwd=BASE_DIR,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            creationflags=creation_flags,
        )
        with TOOL_LOCK:
            TOOL_PROC = proc
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        while True:
            chunk = proc.stdout.read(256)
            if not chunk:
                tail = decoder.decode(b"", final=True)
                if tail:
                    _append_tool_text(tail)
                break
            _append_tool_text(decoder.decode(chunk, final=False))
        rc = proc.wait()
        if meta.get("refresh_body") and rc == 0:
            BODY_SOURCE_CACHE.clear()
        if "train_" in tool_id and rc == 0:
            unload_torch_models()
        elapsed = round(time.perf_counter() - t0, 1)
        with TOOL_LOCK:
            TOOL_PROC = None
            TOOL_STATE["running"] = False
            TOOL_STATE["returncode"] = rc
            TOOL_STATE["elapsed_sec"] = elapsed
            if TOOL_STATE["stop_requested"]:
                TOOL_STATE["status"] = "stopped"
            elif rc == 0:
                TOOL_STATE["status"] = "done"
            else:
                TOOL_STATE["status"] = "error"
        _append_tool_text(f"\n[WebUI] Finished (exit code {rc}) in {elapsed}s.\n")
    except Exception as e:
        elapsed = round(time.perf_counter() - t0, 1)
        _append_tool_text(f"\n[WebUI] Launch error: {e}\n")
        with TOOL_LOCK:
            TOOL_PROC = None
            TOOL_STATE["running"] = False
            TOOL_STATE["status"] = "error"
            TOOL_STATE["elapsed_sec"] = elapsed


def unload_torch_models():
    with MODEL_LOCK:
        LOADED_MODELS.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def get_or_load_model(model_type):
    if model_type in LOADED_MODELS:
        return LOADED_MODELS[model_type]

    trained_dir = DINO_DIR if model_type == "dino" else SIGLIP_DIR
    base_dir = BASE_DINO_DIR if model_type == "dino" else BASE_SIGLIP_DIR
    index_name = "body_index_dinov3_v2.npz" if model_type == "dino" else "body_index_siglip2_v2.npz"

    heads_path = os.path.join(trained_dir, "projection_heads.pt")
    if not os.path.isfile(heads_path):
        raise FileNotFoundError(f"Checkpoint not found: {heads_path}")

    model_source = trained_dir if os.path.isfile(os.path.join(trained_dir, "config.json")) else base_dir
    proc_source = trained_dir if os.path.isfile(os.path.join(trained_dir, "preprocessor_config.json")) else base_dir
    if not os.path.isdir(model_source):
        raise FileNotFoundError(f"Model not found: {model_source}")

    print(f"[WebUI] Loading {model_type.upper()} from {model_source}...")
    ckpt = torch.load(heads_path, map_location=DEVICE, weights_only=False)
    target_size = int(ckpt.get("target_size", 224))
    target_w = int(ckpt.get("target_w", target_size))
    target_h = int(ckpt.get("target_h", target_size))
    use_lab_clahe = bool(ckpt.get("use_lab_clahe", False if model_type == "dino" else True))
    feature_dim = int(ckpt["feature_dim"])
    embed_dim = int(ckpt["embed_dim"])
    dropout = float(ckpt.get("dropout", 0.2))
    do_resize_false = (model_type == "dino" and (target_w != 224 or target_h != 224))

    processor = load_image_processor(proc_source)
    full_model = AutoModel.from_pretrained(model_source, local_files_only=True)
    backbone = (full_model if model_type == "dino" else getattr(full_model, "vision_model", full_model)).to(DEVICE).eval()
    if model_type != "dino":
        del full_model

    head_face = ProjectionHead(feature_dim, embed_dim, dropout).to(DEVICE)
    head_body = ProjectionHead(feature_dim, embed_dim, dropout).to(DEVICE)
    head_face.load_state_dict(ckpt["face_head"])
    head_body.load_state_dict(ckpt["body_head"])
    head_face.eval()
    head_body.eval()

    src_type, src_path, container_idx, body_files = get_body_source()
    os.makedirs(FEATURES_DIR, exist_ok=True)
    index_path = os.path.join(FEATURES_DIR, index_name)
    ckpt_sig = f"{os.path.getmtime(heads_path):.6f}_{os.path.getsize(heads_path)}"

    body_vectors = None
    valid_bodies = body_files

    if os.path.isfile(index_path):
        try:
            data = np.load(index_path, allow_pickle=False)
            cached_vecs = data["body_vectors"]
            cached_files = data["body_files"].tolist()
            if str(data["ckpt_sig"].item()) == ckpt_sig and cached_files == body_files and cached_vecs.shape[0] == len(cached_files):
                body_vectors = cached_vecs
                valid_bodies = cached_files
                print(f"[WebUI] Loaded {model_type.upper()} index ({len(valid_bodies)} images).")
        except Exception:
            pass

    if body_vectors is None:
        vecs, kept, batch = [], [], []
        bin_f = open(src_path, "rb") if src_type == "bin" else None
        try:
            with torch.inference_mode():
                for name in tqdm(body_files, desc=f"Indexing ({model_type.upper()})", unit="img"):
                    try:
                        pil_raw = open_pil_from_source(src_type, src_path, name, container_idx, bin_f)
                        batch.append(preprocess_pil(pil_raw, target_w, target_h, use_lab_clahe))
                        kept.append(name)
                    except Exception as e:
                        print(f"Skipping {name}: {e}")
                    if len(batch) >= INDEX_BATCH_SIZE:
                        inp = processor(images=batch, do_resize=False, return_tensors="pt").to(DEVICE) if do_resize_false else processor(images=batch, return_tensors="pt").to(DEVICE)
                        with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
                            base = extract_dino_features(backbone, inp["pixel_values"]) if model_type == "dino" else extract_siglip_features(backbone, inp)
                            vecs.append(head_body(base.float()).cpu().numpy())
                        batch.clear()
                if batch:
                    inp = processor(images=batch, do_resize=False, return_tensors="pt").to(DEVICE) if do_resize_false else processor(images=batch, return_tensors="pt").to(DEVICE)
                    with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
                        base = extract_dino_features(backbone, inp["pixel_values"]) if model_type == "dino" else extract_siglip_features(backbone, inp)
                        vecs.append(head_body(base.float()).cpu().numpy())
        finally:
            if bin_f is not None:
                bin_f.close()

        body_vectors = np.vstack(vecs)
        valid_bodies = kept
        np.savez(index_path, body_vectors=body_vectors, body_files=np.array(valid_bodies), ckpt_sig=np.array(ckpt_sig))

    bundle = {
        "model_type": model_type,
        "backbone": backbone,
        "processor": processor,
        "head_face": head_face,
        "body_vectors": body_vectors,
        "valid_bodies": valid_bodies,
        "body_map": {name: i for i, name in enumerate(valid_bodies)},
        "target_w": target_w,
        "target_h": target_h,
        "use_lab_clahe": use_lab_clahe,
        "do_resize_false": do_resize_false,
    }
    LOADED_MODELS[model_type] = bundle
    return bundle


@torch.inference_mode()
def encode_single_face(bundle, pil_img):
    img = preprocess_pil(pil_img, bundle["target_w"], bundle["target_h"], bundle["use_lab_clahe"])
    if bundle["do_resize_false"]:
        inputs = bundle["processor"](images=[img], do_resize=False, return_tensors="pt").to(DEVICE)
    else:
        inputs = bundle["processor"](images=[img], return_tensors="pt").to(DEVICE)

    with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
        base = extract_dino_features(bundle["backbone"], inputs["pixel_values"]) if bundle["model_type"] == "dino" else extract_siglip_features(bundle["backbone"], inputs)
        vec = bundle["head_face"](base.float())
    return vec.squeeze(0).cpu().numpy()


def zscore_1d(arr):
    return (arr - arr.mean()) / (arr.std() + 1e-6)


def collect_mode_output(
    mode_name, sims, names, dino_raw, siglip_raw, top_k, save_to_disk,
    stem, orig_ext, raw_input_bytes, pil_face,
    src_type, src_path, container_idx, bin_f, url_cache
):
    top_indices = np.argsort(sims)[::-1][:min(top_k, len(names))]
    saved_dir = ""

    if save_to_disk:
        saved_dir = OUTPUT_DIRS[mode_name]
        os.makedirs(saved_dir, exist_ok=True)
        if mode_name == "ensemble":
            face_dst = os.path.join(saved_dir, f"{stem}_0.jpg")
            if orig_ext.lower() in (".jpg", ".jpeg"):
                with open(face_dst, "wb") as f:
                    f.write(raw_input_bytes)
            else:
                pil_face.save(face_dst, format="JPEG", quality=95)
        else:
            face_dst = os.path.join(saved_dir, f"{stem}_0{orig_ext}")
            with open(face_dst, "wb") as f:
                f.write(raw_input_bytes)

    results = []
    for rank, idx in enumerate(top_indices, 1):
        body_name = names[idx]
        if body_name not in url_cache:
            raw_body = read_source_bytes(src_type, src_path, body_name, container_idx, bin_f)
            url_cache[body_name] = bytes_to_data_url(raw_body, body_name)

        if save_to_disk:
            if mode_name == "ensemble":
                dst = os.path.join(saved_dir, f"{stem}_{rank}.jpg")
                save_source_as_jpg(src_type, src_path, body_name, dst, container_idx, bin_f)
            else:
                _, b_ext = os.path.splitext(body_name)
                dst = os.path.join(saved_dir, f"{stem}_{rank}{b_ext}")
                save_source_original(src_type, src_path, body_name, dst, container_idx, bin_f)

        results.append({
            "rank": rank,
            "body_name": body_name,
            "score": round(float(sims[idx]), 4),
            "dino_cos": round(float(dino_raw[idx]), 4) if dino_raw is not None else None,
            "siglip_cos": round(float(siglip_raw[idx]), 4) if siglip_raw is not None else None,
            "image_url": url_cache[body_name],
        })

    return {"results": results, "saved_dir": saved_dir}


def run_search(payload):
    t0 = time.perf_counter()
    b64_str = payload.get("image_base64", "")
    if not b64_str:
        raise ValueError("No image provided.")
    if "," in b64_str:
        b64_str = b64_str.split(",", 1)[1]
    raw_input_bytes = base64.b64decode(b64_str)
    with Image.open(io.BytesIO(raw_input_bytes)) as im:
        pil_face = im.convert("RGB")

    filename = os.path.basename(payload.get("filename") or "query.jpg")
    model_mode = payload.get("model_mode", "ensemble")
    return_all_tabs = bool(payload.get("return_all_tabs", True))
    top_k = max(1, min(10, int(payload.get("top_k", 3))))
    w_dino = max(0.0, min(1.0, float(payload.get("w_dino", get_default_w_dino()))))
    use_zscore = bool(payload.get("use_zscore", True))
    save_to_disk = bool(payload.get("save_to_disk", True))

    need_dino = model_mode in ("dino", "ensemble")
    need_siglip = model_mode in ("siglip", "ensemble")
    if not need_dino and not need_siglip:
        raise ValueError(f"Unknown model mode: {model_mode}")

    src_type, src_path, container_idx, _ = get_body_source()

    b_dino = b_sig = None
    q_dino = q_sig = None
    with MODEL_LOCK:
        if need_dino:
            b_dino = get_or_load_model("dino")
            q_dino = encode_single_face(b_dino, pil_face)
        if need_siglip:
            b_sig = get_or_load_model("siglip")
            q_sig = encode_single_face(b_sig, pil_face)

    stem, orig_ext = os.path.splitext(filename)
    if not orig_ext:
        orig_ext = ".jpg"

    modes_out = {}
    url_cache = {}
    bin_f = open(src_path, "rb") if src_type == "bin" else None
    try:
        if b_dino is not None and (model_mode == "dino" or (model_mode == "ensemble" and return_all_tabs)):
            dino_sims = b_dino["body_vectors"] @ q_dino
            modes_out["dino"] = collect_mode_output(
                "dino", dino_sims, b_dino["valid_bodies"], dino_sims, None,
                top_k, (save_to_disk and model_mode == "dino"),
                stem, orig_ext, raw_input_bytes, pil_face,
                src_type, src_path, container_idx, bin_f, url_cache
            )

        if b_sig is not None and (model_mode == "siglip" or (model_mode == "ensemble" and return_all_tabs)):
            sig_sims = b_sig["body_vectors"] @ q_sig
            modes_out["siglip"] = collect_mode_output(
                "siglip", sig_sims, b_sig["valid_bodies"], None, sig_sims,
                top_k, (save_to_disk and model_mode == "siglip"),
                stem, orig_ext, raw_input_bytes, pil_face,
                src_type, src_path, container_idx, bin_f, url_cache
            )

        if model_mode == "ensemble" and b_dino is not None and b_sig is not None:
            common_names = [n for n in b_dino["valid_bodies"] if n in b_sig["body_map"]]
            d_idx = [b_dino["body_map"][n] for n in common_names]
            s_idx = [b_sig["body_map"][n] for n in common_names]

            dino_raw = b_dino["body_vectors"][d_idx] @ q_dino
            siglip_raw = b_sig["body_vectors"][s_idx] @ q_sig
            d_score = zscore_1d(dino_raw) if use_zscore else dino_raw
            s_score = zscore_1d(siglip_raw) if use_zscore else siglip_raw
            ens_sims = w_dino * d_score + (1.0 - w_dino) * s_score

            modes_out["ensemble"] = collect_mode_output(
                "ensemble", ens_sims, common_names, dino_raw, siglip_raw,
                top_k, save_to_disk, stem, orig_ext, raw_input_bytes, pil_face,
                src_type, src_path, container_idx, bin_f, url_cache
            )
    finally:
        if bin_f is not None:
            bin_f.close()

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return {"modes": modes_out, "elapsed_ms": elapsed_ms, "primary_mode": model_mode}


def _update_qwen_job(job_id, **fields):
    with QWEN_LOCK:
        if job_id in QWEN_JOBS:
            QWEN_JOBS[job_id].update(fields)


def _run_qwen_worker(job_id, payload):
    t0 = time.perf_counter()
    temp_dir = Path(llama_sd.OUTPUT_DIR) / f"_temp_refs_{job_id}"
    try:
        missing = llama_sd.check_files()
        if missing:
            raise FileNotFoundError("Missing Qwen/FLUX files:\n" + "\n".join(missing))

        body_names = payload.get("body_names") or []
        if not body_names:
            raise ValueError("Reference list is empty. Run search first.")

        diffusion_model = str(payload.get("diffusion_model") or "")
        lora_rel = str(payload.get("lora_name") or "")
        mode = payload.get("qwen_mode", "hybrid")
        size_parts = str(payload.get("gen_size", "512x672")).split("x")
        gen_w, gen_h = int(size_parts[0]), int(size_parts[1])
        steps = max(4, min(60, int(payload.get("steps", 20))))
        cfg_scale = max(1.0, min(10.0, float(payload.get("cfg_scale", 2.0))))
        sd_refs = max(1, min(3, int(payload.get("sd_refs", 3))))
        query_name = Path(payload.get("filename") or "result").stem
        out_prefix = f"{query_name}_{int(time.time())}"

        _update_qwen_job(job_id, percent=4, stage="Freeing GPU VRAM (unloading DINOv3/SigLIP2)...")
        unload_torch_models()

        _update_qwen_job(job_id, percent=8, stage=f"Preparing {len(body_names)} references...")
        src_type, src_path, container_idx, _ = get_body_source()
        temp_dir.mkdir(parents=True, exist_ok=True)
        ref_paths = []
        bin_f = open(src_path, "rb") if src_type == "bin" else None
        try:
            for rank, bname in enumerate(body_names, 1):
                ext = os.path.splitext(bname)[1] or ".jpg"
                dst = temp_dir / f"ref_{rank}{ext}"
                save_source_original(src_type, src_path, bname, str(dst), container_idx, bin_f)
                ref_paths.append(dst)
        finally:
            if bin_f is not None:
                bin_f.close()

        def on_progress(pct, msg):
            _update_qwen_job(job_id, percent=int(pct), stage=str(msg))
        ref_paths = ref_paths[:sd_refs]
        prompt = llama_sd.analyze_images(ref_paths, on_progress=on_progress)
        _update_qwen_job(job_id, prompt=prompt)

        out_path = llama_sd.generate_image(
            prompt,
            ref_paths,
            diffusion_name=diffusion_model,
            lora_rel_path=lora_rel,
            mode=mode,
            gen_w=gen_w,
            gen_h=gen_h,
            steps=steps,
            cfg_scale=cfg_scale,
            sd_refs_count=sd_refs,
            out_prefix=out_prefix,
            on_progress=on_progress,
        )

        with open(out_path, "rb") as f:
            result_url = bytes_to_data_url(f.read(), out_path.name)

        elapsed_sec = round(time.perf_counter() - t0, 1)
        _update_qwen_job(
            job_id,
            status="done",
            percent=100,
            stage=f"Done in {elapsed_sec}s.",
            result_url=result_url,
            result_path=str(out_path),
            elapsed_sec=elapsed_sec,
        )
    except Exception as e:
        _update_qwen_job(job_id, status="error", error=str(e), stage="Generation error")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


class WebHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_bytes(self, content_type, data_bytes, status=200):
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data_bytes)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data_bytes)
        except (BrokenPipeError, ConnectionAbortedError):
            pass

    def _send_json(self, obj, status=200):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send_bytes("application/json; charset=utf-8", raw, status)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return

        if parsed.path == "/":
            with open(HTML_PATH, "rb") as f:
                self._send_bytes("text/html; charset=utf-8", f.read())
            return

        if parsed.path == "/api/status":
            try:
                src_type, src_path, _, body_files = get_body_source()
                input_faces = (
                    sorted(f for f in os.listdir(FACE_INPUT_DIR) if f.lower().endswith(IMAGE_EXTS))
                    if os.path.isdir(FACE_INPUT_DIR) else []
                )
                self._send_json({
                    "device": DEVICE.upper(),
                    "body_count": len(body_files),
                    "body_source": os.path.basename(src_path) if src_type == "bin" else "dataset/bodys",
                    "has_dino": is_model_available("dino"),
                    "has_siglip": is_model_available("siglip"),
                    "pc_status": get_pc_capability(),
                    "has_qwen": llama_sd.is_qwen_ready(),
                    "qwen_models": llama_sd.list_diffusion_models(),
                    "qwen_models_info": llama_sd.list_diffusion_models_info(),
                    "qwen_loras": llama_sd.list_loras(),
                    "qwen_loras_info": llama_sd.list_loras_info(),
                    "qwen_missing": llama_sd.check_files(),
                    "default_w_dino": get_default_w_dino(),
                    "input_faces": input_faces,
                })
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)
            return

        if parsed.path == "/api/lora_preview":
            qs = parse_qs(parsed.query)
            fname = os.path.basename((qs.get("file") or [""])[0])
            fpath = llama_sd.LORA_DIR / fname
            if fname and fpath.is_file():
                ext = fpath.suffix.lower()
                mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}.get(ext, "image/jpeg")
                self._send_bytes(mime, fpath.read_bytes())
            else:
                self._send_json({"error": "Not found"}, status=404)
            return

        if parsed.path == "/api/qwen_status":
            qs = parse_qs(parsed.query)
            job_id = (qs.get("id") or [""])[0]
            with QWEN_LOCK:
                job = QWEN_JOBS.get(job_id)
                if not job:
                    self._send_json({"error": "Job not found"}, status=404)
                    return
                snapshot = dict(job)
            self._send_json(snapshot)
            return

        if parsed.path == "/api/tool_status":
            with TOOL_LOCK:
                lines = list(TOOL_STATE["lines"])
                if TOOL_STATE["cur_line"]:
                    lines.append(TOOL_STATE["cur_line"])
                elapsed = round(time.perf_counter() - TOOL_STATE["started_at"], 1) if TOOL_STATE["running"] else TOOL_STATE["elapsed_sec"]
                snap = {
                    "running": TOOL_STATE["running"],
                    "tool_id": TOOL_STATE["tool_id"],
                    "script": TOOL_STATE["script"],
                    "status": TOOL_STATE["status"],
                    "returncode": TOOL_STATE["returncode"],
                    "elapsed_sec": elapsed,
                    "log": "\n".join(lines[-250:]),
                }
            self._send_json(snap)
            return

        self._send_json({"error": "Not found"}, status=404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(body.decode("utf-8"))
        except Exception:
            self._send_json({"error": "Invalid JSON"}, status=400)
            return

        if self.path == "/api/load_input_face":
            try:
                fname = os.path.basename(payload.get("filename", ""))
                fpath = os.path.join(FACE_INPUT_DIR, fname)
                if not os.path.isfile(fpath):
                    self._send_json({"error": "File not found"}, status=404)
                    return
                with open(fpath, "rb") as f:
                    raw = f.read()
                self._send_json({"image_url": bytes_to_data_url(raw, fname)})
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)
            return

        if self.path == "/api/search":
            try:
                res = run_search(payload)
                self._send_json(res)
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)
            return

        if self.path == "/api/qwen_start":
            with QWEN_LOCK:
                running = any(j.get("status") == "running" for j in QWEN_JOBS.values())
                if running:
                    self._send_json({"error": "Generation is already running, please wait."}, status=409)
                    return
                job_id = uuid.uuid4().hex[:10]
                QWEN_JOBS[job_id] = {
                    "status": "running",
                    "percent": 1,
                    "stage": "Initializing generation job...",
                    "prompt": "",
                }
            t = threading.Thread(target=_run_qwen_worker, args=(job_id, payload), daemon=True)
            t.start()
            self._send_json({"job_id": job_id})
            return

        if self.path == "/api/clear_results":
            try:
                deleted = 0
                exts = IMAGE_EXTS + (".bmp", ".txt")
                for d in OUTPUT_DIRS.values():
                    if os.path.isdir(d):
                        for fn in os.listdir(d):
                            if fn.lower().endswith(exts):
                                fp = os.path.join(d, fn)
                                if os.path.isfile(fp):
                                    os.remove(fp)
                                    deleted += 1
                self._send_json({"deleted": deleted})
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)
            return

        if self.path == "/api/tool_start":
            tool_id = str(payload.get("tool_id") or "")
            if tool_id not in TOOL_SCRIPTS:
                self._send_json({"error": f"Unknown tool: {tool_id}"}, status=400)
                return
            meta = TOOL_SCRIPTS[tool_id]
            if not os.path.isfile(os.path.join(SCRIPT_DIR, meta["file"])):
                self._send_json({"error": f"File not found: {meta['file']}"}, status=404)
                return
            with QWEN_LOCK:
                qwen_running = any(j.get("status") == "running" for j in QWEN_JOBS.values())
            if qwen_running:
                self._send_json({"error": "Synthesis is currently running, please wait."}, status=409)
                return
            with TOOL_LOCK:
                if TOOL_STATE["running"]:
                    self._send_json({"error": f"{TOOL_STATE['script']} is already running."}, status=409)
                    return
                TOOL_STATE["running"] = True
                TOOL_STATE["tool_id"] = tool_id
                TOOL_STATE["script"] = meta["file"]
                TOOL_STATE["status"] = "running"
                TOOL_STATE["returncode"] = None
                TOOL_STATE["lines"] = []
                TOOL_STATE["cur_line"] = ""
                TOOL_STATE["started_at"] = time.perf_counter()
                TOOL_STATE["elapsed_sec"] = 0.0
                TOOL_STATE["stop_requested"] = False
            threading.Thread(target=_run_tool_worker, args=(tool_id, meta), daemon=True).start()
            self._send_json({"started": True, "script": meta["file"]})
            return

        if self.path == "/api/tool_stop":
            with TOOL_LOCK:
                TOOL_STATE["stop_requested"] = True
                proc = TOOL_PROC
            if proc is not None:
                try:
                    proc.terminate()
                except Exception:
                    pass
            self._send_json({"stopping": True})
            return

        self._send_json({"error": "Not found"}, status=404)


def main():
    if not os.path.isfile(HTML_PATH):
        raise FileNotFoundError(f"UI file not found: {HTML_PATH}")

    src_type, src_path, _, body_files = get_body_source()
    print(f"Device: {DEVICE.upper()} | Gallery ({len(body_files)} images): {src_path}")
    print(f"Diffusion models: {llama_sd.list_diffusion_models() or 'NONE FOUND'}")

    server = None
    port = START_PORT
    for p in range(START_PORT, START_PORT + 20):
        try:
            server = ThreadingHTTPServer((HOST, p), WebHandler)
            port = p
            break
        except OSError:
            continue

    if server is None:
        raise RuntimeError("Could not bind local port 7860-7879.")

    url = f"http://{HOST}:{port}"
    print(f"FaceLotus WebUI running at: {url}")
    print("Close this window or press Ctrl+C to stop.")

    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
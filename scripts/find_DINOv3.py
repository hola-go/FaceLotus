import os
import sys

sys.dont_write_bytecode = True

# --- PROJECT PATHS (script resides in scripts/, root one level up) ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
for _p in (SCRIPT_DIR, BASE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# --- PROJECT-LOCAL CACHES (BEFORE ML IMPORTS) ---
os.environ["HF_HOME"] = os.path.join(BASE_DIR, "huggingface_cache")
os.environ["TORCH_HOME"] = os.path.join(BASE_DIR, "torch_cache")
os.environ["HF_HUB_OFFLINE"] = "1"

import shutil
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

from pack_dataset import (
    IMAGE_EXTS,
    resolve_image_source,
    read_container_index,
    list_source_images,
    open_pil_from_source,
    save_source_original,
)

# --- PATHS ---
FACE_INPUT_DIR = os.path.join(BASE_DIR, "input_faces")
BODY_DIR = os.path.join(BASE_DIR, "dataset", "bodys")
BODY_BIN = os.path.join(BASE_DIR, "dataset", "bodys.bin")
OUTPUT_DIR = os.path.join(BASE_DIR, "output_matche", "DINOv3")
FEATURES_DIR = os.path.join(BASE_DIR, "features")
BASE_MODEL_DIR = os.path.join(BASE_DIR, "models_base", "dinov3-vitb16")
TRAINED_DIR = os.path.join(BASE_DIR, "models_trained", "dinov3_geom")

# --- SETTINGS ---
TOP_K = 3
BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BICUBIC = getattr(getattr(Image, "Resampling", Image), "BICUBIC")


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


def extract_cls_and_patch_features(model, pixel_values):
    outputs = model(pixel_values=pixel_values)
    hidden = outputs.last_hidden_state
    cls_tok = F.normalize(hidden[:, 0, :], p=2, dim=-1)

    n_register = getattr(model.config, "num_register_tokens", 4)
    patch_tokens = hidden[:, 1 + n_register:, :]
    if patch_tokens.shape[1] == 0:
        patch_tokens = hidden[:, 1:, :]
    patch_mean = F.normalize(patch_tokens.mean(dim=1), p=2, dim=-1)

    return torch.cat([cls_tok, patch_mean], dim=-1)


@torch.inference_mode()
def embed_source(
    source_type, source_path, files, model, processor, head,
    target_w, target_h, use_lab_clahe, embed_dim, do_resize_false, container_index, desc
):
    vectors = []
    valid_names = []
    batch = []

    def run_batch(b):
        if do_resize_false:
            inputs = processor(images=b, do_resize=False, return_tensors="pt").to(DEVICE)
        else:
            inputs = processor(images=b, return_tensors="pt").to(DEVICE)
        with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
            base = extract_cls_and_patch_features(model, inputs["pixel_values"])
            vec = head(base.float())
        return vec.cpu().numpy()

    bin_f = open(source_path, "rb") if source_type == "bin" else None
    try:
        for name in tqdm(files, desc=desc, unit="img"):
            try:
                pil_raw = open_pil_from_source(source_type, source_path, name, container_index, bin_f)
                img = preprocess_pil(pil_raw, target_w, target_h, use_lab_clahe)
                batch.append(img)
                valid_names.append(name)
            except Exception as e:
                print(f"\nSkipping {name}: {e}")

            if len(batch) >= BATCH_SIZE:
                vectors.append(run_batch(batch))
                batch.clear()

        if batch:
            vectors.append(run_batch(batch))
    finally:
        if bin_f is not None:
            bin_f.close()

    if not vectors:
        return np.empty((0, embed_dim), dtype=np.float32), []
    return np.vstack(vectors), valid_names


def load_or_build_body_index(
    source_type, source_path, body_files, container_index, model, processor,
    head_body, heads_path, target_w, target_h, use_lab_clahe, embed_dim, do_resize_false
):
    os.makedirs(FEATURES_DIR, exist_ok=True)
    index_path = os.path.join(FEATURES_DIR, "body_index_dinov3_v2.npz")
    ckpt_sig = f"{os.path.getmtime(heads_path):.6f}_{os.path.getsize(heads_path)}"

    if os.path.isfile(index_path):
        try:
            data = np.load(index_path, allow_pickle=False)
            cached_sig = str(data["ckpt_sig"].item())
            cached_files = data["body_files"].tolist()
            cached_vecs = data["body_vectors"]
            if cached_sig == ckpt_sig and cached_files == body_files and cached_vecs.shape[0] == len(cached_files):
                print("Loaded cached gallery index (DINOv3).")
                return cached_vecs, cached_files
            print("Model or gallery changed — rebuilding index...")
        except Exception:
            print("Index cache corrupted — rebuilding...")

    body_vectors, valid_bodies = embed_source(
        source_type, source_path, body_files, model, processor, head_body,
        target_w, target_h, use_lab_clahe, embed_dim, do_resize_false, container_index,
        desc="Indexing gallery (DINOv3)"
    )
    if valid_bodies:
        np.savez(
            index_path,
            body_vectors=body_vectors,
            body_files=np.array(valid_bodies),
            ckpt_sig=np.array(ckpt_sig),
        )
        print(f"Gallery index saved: {index_path}")
    return body_vectors, valid_bodies


def main():
    heads_path = os.path.join(TRAINED_DIR, "projection_heads.pt")
    if not os.path.isdir(TRAINED_DIR) or not os.path.isfile(heads_path):
        raise FileNotFoundError(f"Trained model not found in {TRAINED_DIR}. Run training first: train_DINOv3.py")

    if not os.path.isdir(FACE_INPUT_DIR):
        raise FileNotFoundError(f"Folder not found: {FACE_INPUT_DIR}")
    face_input_files = sorted(f for f in os.listdir(FACE_INPUT_DIR) if f.lower().endswith(IMAGE_EXTS))
    if not face_input_files:
        print(f"No images in {FACE_INPUT_DIR}.")
        return

    body_source_type, body_source_path = resolve_image_source(BODY_DIR, BODY_BIN)
    if body_source_type is None:
        raise FileNotFoundError(f"Neither {BODY_BIN} nor {BODY_DIR} found")
    body_index = read_container_index(body_source_path) if body_source_type == "bin" else None
    body_input_files = list_source_images(body_source_type, body_source_path, body_index)
    if not body_input_files:
        print("No images found in bodys.")
        return

    model_source = TRAINED_DIR if os.path.isfile(os.path.join(TRAINED_DIR, "config.json")) else BASE_MODEL_DIR
    proc_source = TRAINED_DIR if os.path.isfile(os.path.join(TRAINED_DIR, "preprocessor_config.json")) else BASE_MODEL_DIR
    if not os.path.isdir(model_source):
        raise FileNotFoundError(f"Model not found: DINOv3: {model_source}")

    print(f"Device: {DEVICE.upper()} | Model: {model_source} | Gallery: {body_source_path}")
    ckpt = torch.load(heads_path, map_location=DEVICE, weights_only=False)
    target_size = int(ckpt.get("target_size", 224))
    target_w = int(ckpt.get("target_w", target_size))
    target_h = int(ckpt.get("target_h", target_size))
    use_lab_clahe = bool(ckpt.get("use_lab_clahe", False))
    feature_dim = int(ckpt["feature_dim"])
    embed_dim = int(ckpt["embed_dim"])
    dropout = float(ckpt.get("dropout", 0.2))
    do_resize_false = (target_w != 224 or target_h != 224)

    processor = AutoImageProcessor.from_pretrained(proc_source, local_files_only=True)
    model = AutoModel.from_pretrained(model_source, local_files_only=True).to(DEVICE).eval()

    head_face = ProjectionHead(feature_dim, embed_dim, dropout).to(DEVICE)
    head_body = ProjectionHead(feature_dim, embed_dim, dropout).to(DEVICE)
    head_face.load_state_dict(ckpt["face_head"])
    head_body.load_state_dict(ckpt["body_head"])
    head_face.eval()
    head_body.eval()

    body_vectors, body_files = load_or_build_body_index(
        body_source_type, body_source_path, body_input_files, body_index,
        model, processor, head_body, heads_path, target_w, target_h, use_lab_clahe, embed_dim, do_resize_false
    )
    face_vectors, face_files = embed_source(
        "dir", FACE_INPUT_DIR, face_input_files, model, processor, head_face,
        target_w, target_h, use_lab_clahe, embed_dim, do_resize_false, None,
        desc="Encoding input faces (DINOv3)"
    )

    if not face_files or not body_files:
        print("Failed to extract embeddings.")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    sim = face_vectors @ body_vectors.T
    used_slugs = set()

    bin_f = open(body_source_path, "rb") if body_source_type == "bin" else None
    try:
        for i, face_name in enumerate(face_files):
            stem, f_ext = os.path.splitext(face_name)
            face_slug = stem if stem not in used_slugs else f"{stem}_{f_ext.lstrip('.')}"
            used_slugs.add(face_slug)

            face_src = os.path.join(FACE_INPUT_DIR, face_name)
            face_dst = os.path.join(OUTPUT_DIR, f"{face_slug}_0{f_ext}")
            shutil.copy2(face_src, face_dst)

            top = np.argsort(sim[i])[::-1][:min(TOP_K, len(body_files))]
            for rank, idx in enumerate(top, 1):
                body_name = body_files[idx]
                _, b_ext = os.path.splitext(body_name)
                dst = os.path.join(OUTPUT_DIR, f"{face_slug}_{rank}{b_ext}")
                save_source_original(body_source_type, body_source_path, body_name, dst, body_index, bin_f)

            print(f"{face_name}: saved to {OUTPUT_DIR} ({face_slug}_0..{len(top)})")
    finally:
        if bin_f is not None:
            bin_f.close()

    print(f"\n[OK] Done! Results: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
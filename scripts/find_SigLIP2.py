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
from transformers import AutoImageProcessor, AutoProcessor, AutoModel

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
OUTPUT_DIR = os.path.join(BASE_DIR, "output_matche", "SigLIP2")
FEATURES_DIR = os.path.join(BASE_DIR, "features")
BASE_MODEL_DIR = os.path.join(BASE_DIR, "models_base", "siglip2-base")
TRAINED_DIR = os.path.join(BASE_DIR, "models_trained", "siglip2_geom")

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


def load_image_processor(model_dir):
    try:
        return AutoImageProcessor.from_pretrained(model_dir, local_files_only=True)
    except Exception:
        proc = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        return getattr(proc, "image_processor", proc)


def preprocess_pil(img, target_w=224, target_h=224, use_lab_clahe=True):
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
    if pooler is None and hidden is None:
        raise RuntimeError("Unexpected SigLIP2 vision_model output format")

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


@torch.inference_mode()
def embed_source(
    source_type, source_path, files, vision_model, processor, head,
    target_size, use_lab_clahe, embed_dim, container_index, desc
):
    vectors = []
    valid_names = []
    batch = []

    def run_batch(b):
        inputs = processor(images=b, return_tensors="pt").to(DEVICE)
        with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
            base = extract_siglip_features(vision_model, inputs)
            vec = head(base.float())
        return vec.cpu().numpy()

    bin_f = open(source_path, "rb") if source_type == "bin" else None
    try:
        for name in tqdm(files, desc=desc, unit="img"):
            try:
                pil_raw = open_pil_from_source(source_type, source_path, name, container_index, bin_f)
                img = preprocess_pil(pil_raw, target_size, target_size, use_lab_clahe)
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
    source_type, source_path, body_files, container_index, vision_model, processor,
    head_body, heads_path, target_size, use_lab_clahe, embed_dim
):
    os.makedirs(FEATURES_DIR, exist_ok=True)
    index_path = os.path.join(FEATURES_DIR, "body_index_siglip2_v2.npz")
    ckpt_sig = f"{os.path.getmtime(heads_path):.6f}_{os.path.getsize(heads_path)}"

    if os.path.isfile(index_path):
        try:
            data = np.load(index_path, allow_pickle=False)
            cached_sig = str(data["ckpt_sig"].item())
            cached_files = data["body_files"].tolist()
            cached_vecs = data["body_vectors"]
            if cached_sig == ckpt_sig and cached_files == body_files and cached_vecs.shape[0] == len(cached_files):
                print("Loaded cached gallery index (SigLIP2).")
                return cached_vecs, cached_files
            print("Model or gallery changed — rebuilding index...")
        except Exception:
            print("Index cache corrupted — rebuilding...")

    body_vectors, valid_bodies = embed_source(
        source_type, source_path, body_files, vision_model, processor, head_body,
        target_size, use_lab_clahe, embed_dim, container_index,
        desc="Indexing gallery (SigLIP2)"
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
        raise FileNotFoundError(f"Trained model not found in {TRAINED_DIR}. Run training first: train_SigLIP2.py")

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
        raise FileNotFoundError(f"Model not found: SigLIP2: {model_source}")

    print(f"Device: {DEVICE.upper()} | Model: {model_source} | Gallery: {body_source_path}")
    ckpt = torch.load(heads_path, map_location=DEVICE, weights_only=False)
    target_size = int(ckpt.get("target_size", 224))
    use_lab_clahe = bool(ckpt.get("use_lab_clahe", True))
    feature_dim = int(ckpt["feature_dim"])
    embed_dim = int(ckpt["embed_dim"])
    dropout = float(ckpt.get("dropout", 0.2))

    processor = load_image_processor(proc_source)
    full_model = AutoModel.from_pretrained(model_source, local_files_only=True)
    vision_model = getattr(full_model, "vision_model", full_model).to(DEVICE).eval()
    del full_model

    head_face = ProjectionHead(feature_dim, embed_dim, dropout).to(DEVICE)
    head_body = ProjectionHead(feature_dim, embed_dim, dropout).to(DEVICE)
    head_face.load_state_dict(ckpt["face_head"])
    head_body.load_state_dict(ckpt["body_head"])
    head_face.eval()
    head_body.eval()

    body_vectors, body_files = load_or_build_body_index(
        body_source_type, body_source_path, body_input_files, body_index,
        vision_model, processor, head_body, heads_path, target_size, use_lab_clahe, embed_dim
    )
    face_vectors, face_files = embed_source(
        "dir", FACE_INPUT_DIR, face_input_files, vision_model, processor, head_face,
        target_size, use_lab_clahe, embed_dim, None,
        desc="Encoding input faces (SigLIP2)"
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
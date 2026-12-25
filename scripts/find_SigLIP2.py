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

import shutil
import argparse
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
    build_gallery_manifest,
    open_pil_from_gallery,
    save_original_from_gallery,
    close_bin_handles,
)
from model_registry import (
    resolve_model_dir,
    get_model_index_path,
    get_checkpoint_sig,
    sig_matches,
    format_model_label,
)

FACE_INPUT_DIR = os.path.join(BASE_DIR, "input_faces")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
BODY_DIR = os.path.join(DATASET_DIR, "bodys")
OUTPUT_DIR = os.path.join(BASE_DIR, "output_matche", "SigLIP2")
FEATURES_DIR = os.path.join(BASE_DIR, "features")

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
    return ImageOps.expand(img, (dw // 2, dh // 2, dw - dw // 2, dh - dh // 2), fill=(128, 128, 128))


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
def embed_gallery(keys, entry_map, vision_model, processor, head, target_size, use_lab_clahe, embed_dim, desc):
    vectors, valid_keys, batch = [], [], []
    handles = {}

    def run_batch(b):
        inputs = processor(images=b, return_tensors="pt").to(DEVICE)
        with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
            base = extract_siglip_features(vision_model, inputs)
            vec = head(base.float())
        return vec.cpu().numpy()

    try:
        for k in tqdm(keys, desc=desc, unit="img"):
            try:
                pil_raw = open_pil_from_gallery(k, entry_map, handles)
                batch.append(preprocess_pil(pil_raw, target_size, target_size, use_lab_clahe))
                valid_keys.append(k)
            except Exception as e:
                print(f"\nSkipping {k}: {e}")
            if len(batch) >= BATCH_SIZE:
                vectors.append(run_batch(batch))
                batch.clear()
        if batch:
            vectors.append(run_batch(batch))
    finally:
        close_bin_handles(handles)

    if not vectors:
        return np.empty((0, embed_dim), dtype=np.float32), []
    return np.vstack(vectors), valid_keys


@torch.inference_mode()
def embed_dir(folder, files, vision_model, processor, head, target_size, use_lab_clahe, embed_dim, desc):
    vectors, valid_names, batch = [], [], []

    def run_batch(b):
        inputs = processor(images=b, return_tensors="pt").to(DEVICE)
        with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
            base = extract_siglip_features(vision_model, inputs)
            vec = head(base.float())
        return vec.cpu().numpy()

    for name in tqdm(files, desc=desc, unit="img"):
        try:
            with Image.open(os.path.join(folder, name)) as im:
                batch.append(preprocess_pil(im.convert("RGB"), target_size, target_size, use_lab_clahe))
            valid_names.append(name)
        except Exception as e:
            print(f"\nSkipping {name}: {e}")
        if len(batch) >= BATCH_SIZE:
            vectors.append(run_batch(batch))
            batch.clear()
    if batch:
        vectors.append(run_batch(batch))

    if not vectors:
        return np.empty((0, embed_dim), dtype=np.float32), []
    return np.vstack(vectors), valid_names


def load_or_build_gallery_index(keys, entry_map, vision_model, processor, head_body, model_dir, model_id, target_size, use_lab_clahe, embed_dim):
    os.makedirs(FEATURES_DIR, exist_ok=True)
    index_path = get_model_index_path(FEATURES_DIR, "siglip", model_id)
    ckpt_sig = get_checkpoint_sig(model_dir)
    cached_map = {}

    if os.path.isfile(index_path):
        try:
            data = np.load(index_path, allow_pickle=False)
            cached_sig = str(data["ckpt_sig"].item())
            cached_files = data["body_files"].tolist()
            cached_vecs = data["body_vectors"]
            if sig_matches(cached_sig, model_dir) and cached_vecs.shape[0] == len(cached_files):
                if cached_files == keys:
                    print(f"Loaded cached gallery index (SigLIP2: {len(keys)} images).")
                    return cached_vecs, cached_files
                cached_map = {k: cached_vecs[i] for i, k in enumerate(cached_files)}
        except Exception:
            cached_map = {}

    missing = [k for k in keys if k not in cached_map]
    if missing:
        if cached_map:
            print(f"Incremental indexing (SigLIP2): {len(missing)} new / {len(keys) - len(missing)} cached...")
        new_vecs, valid_new = embed_gallery(
            missing, entry_map, vision_model, processor, head_body,
            target_size, use_lab_clahe, embed_dim,
            desc="Indexing gallery (SigLIP2)"
        )
        for i, k in enumerate(valid_new):
            cached_map[k] = new_vecs[i]

    final_keys = [k for k in keys if k in cached_map]
    if not final_keys:
        return np.empty((0, embed_dim), dtype=np.float32), []
    final_vecs = np.vstack([cached_map[k] for k in final_keys]).astype(np.float32)

    np.savez(index_path, body_vectors=final_vecs, body_files=np.array(final_keys), ckpt_sig=np.array(ckpt_sig))
    print(f"Gallery index saved: {index_path} ({len(final_keys)} images)")
    return final_vecs, final_keys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--siglip-model", default="", help="official | custom:<name>")
    args = parser.parse_args()

    model_req = args.siglip_model or os.environ.get("SIGLIP_MODEL_ID", "") or "official"
    model_dir, model_id = resolve_model_dir("siglip", model_req)
    heads_path = os.path.join(model_dir, "projection_heads.pt")
    if not os.path.isfile(heads_path):
        raise FileNotFoundError(f"Trained model not found: {model_dir}")

    if not os.path.isdir(FACE_INPUT_DIR):
        raise FileNotFoundError(f"Folder not found: {FACE_INPUT_DIR}")
    face_input_files = sorted(f for f in os.listdir(FACE_INPUT_DIR) if f.lower().endswith(IMAGE_EXTS))
    if not face_input_files:
        print(f"No images in {FACE_INPUT_DIR}.")
        return

    keys, entry_map, loaded_bins = build_gallery_manifest(DATASET_DIR, BODY_DIR)
    if not keys:
        print("No gallery images found in dataset/*.bin or dataset/bodys/.")
        return

    bins_txt = ", ".join(f"{b['name']} ({b['count']})" for b in loaded_bins)
    print(f"Device: {DEVICE.upper()} | Model: {format_model_label('siglip', model_id)}")
    print(f"Loaded bins: {bins_txt}")

    ckpt = torch.load(heads_path, map_location=DEVICE, weights_only=False)
    target_size = int(ckpt.get("target_size", 224))
    use_lab_clahe = bool(ckpt.get("use_lab_clahe", True))
    feature_dim = int(ckpt["feature_dim"])
    embed_dim = int(ckpt["embed_dim"])
    dropout = float(ckpt.get("dropout", 0.2))

    processor = load_image_processor(model_dir)
    full_model = AutoModel.from_pretrained(model_dir, local_files_only=True)
    vision_model = getattr(full_model, "vision_model", full_model).to(DEVICE).eval()
    del full_model

    head_face = ProjectionHead(feature_dim, embed_dim, dropout).to(DEVICE)
    head_body = ProjectionHead(feature_dim, embed_dim, dropout).to(DEVICE)
    head_face.load_state_dict(ckpt["face_head"])
    head_body.load_state_dict(ckpt["body_head"])
    head_face.eval()
    head_body.eval()

    body_vectors, body_keys = load_or_build_gallery_index(
        keys, entry_map, vision_model, processor, head_body, model_dir, model_id,
        target_size, use_lab_clahe, embed_dim
    )
    face_vectors, face_files = embed_dir(
        FACE_INPUT_DIR, face_input_files, vision_model, processor, head_face,
        target_size, use_lab_clahe, embed_dim,
        desc="Encoding input faces (SigLIP2)"
    )

    if not face_files or not body_keys:
        print("Failed to extract embeddings.")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    sim = face_vectors @ body_vectors.T
    used_slugs = set()
    handles = {}

    try:
        for i, face_name in enumerate(face_files):
            stem, f_ext = os.path.splitext(face_name)
            face_slug = stem if stem not in used_slugs else f"{stem}_{f_ext.lstrip('.')}"
            used_slugs.add(face_slug)

            shutil.copy2(os.path.join(FACE_INPUT_DIR, face_name), os.path.join(OUTPUT_DIR, f"{face_slug}_0{f_ext}"))
            top = np.argsort(sim[i])[::-1][:min(TOP_K, len(body_keys))]
            for rank, idx in enumerate(top, 1):
                bkey = body_keys[idx]
                _, b_ext = os.path.splitext(entry_map[bkey][2])
                dst = os.path.join(OUTPUT_DIR, f"{face_slug}_{rank}{b_ext}")
                save_original_from_gallery(bkey, dst, entry_map, handles)
            print(f"{face_name}: saved to {OUTPUT_DIR} ({face_slug}_0..{len(top)})")
    finally:
        close_bin_handles(handles)

    print(f"\n[OK] Done! Results: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

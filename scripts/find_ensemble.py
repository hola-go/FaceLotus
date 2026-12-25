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

import json
import random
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
    save_as_jpg_from_gallery,
    save_source_as_jpg,
    close_bin_handles,
)
from model_registry import (
    resolve_model_dir,
    get_model_index_path,
    get_checkpoint_sig,
    sig_matches,
    format_model_label,
)

FACES_DIR = os.path.join(BASE_DIR, "dataset", "faces")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
BODY_DIR = os.path.join(DATASET_DIR, "bodys")
FACE_INPUT_DIR = os.path.join(BASE_DIR, "input_faces")
FEATURES_DIR = os.path.join(BASE_DIR, "features")
OUTPUT_DIR = os.path.join(BASE_DIR, "output_matche", "ensemble")
WEIGHTS_CACHE_JSON = os.path.join(FEATURES_DIR, "ensemble_weights.json")

SEED = 42
VAL_RATIO = 0.10
TEST_RATIO = 0.10
DEFAULT_W_DINO = 0.70
TOP_K = 5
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


def build_pairs_safe(face_files, body_keys):
    face_map = {os.path.splitext(f)[0]: f for f in face_files}
    # Match only against main (unprefixed) keys first
    main_keys = [k for k in body_keys if "::" not in k]
    body_map = {os.path.splitext(f)[0]: f for f in main_keys}
    common_stems = sorted(set(face_map.keys()) & set(body_map.keys()))
    if common_stems and len(common_stems) >= min(len(face_files), len(main_keys)) // 2:
        return [(face_map[k], body_map[k]) for k in common_stems]
    if len(face_files) == len(main_keys) and len(main_keys) > 0:
        return list(zip(face_files, main_keys))
    return []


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
    return ImageOps.expand(img, (dw // 2, dh // 2, dw - dw // 2, dh - dh // 2), fill=(128, 128, 128))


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


@torch.inference_mode()
def embed_items(keys, loader_fn, model_type, backbone, processor, head, target_w, target_h, use_lab_clahe, embed_dim, do_resize_false, desc):
    vectors, valid_keys, batch = [], [], []

    def run_batch(b):
        inp = processor(images=b, do_resize=False, return_tensors="pt").to(DEVICE) if do_resize_false else processor(images=b, return_tensors="pt").to(DEVICE)
        with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
            base = extract_dino_features(backbone, inp["pixel_values"]) if model_type == "dino" else extract_siglip_features(backbone, inp)
            vec = head(base.float())
        return vec.cpu().numpy()

    for k in tqdm(keys, desc=desc, unit="img"):
        try:
            pil_raw = loader_fn(k)
            batch.append(preprocess_pil(pil_raw, target_w, target_h, use_lab_clahe))
            valid_keys.append(k)
        except Exception as e:
            print(f"\nSkipping {k}: {e}")
        if len(batch) >= BATCH_SIZE:
            vectors.append(run_batch(batch))
            batch.clear()
    if batch:
        vectors.append(run_batch(batch))

    if not vectors:
        return np.empty((0, embed_dim), dtype=np.float32), []
    return np.vstack(vectors), valid_keys


def run_model_pipeline(model_dir, model_id, model_type, all_keys, entry_map, need_eval, val_face_files, test_face_files, input_face_files):
    heads_path = os.path.join(model_dir, "projection_heads.pt")
    if not os.path.isfile(heads_path):
        raise FileNotFoundError(f"Checkpoint not found: {heads_path}")

    ckpt = torch.load(heads_path, map_location=DEVICE, weights_only=False)
    target_size = int(ckpt.get("target_size", 224))
    target_w = int(ckpt.get("target_w", target_size))
    target_h = int(ckpt.get("target_h", target_size))
    use_lab_clahe = bool(ckpt.get("use_lab_clahe", False if model_type == "dino" else True))
    feature_dim = int(ckpt["feature_dim"])
    embed_dim = int(ckpt["embed_dim"])
    dropout = float(ckpt.get("dropout", 0.2))
    do_resize_false = (model_type == "dino" and (target_w != 224 or target_h != 224))

    os.makedirs(FEATURES_DIR, exist_ok=True)
    index_path = get_model_index_path(FEATURES_DIR, model_type, model_id)
    ckpt_sig = get_checkpoint_sig(model_dir)
    cached_map = {}

    if os.path.isfile(index_path):
        try:
            data = np.load(index_path, allow_pickle=False)
            cached_vecs = data["body_vectors"]
            cached_files = data["body_files"].tolist()
            if sig_matches(str(data["ckpt_sig"].item()), model_dir) and cached_vecs.shape[0] == len(cached_files):
                cached_map = {k: cached_vecs[i] for i, k in enumerate(cached_files)}
        except Exception:
            cached_map = {}

    missing_keys = [k for k in all_keys if k not in cached_map]
    need_backbone = bool(missing_keys) or need_eval or bool(input_face_files)

    body_vectors = None
    valid_bodies = [k for k in all_keys if k in cached_map]
    val_vecs, val_names = (None, [])
    test_vecs, test_names = (None, [])
    input_vecs, valid_inputs = (None, [])

    if not missing_keys and cached_map:
        print(f"[{model_type.upper()}] Loaded cached gallery index ({len(valid_bodies)} images).")
        body_vectors = np.vstack([cached_map[k] for k in valid_bodies]).astype(np.float32)

    if need_backbone:
        processor = load_image_processor(model_dir)
        full_model = AutoModel.from_pretrained(model_dir, local_files_only=True)
        backbone = (full_model if model_type == "dino" else getattr(full_model, "vision_model", full_model)).to(DEVICE).eval()
        if model_type != "dino":
            del full_model

        head_face = ProjectionHead(feature_dim, embed_dim, dropout).to(DEVICE)
        head_body = ProjectionHead(feature_dim, embed_dim, dropout).to(DEVICE)
        head_face.load_state_dict(ckpt["face_head"])
        head_body.load_state_dict(ckpt["body_head"])
        head_face.eval()
        head_body.eval()

        if missing_keys:
            handles = {}
            try:
                if cached_map:
                    print(f"[{model_type.upper()}] Incremental indexing: {len(missing_keys)} new / {len(cached_map)} cached...")
                new_vecs, valid_new = embed_items(
                    missing_keys,
                    lambda k: open_pil_from_gallery(k, entry_map, handles),
                    model_type, backbone, processor, head_body,
                    target_w, target_h, use_lab_clahe, embed_dim, do_resize_false,
                    desc=f"Indexing gallery ({model_type.upper()})"
                )
                for i, k in enumerate(valid_new):
                    cached_map[k] = new_vecs[i]
            finally:
                close_bin_handles(handles)

            valid_bodies = [k for k in all_keys if k in cached_map]
            body_vectors = np.vstack([cached_map[k] for k in valid_bodies]).astype(np.float32) if valid_bodies else np.empty((0, embed_dim), dtype=np.float32)
            np.savez(index_path, body_vectors=body_vectors, body_files=np.array(valid_bodies), ckpt_sig=np.array(ckpt_sig))

        def open_face(fn):
            with Image.open(os.path.join(FACES_DIR, fn)) as im:
                return im.convert("RGB")

        def open_input(fn):
            with Image.open(os.path.join(FACE_INPUT_DIR, fn)) as im:
                return im.convert("RGB")

        if need_eval and val_face_files:
            val_vecs, val_names = embed_items(
                val_face_files, open_face, model_type, backbone, processor, head_face,
                target_w, target_h, use_lab_clahe, embed_dim, do_resize_false,
                desc=f"Val faces ({model_type.upper()})"
            )
            test_vecs, test_names = embed_items(
                test_face_files, open_face, model_type, backbone, processor, head_face,
                target_w, target_h, use_lab_clahe, embed_dim, do_resize_false,
                desc=f"Test faces ({model_type.upper()})"
            )

        if input_face_files:
            input_vecs, valid_inputs = embed_items(
                input_face_files, open_input, model_type, backbone, processor, head_face,
                target_w, target_h, use_lab_clahe, embed_dim, do_resize_false,
                desc=f"Input faces ({model_type.upper()})"
            )

        del backbone, head_face, head_body
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    return {
        "body": body_vectors,
        "valid_bodies": valid_bodies,
        "val": val_vecs,
        "val_names": val_names,
        "test": test_vecs,
        "test_names": test_names,
        "input": input_vecs,
        "valid_inputs": valid_inputs,
    }


def zscore_rows(mat):
    mean = mat.mean(axis=1, keepdims=True)
    std = mat.std(axis=1, keepdims=True) + 1e-6
    return (mat - mean) / std


def calc_metrics(sim_matrix, target_indices):
    ranks = np.argsort(sim_matrix, axis=1)[:, ::-1]
    target = np.asarray(target_indices)[:, None]
    pos = np.where(ranks == target)[1] + 1
    return {
        "top1": float((pos <= 1).mean()),
        "top3": float((pos <= 3).mean()),
        "top5": float((pos <= 5).mean()),
        "mrr": float((1.0 / pos).mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dino-model", default="")
    parser.add_argument("--siglip-model", default="")
    args = parser.parse_args()

    dino_req = args.dino_model or os.environ.get("DINO_MODEL_ID", "") or "official"
    siglip_req = args.siglip_model or os.environ.get("SIGLIP_MODEL_ID", "") or "official"

    dino_dir, dino_id = resolve_model_dir("dino", dino_req)
    siglip_dir, siglip_id = resolve_model_dir("siglip", siglip_req)

    if not os.path.isfile(os.path.join(dino_dir, "projection_heads.pt")) or not os.path.isfile(os.path.join(siglip_dir, "projection_heads.pt")):
        raise FileNotFoundError("Both trained models required: DINOv3 and SigLIP2.")

    all_keys, entry_map, loaded_bins = build_gallery_manifest(DATASET_DIR, BODY_DIR)
    if not all_keys:
        print("No gallery images found in dataset/*.bin or dataset/bodys/.")
        return

    pair_sig = f"{get_checkpoint_sig(dino_dir)}|{get_checkpoint_sig(siglip_dir)}|{len(all_keys)}"
    cached_weights = None
    if os.path.isfile(WEIGHTS_CACHE_JSON):
        try:
            with open(WEIGHTS_CACHE_JSON, "r", encoding="utf-8") as fp:
                wdata = json.load(fp)
            if wdata.get("pair_sig") == pair_sig:
                cached_weights = wdata
        except Exception:
            pass

    val_face_files, test_face_files = [], []
    face_to_body = {}
    need_eval = (cached_weights is None) and os.path.isdir(FACES_DIR)
    if need_eval:
        raw_face_files = sorted(f for f in os.listdir(FACES_DIR) if f.lower().endswith(IMAGE_EXTS))
        pairs = build_pairs_safe(raw_face_files, all_keys)
        if len(pairs) >= 20:
            face_to_body = dict(pairs)
            all_face_files = [p[0] for p in pairs]
            random.seed(SEED)
            indices = list(range(len(pairs)))
            random.shuffle(indices)
            n_test = max(1, int(len(pairs) * TEST_RATIO))
            n_val = max(1, int(len(pairs) * VAL_RATIO))
            test_face_files = [all_face_files[i] for i in indices[:n_test]]
            val_face_files = [all_face_files[i] for i in indices[n_test:n_test + n_val]]
        else:
            need_eval = False

    input_face_files = (
        sorted(f for f in os.listdir(FACE_INPUT_DIR) if f.lower().endswith(IMAGE_EXTS))
        if os.path.isdir(FACE_INPUT_DIR) else []
    )

    bins_txt = ", ".join(f"{b['name']} ({b['count']})" for b in loaded_bins)
    print(f"Device: {DEVICE.upper()}")
    print(f"Models: DINOv3={format_model_label('dino', dino_id)} | SigLIP2={format_model_label('siglip', siglip_id)}")
    print(f"Loaded bins: {bins_txt}")

    dino = run_model_pipeline(dino_dir, dino_id, "dino", all_keys, entry_map, need_eval, val_face_files, test_face_files, input_face_files)
    siglip = run_model_pipeline(siglip_dir, siglip_id, "siglip", all_keys, entry_map, need_eval, val_face_files, test_face_files, input_face_files)

    sig_body_map = {name: idx for idx, name in enumerate(siglip["valid_bodies"])}
    common_bodies = [name for name in dino["valid_bodies"] if name in sig_body_map]
    dino_body_idx = [i for i, name in enumerate(dino["valid_bodies"]) if name in sig_body_map]
    sig_body_idx = [sig_body_map[name] for name in common_bodies]

    dino_body_mat = dino["body"][dino_body_idx]
    sig_body_mat = siglip["body"][sig_body_idx]
    body_col_map = {name: col for col, name in enumerate(common_bodies)}

    if cached_weights is not None:
        best_w = float(cached_weights["w_dino"])
        m = cached_weights.get("test_metrics")
        print(f"\nLoaded cached ensemble weight: w_dino={best_w:.2f}, w_siglip={1-best_w:.2f}")
        if m:
            print(f"Cached TEST: Top-1={m['top1']:.4f} | Top-3={m['top3']:.4f} | Top-5={m['top5']:.4f} | MRR={m['mrr']:.4f}")
    elif need_eval and dino["val"] is not None and siglip["val"] is not None:
        def align_eval(d_vecs, d_names, s_vecs, s_names):
            s_map = {fn: i for i, fn in enumerate(s_names)}
            kept = [fn for fn in d_names if fn in s_map and face_to_body.get(fn) in body_col_map]
            d_i = [i for i, fn in enumerate(d_names) if fn in s_map and face_to_body.get(fn) in body_col_map]
            s_i = [s_map[fn] for fn in kept]
            targets = [body_col_map[face_to_body[fn]] for fn in kept]
            return d_vecs[d_i], s_vecs[s_i], targets

        d_val, s_val, val_targets = align_eval(dino["val"], dino["val_names"], siglip["val"], siglip["val_names"])
        d_test, s_test, test_targets = align_eval(dino["test"], dino["test_names"], siglip["test"], siglip["test_names"])

        val_dino_sim = zscore_rows(d_val @ dino_body_mat.T)
        val_sig_sim = zscore_rows(s_val @ sig_body_mat.T)
        test_dino_sim = zscore_rows(d_test @ dino_body_mat.T)
        test_sig_sim = zscore_rows(s_test @ sig_body_mat.T)

        best_w = 1.0
        best_val_mrr = -1.0
        for w in np.linspace(0.0, 1.0, 21):
            m_val = calc_metrics(w * val_dino_sim + (1.0 - w) * val_sig_sim, val_targets)
            if m_val["mrr"] > best_val_mrr:
                best_val_mrr = m_val["mrr"]
                best_w = float(w)

        m_dino_test = calc_metrics(test_dino_sim, test_targets)
        m_sig_test = calc_metrics(test_sig_sim, test_targets)
        m_ens_test = calc_metrics(best_w * test_dino_sim + (1.0 - best_w) * test_sig_sim, test_targets)

        print("\n--- TEST COMPARISON ---")
        print(f"DINOv3 only   : Top-1={m_dino_test['top1']:.4f} | Top-3={m_dino_test['top3']:.4f} | Top-5={m_dino_test['top5']:.4f} | MRR={m_dino_test['mrr']:.4f}")
        print(f"SigLIP2 only  : Top-1={m_sig_test['top1']:.4f} | Top-3={m_sig_test['top3']:.4f} | Top-5={m_sig_test['top5']:.4f} | MRR={m_sig_test['mrr']:.4f}")
        print(f"Ensemble (w_dino={best_w:.2f}, w_siglip={1-best_w:.2f}):")
        print(f"              : Top-1={m_ens_test['top1']:.4f} | Top-3={m_ens_test['top3']:.4f} | Top-5={m_ens_test['top5']:.4f} | MRR={m_ens_test['mrr']:.4f}")

        if dino_id == "official" and siglip_id == "official":
            os.makedirs(FEATURES_DIR, exist_ok=True)
            with open(WEIGHTS_CACHE_JSON, "w", encoding="utf-8") as fp:
                json.dump({"w_dino": best_w, "pair_sig": pair_sig, "test_metrics": m_ens_test}, fp, indent=2)
    else:
        best_w = DEFAULT_W_DINO
        print(f"\nVAL calibration skipped — using default weight: w_dino={best_w:.2f}, w_siglip={1-best_w:.2f}")

    if not input_face_files or dino["input"] is None or siglip["input"] is None:
        print("\nNo images in input_faces — search skipped.")
        return

    sig_in_map = {name: idx for idx, name in enumerate(siglip["valid_inputs"])}
    common_inputs = [name for name in dino["valid_inputs"] if name in sig_in_map]
    if not common_inputs:
        print("Failed to process any images from input_faces.")
        return

    dino_in_idx = [i for i, name in enumerate(dino["valid_inputs"]) if name in sig_in_map]
    sig_in_idx = [sig_in_map[name] for name in common_inputs]

    sim_in_dino = zscore_rows(dino["input"][dino_in_idx] @ dino_body_mat.T)
    sim_in_sig = zscore_rows(siglip["input"][sig_in_idx] @ sig_body_mat.T)
    sim_total = best_w * sim_in_dino + (1.0 - best_w) * sim_in_sig

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    used_stems = set()
    handles = {}

    try:
        for i, face_name in enumerate(tqdm(common_inputs, desc="Saving to output_matche\\ensemble", unit="img")):
            stem, ext = os.path.splitext(face_name)
            base_stem = stem if stem not in used_stems else f"{stem}_{ext.lstrip('.')}"
            used_stems.add(base_stem)

            save_source_as_jpg("dir", FACE_INPUT_DIR, face_name, os.path.join(OUTPUT_DIR, f"{base_stem}_0.jpg"))
            top = np.argsort(sim_total[i])[::-1][:min(TOP_K, len(common_bodies))]
            for rank, idx in enumerate(top, 1):
                bkey = common_bodies[idx]
                save_as_jpg_from_gallery(bkey, os.path.join(OUTPUT_DIR, f"{base_stem}_{rank}.jpg"), entry_map, handles)
    finally:
        close_bin_handles(handles)

    print(f"\n[OK] Done! Files saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

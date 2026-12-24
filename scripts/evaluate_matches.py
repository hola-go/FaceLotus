import os
import sys

sys.dont_write_bytecode = True

# --- PROJECT PATHS (script resides in scripts/, root one level up) ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)

# --- PROJECT-LOCAL CACHES (BEFORE ML IMPORTS) ---
os.environ["HF_HOME"] = os.path.join(BASE_DIR, "huggingface_cache")
os.environ["TORCH_HOME"] = os.path.join(BASE_DIR, "torch_cache")
os.environ["HF_HUB_OFFLINE"] = "1"

import re
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoProcessor, AutoModel

# --- PATHS ---
OUTPUT_ROOT = os.path.join(BASE_DIR, "output_matche")
EVAL_SUBFOLDERS = ["DINOv3", "SigLIP2", "ensemble"]

BASE_DINO_DIR = os.path.join(BASE_DIR, "models_base", "dinov3-vitb16")
BASE_SIGLIP_DIR = os.path.join(BASE_DIR, "models_base", "siglip2-base")
TRAINED_DINO_DIR = os.path.join(BASE_DIR, "models_trained", "dinov3_geom")
TRAINED_SIGLIP_DIR = os.path.join(BASE_DIR, "models_trained", "siglip2_geom")

# --- SETTINGS ---
COMPARE_NUMS = None      # None = compare _0 with all (_1, _2, _3...). Or set {2, 3, 4, 5}
IDEAL_THRESHOLD = 75.0   # 0-100 threshold for an ideal match
W_DINO = 0.50            # DINOv3 weight (shape, contours, proportions)
W_SIGLIP = 0.50          # SigLIP2 weight (texture, skin, details)
DINO_W, DINO_H = 400, 528
SIGLIP_SIZE = 224
BATCH_SIZE = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
BICUBIC = getattr(getattr(Image, "Resampling", Image), "BICUBIC")


def natural_key(text):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", text)]


def collect_groups(folder):
    if not os.path.isdir(folder):
        return []

    groups = {}
    for fname in os.listdir(folder):
        if not fname.lower().endswith(IMAGE_EXTS):
            continue
        stem, _ = os.path.splitext(fname)
        if "_" not in stem:
            continue
        group_name, idx_str = stem.rsplit("_", 1)
        if not idx_str.isdigit():
            continue
        idx = int(idx_str)
        groups.setdefault(group_name, {})[idx] = os.path.join(folder, fname)

    valid_groups = []
    for gname in sorted(groups.keys(), key=natural_key):
        items = groups[gname]
        if 0 not in items:
            continue
        cand_indices = sorted(
            idx for idx in items.keys()
            if idx > 0 and (COMPARE_NUMS is None or idx in COMPARE_NUMS)
        )
        if cand_indices:
            valid_groups.append((gname, items[0], [items[idx] for idx in cand_indices]))
    return valid_groups


def load_image_processor(model_dir):
    try:
        return AutoImageProcessor.from_pretrained(model_dir, local_files_only=True)
    except Exception:
        proc = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        return getattr(proc, "image_processor", proc)


def preprocess_letterbox(path, target_w, target_h):
    try:
        with Image.open(path) as im:
            img = im.convert("RGB")
    except Exception as e:
        raise RuntimeError(f"Failed to read file {path}: {e}")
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
    return F.normalize(torch.cat([cls_tok, patch_mean], dim=-1), p=2, dim=-1)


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
    return F.normalize(torch.cat([pooler_norm, patch_mean], dim=-1), p=2, dim=-1)


@torch.inference_mode()
def encode_same_domain(file_paths, model_type, model_dir):
    processor = load_image_processor(model_dir)
    full_model = AutoModel.from_pretrained(model_dir, local_files_only=True)
    backbone = (full_model if model_type == "dino" else getattr(full_model, "vision_model", full_model)).to(DEVICE).eval()
    if model_type != "dino":
        del full_model

    if model_type == "dino":
        tw, th, do_resize_false = DINO_W, DINO_H, True
    else:
        size_cfg = getattr(processor, "size", {}) or {}
        s = int(size_cfg.get("height") or size_cfg.get("shortest_edge") or SIGLIP_SIZE)
        tw, th, do_resize_false = s, s, False

    unique_paths = list(dict.fromkeys(file_paths))
    vecs, batch = [], []

    def run_batch(b):
        if do_resize_false:
            inputs = processor(images=b, do_resize=False, return_tensors="pt").to(DEVICE)
        else:
            inputs = processor(images=b, return_tensors="pt").to(DEVICE)
        with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
            feat = extract_dino_features(backbone, inputs["pixel_values"]) if model_type == "dino" else extract_siglip_features(backbone, inputs)
        return feat.float().cpu().numpy()

    for p in tqdm(unique_paths, desc=f"Analyzing ({model_type.upper()})", unit="img"):
        batch.append(preprocess_letterbox(p, tw, th))
        if len(batch) >= BATCH_SIZE:
            vecs.append(run_batch(batch))
            batch.clear()
    if batch:
        vecs.append(run_batch(batch))

    del backbone
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    all_vecs = np.vstack(vecs)
    return {p: all_vecs[i] for i, p in enumerate(unique_paths)}


def cosine_to_100_same_domain(cos_val):
    """0-100 similarity scale for same-domain images (body <-> body)."""
    return float(np.clip((cos_val - 0.40) / 0.55 * 100.0, 0.0, 100.0))


def pick_model_dir(base_dir, trained_dir):
    if os.path.isdir(base_dir) and os.path.isfile(os.path.join(base_dir, "config.json")):
        return base_dir
    if os.path.isdir(trained_dir) and os.path.isfile(os.path.join(trained_dir, "config.json")):
        return trained_dir
    return None


def main():
    targets = []
    for sub in EVAL_SUBFOLDERS:
        folder = os.path.join(OUTPUT_ROOT, sub)
        groups = collect_groups(folder)
        if groups:
            targets.append((sub, folder, groups))

    if not targets:
        root_groups = collect_groups(OUTPUT_ROOT)
        if root_groups:
            targets.append(("output_matche", OUTPUT_ROOT, root_groups))

    if not targets:
        print(f"No groups (*_0 + *_1..) found in {OUTPUT_ROOT}.")
        return

    dino_dir = pick_model_dir(BASE_DINO_DIR, TRAINED_DINO_DIR)
    siglip_dir = pick_model_dir(BASE_SIGLIP_DIR, TRAINED_SIGLIP_DIR)
    if dino_dir is None and siglip_dir is None:
        raise FileNotFoundError("DINOv3/SigLIP2 models not found in models_base/ or models_trained/.")

    all_paths = []
    for _, _, groups in targets:
        for _, orig, cands in groups:
            all_paths.append(orig)
            all_paths.extend(cands)

    print(f"Device: {DEVICE.upper()} | Folders to evaluate: {len(targets)}")
    dino_map = encode_same_domain(all_paths, "dino", dino_dir) if dino_dir else None
    siglip_map = encode_same_domain(all_paths, "siglip", siglip_dir) if siglip_dir else None

    for label, folder, groups in targets:
        group_means = []
        total_cands = 0
        total_ideal_cands = 0
        groups_with_ideal = 0
        lines = [f"Visual Similarity Report ({label})", "=" * 46]

        for gname, orig_p, cand_list in groups:
            scores_100 = []
            for cand_p in cand_list:
                cos_sum, w_sum = 0.0, 0.0
                if dino_map is not None:
                    w = W_DINO if siglip_map is not None else 1.0
                    cos_sum += w * float(np.dot(dino_map[orig_p], dino_map[cand_p]))
                    w_sum += w
                if siglip_map is not None:
                    w = W_SIGLIP if dino_map is not None else 1.0
                    cos_sum += w * float(np.dot(siglip_map[orig_p], siglip_map[cand_p]))
                    w_sum += w
                scores_100.append(cosine_to_100_same_domain(cos_sum / w_sum))

            avg_100 = float(np.mean(scores_100))
            best_100 = float(np.max(scores_100))
            ideal_cnt = sum(1 for sc in scores_100 if sc >= IDEAL_THRESHOLD)

            total_cands += len(cand_list)
            total_ideal_cands += ideal_cnt
            if ideal_cnt > 0:
                groups_with_ideal += 1

            group_means.append(avg_100)
            lines.append(f"{gname}: {avg_100:.1f}/100 (best: {best_100:.1f}/100, ideal: {ideal_cnt})")

        overall_100 = float(np.mean(group_means))
        lines.append("=" * 46)
        lines.append(f"Groups evaluated: {len(groups)}")
        lines.append(f"Overall folder score: {overall_100:.1f}/100")
        lines.append(f"Ideal matches (>={IDEAL_THRESHOLD:.0f}/100): {total_ideal_cands} / {total_cands}")
        lines.append(f"Groups with ideal match: {groups_with_ideal} / {len(groups)}")

        report_text = "\n".join(lines)
        report_txt = os.path.join(folder, "similarity_report.txt")
        with open(report_txt, "w", encoding="utf-8") as f:
            f.write(report_text + "\n")

        print("\n" + report_text)
        print(f"Saved to: {report_txt}")


if __name__ == "__main__":
    main()
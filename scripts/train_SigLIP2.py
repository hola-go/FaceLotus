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
import math
import random
import argparse
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, ImageOps
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoProcessor, AutoModel

from model_registry import resolve_model_dir, resolve_save_dir, format_model_label

FACES_DIR = os.path.join(BASE_DIR, "dataset", "faces")
BODY_DIR = os.path.join(BASE_DIR, "dataset", "bodys")

SEED = 42
BATCH_SIZE = 16
EPOCHS = 25
PATIENCE = 6
WARMUP_EPOCHS = 2
BACKBONE_LR_FRESH = 1e-5
HEAD_LR_FRESH = 2e-4
BACKBONE_LR_CONT = 2e-6
HEAD_LR_CONT = 5e-5
WEIGHT_DECAY = 1e-2
EMBED_DIM = 256
DROPOUT = 0.2
VAL_RATIO = 0.10
TEST_RATIO = 0.10
USE_LAB_CLAHE = True
NUM_WORKERS = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
BICUBIC = getattr(getattr(Image, "Resampling", Image), "BICUBIC")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_image_processor(model_dir):
    try:
        return AutoImageProcessor.from_pretrained(model_dir, local_files_only=True)
    except Exception:
        proc = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        return getattr(proc, "image_processor", proc)


def list_images(folder):
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Folder not found: {folder}")
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTS))


def build_pairs(faces_dir, body_dir):
    face_files = list_images(faces_dir)
    body_files = list_images(body_dir)

    if len(face_files) != len(body_files):
        raise RuntimeError(
            f"Face count ({len(face_files)}) does not match body count ({len(body_files)})!"
        )

    face_map = {os.path.splitext(f)[0]: f for f in face_files}
    body_map = {os.path.splitext(f)[0]: f for f in body_files}

    if set(face_map.keys()) == set(body_map.keys()) and len(face_map) == len(face_files):
        keys = sorted(face_map.keys())
        pairs = [(face_map[k], body_map[k]) for k in keys]
        print(f"Pairs matched by filename stem (total {len(pairs)}).")
    else:
        pairs = list(zip(face_files, body_files))
        print(f"Warning: filenames differ, matched by sorted order ({len(pairs)}).")
        for f, b in pairs[:5]:
            print(f"  {f}  <-->  {b}")

    return pairs


def preprocess_image(path, target_size=224, use_lab_clahe=True):
    with Image.open(path) as im:
        img = im.convert("RGB")

    if use_lab_clahe:
        arr = np.asarray(img)
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        arr = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)
        img = Image.fromarray(arr)

    img = ImageOps.contain(img, (target_size, target_size), method=BICUBIC)
    dw = target_size - img.width
    dh = target_size - img.height
    padding = (dw // 2, dh // 2, dw - dw // 2, dh - dh // 2)
    return ImageOps.expand(img, padding, fill=(128, 128, 128))


class PairedDataset(Dataset):
    def __init__(self, face_files, body_files, processor, target_size, use_lab_clahe, augment=False):
        self.face_files = face_files
        self.body_files = body_files
        self.processor = processor
        self.target_size = target_size
        self.use_lab_clahe = use_lab_clahe
        self.augment = augment
        self.color_aug = transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08, hue=0.02)

    def __len__(self):
        return len(self.face_files)

    def _load_one(self, folder, filename):
        img = preprocess_image(os.path.join(folder, filename), self.target_size, self.use_lab_clahe)
        if self.augment:
            if random.random() < 0.5:
                img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() < 0.7:
                img = self.color_aug(img)
        return self.processor(images=img, return_tensors="pt")

    def __getitem__(self, idx):
        f_inp = self._load_one(FACES_DIR, self.face_files[idx])
        b_inp = self._load_one(BODY_DIR, self.body_files[idx])
        item = {
            "face_pixel_values": f_inp["pixel_values"].squeeze(0),
            "body_pixel_values": b_inp["pixel_values"].squeeze(0),
        }
        if "spatial_shapes" in f_inp:
            item["face_spatial_shapes"] = f_inp["spatial_shapes"].squeeze(0)
            item["body_spatial_shapes"] = b_inp["spatial_shapes"].squeeze(0)
        if "pixel_attention_mask" in f_inp:
            item["face_pixel_attention_mask"] = f_inp["pixel_attention_mask"].squeeze(0)
            item["body_pixel_attention_mask"] = b_inp["pixel_attention_mask"].squeeze(0)
        return item


def extract_siglip_features(vision_model, pixel_values, pixel_attention_mask=None, spatial_shapes=None):
    if spatial_shapes is not None:
        outputs = vision_model(
            pixel_values=pixel_values,
            attention_mask=pixel_attention_mask,
            spatial_shapes=spatial_shapes,
        )
    else:
        outputs = vision_model(pixel_values=pixel_values)

    pooler = getattr(outputs, "pooler_output", None)
    hidden = getattr(outputs, "last_hidden_state", None)
    if pooler is None and hidden is None:
        raise RuntimeError("Unexpected SigLIP2 vision_model output format")

    if hidden is not None:
        if pixel_attention_mask is not None and pixel_attention_mask.ndim == 2 and pixel_attention_mask.shape[1] == hidden.shape[1]:
            m = pixel_attention_mask.unsqueeze(-1).to(hidden.dtype)
            patch_mean = (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        else:
            patch_mean = hidden.mean(dim=1)
        patch_mean = F.normalize(patch_mean, p=2, dim=-1)
    else:
        patch_mean = F.normalize(pooler, p=2, dim=-1)

    pooler_norm = F.normalize(pooler, p=2, dim=-1) if pooler is not None else patch_mean
    return torch.cat([pooler_norm, patch_mean], dim=-1)


class ProjectionHead(nn.Module):
    def __init__(self, in_dim, out_dim=EMBED_DIM, dropout=DROPOUT):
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


@torch.no_grad()
def retrieval_metrics(face_z, body_gallery_z, target_indices):
    sim = face_z @ body_gallery_z.T
    ranks = torch.argsort(sim, dim=1, descending=True)
    target = torch.as_tensor(target_indices, device=sim.device).unsqueeze(1)
    rank = (ranks == target).nonzero()[:, 1] + 1
    return {
        "top1": float((rank <= 1).float().mean().item()),
        "top3": float((rank <= min(3, sim.shape[1])).float().mean().item()),
        "top5": float((rank <= min(5, sim.shape[1])).float().mean().item()),
        "mrr": float((1.0 / rank.float()).mean().item()),
    }


@torch.inference_mode()
def encode_faces(vision_model, head_face, loader):
    vision_model.eval()
    head_face.eval()
    zs = []
    for batch in loader:
        f_px = batch["face_pixel_values"].to(DEVICE, non_blocking=True)
        f_mask = batch.get("face_pixel_attention_mask")
        f_shapes = batch.get("face_spatial_shapes")
        if f_mask is not None:
            f_mask = f_mask.to(DEVICE, non_blocking=True)
        if f_shapes is not None:
            f_shapes = f_shapes.to(DEVICE, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
            base = extract_siglip_features(vision_model, f_px, f_mask, f_shapes)
            zs.append(head_face(base).float())
    return torch.cat(zs, dim=0)


@torch.inference_mode()
def encode_body_gallery(vision_model, head_body, processor, body_files, target_size, use_lab_clahe):
    vision_model.eval()
    head_body.eval()
    zs = []
    eval_bs = max(BATCH_SIZE, 32)
    for start in range(0, len(body_files), eval_bs):
        imgs = [
            preprocess_image(os.path.join(BODY_DIR, name), target_size, use_lab_clahe)
            for name in body_files[start:start + eval_bs]
        ]
        inputs = processor(images=imgs, return_tensors="pt").to(DEVICE)
        with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
            base = extract_siglip_features(
                vision_model,
                inputs["pixel_values"],
                inputs.get("pixel_attention_mask"),
                inputs.get("spatial_shapes"),
            )
            zs.append(head_body(base).float())
    return torch.cat(zs, dim=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="", help="official | base | custom:<name> | path")
    parser.add_argument("--save-name", default="", help="Folder name inside models_custom/ (or 'official')")
    args = parser.parse_args()

    set_seed()
    base_req = args.base_model or os.environ.get("TRAIN_BASE_MODEL", "") or "official"
    save_req = args.save_name or os.environ.get("TRAIN_SAVE_NAME", "")

    model_src_dir, parent_id = resolve_model_dir("siglip", base_req)
    if not os.path.isdir(model_src_dir) or not os.path.isfile(os.path.join(model_src_dir, "config.json")):
        if not args.base_model and not os.environ.get("TRAIN_BASE_MODEL"):
            alt_dir, alt_id = resolve_model_dir("siglip", "base")
            if os.path.isdir(alt_dir) and os.path.isfile(os.path.join(alt_dir, "config.json")):
                model_src_dir, parent_id = alt_dir, alt_id
        if not os.path.isdir(model_src_dir) or not os.path.isfile(os.path.join(model_src_dir, "config.json")):
            raise FileNotFoundError(f"Starting SigLIP2 model not found: {model_src_dir}")

    save_dir, save_id = resolve_save_dir("siglip", save_req or "siglip2_custom")
    src_heads_path = os.path.join(model_src_dir, "projection_heads.pt")
    is_continue = os.path.isfile(src_heads_path)

    print(f"Start model : {format_model_label('siglip', parent_id)} -> {model_src_dir}")
    print(f"Save target : {format_model_label('siglip', save_id)} -> {save_dir}")
    print(f"Mode        : {'CONTINUE fine-tuning (existing heads loaded)' if is_continue else 'FRESH training (new heads)'}")

    pairs = build_pairs(FACES_DIR, BODY_DIR)
    n = len(pairs)
    if n < 20:
        raise RuntimeError(f"Too few pairs for train/val split: {n}")

    face_files = [p[0] for p in pairs]
    body_files = [p[1] for p in pairs]

    indices = list(range(n))
    random.shuffle(indices)
    n_test = max(1, int(n * TEST_RATIO))
    n_val = max(1, int(n * VAL_RATIO))
    test_idx = indices[:n_test]
    val_idx = indices[n_test:n_test + n_val]
    train_idx = indices[n_test + n_val:]
    print(f"Split: Train={len(train_idx)} | Val={len(val_idx)} | Test={len(test_idx)}")

    processor = load_image_processor(model_src_dir)
    full_model = AutoModel.from_pretrained(model_src_dir, local_files_only=True).to(DEVICE)

    for p in full_model.parameters():
        p.requires_grad = False
    vision_model = getattr(full_model, "vision_model", full_model)
    for p in vision_model.parameters():
        p.requires_grad = True

    vision_cfg = getattr(full_model.config, "vision_config", full_model.config)
    hidden_size = int(vision_cfg.hidden_size)
    feature_dim = hidden_size * 2
    size_cfg = getattr(processor, "size", {}) or {}
    target_size = int(size_cfg.get("height") or size_cfg.get("shortest_edge") or 224)
    embed_dim = EMBED_DIM
    dropout = DROPOUT
    use_lab_clahe = USE_LAB_CLAHE

    if is_continue:
        src_ckpt = torch.load(src_heads_path, map_location=DEVICE, weights_only=False)
        target_size = int(src_ckpt.get("target_size", target_size))
        use_lab_clahe = bool(src_ckpt.get("use_lab_clahe", use_lab_clahe))
        feature_dim = int(src_ckpt.get("feature_dim", feature_dim))
        embed_dim = int(src_ckpt.get("embed_dim", embed_dim))
        dropout = float(src_ckpt.get("dropout", dropout))

    head_face = ProjectionHead(feature_dim, embed_dim, dropout).to(DEVICE)
    head_body = ProjectionHead(feature_dim, embed_dim, dropout).to(DEVICE)
    if is_continue:
        head_face.load_state_dict(src_ckpt["face_head"])
        head_body.load_state_dict(src_ckpt["body_head"])

    logit_scale = nn.Parameter(torch.tensor(np.log(1.0 / 0.07), dtype=torch.float32, device=DEVICE))

    def make_loader(ids, augment=False, shuffle=False):
        ds = PairedDataset(
            [face_files[i] for i in ids],
            [body_files[i] for i in ids],
            processor, target_size, use_lab_clahe, augment=augment
        )
        return DataLoader(
            ds, batch_size=BATCH_SIZE, shuffle=shuffle,
            num_workers=NUM_WORKERS, drop_last=(shuffle and len(ids) >= BATCH_SIZE)
        )

    train_loader = make_loader(train_idx, augment=True, shuffle=True)
    val_loader = make_loader(val_idx, augment=False, shuffle=False)
    test_loader = make_loader(test_idx, augment=False, shuffle=False)

    backbone_lr = BACKBONE_LR_CONT if is_continue else BACKBONE_LR_FRESH
    head_lr = HEAD_LR_CONT if is_continue else HEAD_LR_FRESH

    head_params = list(head_face.parameters()) + list(head_body.parameters()) + [logit_scale]
    backbone_params = list(vision_model.parameters())
    all_params = backbone_params + head_params

    optimizer = optim.AdamW(
        [
            {"params": backbone_params, "lr": backbone_lr},
            {"params": head_params, "lr": head_lr},
        ],
        weight_decay=WEIGHT_DECAY,
    )

    def lr_lambda(epoch_idx):
        if epoch_idx < WARMUP_EPOCHS:
            return float(epoch_idx + 1) / float(max(1, WARMUP_EPOCHS))
        progress = float(epoch_idx - WARMUP_EPOCHS) / float(max(1, EPOCHS - WARMUP_EPOCHS))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))

    os.makedirs(save_dir, exist_ok=True)
    heads_path = os.path.join(save_dir, "projection_heads.pt")

    best_mrr = -1.0
    baseline_metrics = None
    best_epoch = 0
    patience_cnt = 0
    history = []

    if is_continue:
        val_f_z = encode_faces(vision_model, head_face, val_loader)
        gallery_z = encode_body_gallery(vision_model, head_body, processor, body_files, target_size, use_lab_clahe)
        baseline_metrics = retrieval_metrics(val_f_z, gallery_z, val_idx)
        print(
            f"Baseline (BEFORE) | val_top1={baseline_metrics['top1']:.3f} | "
            f"val_top3={baseline_metrics['top3']:.3f} | val_mrr={baseline_metrics['mrr']:.4f}"
        )

    for epoch in range(1, EPOCHS + 1):
        vision_model.train()
        head_face.train()
        head_body.train()

        total_loss = 0.0
        steps = 0
        bar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")

        for batch in bar:
            f_px = batch["face_pixel_values"].to(DEVICE, non_blocking=True)
            b_px = batch["body_pixel_values"].to(DEVICE, non_blocking=True)
            f_mask = batch.get("face_pixel_attention_mask")
            b_mask = batch.get("body_pixel_attention_mask")
            f_shapes = batch.get("face_spatial_shapes")
            b_shapes = batch.get("body_spatial_shapes")

            if f_mask is not None:
                f_mask = f_mask.to(DEVICE, non_blocking=True)
                b_mask = b_mask.to(DEVICE, non_blocking=True)
            if f_shapes is not None:
                f_shapes = f_shapes.to(DEVICE, non_blocking=True)
                b_shapes = b_shapes.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
                f_base = extract_siglip_features(vision_model, f_px, f_mask, f_shapes)
                b_base = extract_siglip_features(vision_model, b_px, b_mask, b_shapes)
                f_z = head_face(f_base)
                b_z = head_body(b_base)

                scale = logit_scale.exp().clamp(max=100.0)
                logits = (f_z @ b_z.T) * scale
                labels = torch.arange(f_px.size(0), device=DEVICE)
                loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            steps += 1
            bar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()

        val_f_z = encode_faces(vision_model, head_face, val_loader)
        gallery_z = encode_body_gallery(vision_model, head_body, processor, body_files, target_size, use_lab_clahe)
        metrics = retrieval_metrics(val_f_z, gallery_z, val_idx)

        avg_loss = total_loss / max(1, steps)
        history.append({"epoch": epoch, "train_loss": avg_loss, **metrics})
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | loss={avg_loss:.4f} | "
            f"val_top1={metrics['top1']:.3f} | val_top3={metrics['top3']:.3f} | val_mrr={metrics['mrr']:.4f}"
        )

        if metrics["mrr"] > best_mrr:
            best_mrr = metrics["mrr"]
            best_epoch = epoch
            patience_cnt = 0

            full_model.save_pretrained(save_dir)
            processor.save_pretrained(save_dir)
            torch.save(
                {
                    "model_type": "siglip",
                    "parent_model": parent_id,
                    "face_head": head_face.state_dict(),
                    "body_head": head_body.state_dict(),
                    "hidden_size": hidden_size,
                    "feature_dim": feature_dim,
                    "embed_dim": embed_dim,
                    "dropout": dropout,
                    "target_size": target_size,
                    "use_lab_clahe": use_lab_clahe,
                    "best_epoch": best_epoch,
                    "validation_metrics": metrics,
                    "baseline_metrics": baseline_metrics,
                    "seed": SEED,
                },
                heads_path,
            )
            print(f"  -> New best checkpoint saved (val_mrr={best_mrr:.4f})")
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                print(f"Early stopping at epoch {epoch}: val_mrr did not improve for {PATIENCE} epochs.")
                break

    best_full = AutoModel.from_pretrained(save_dir, local_files_only=True).to(DEVICE).eval()
    best_vision = getattr(best_full, "vision_model", best_full)
    ckpt = torch.load(heads_path, map_location=DEVICE, weights_only=False)
    head_face.load_state_dict(ckpt["face_head"])
    head_body.load_state_dict(ckpt["body_head"])

    test_f_z = encode_faces(best_vision, head_face, test_loader)
    gallery_z = encode_body_gallery(best_vision, head_body, processor, body_files, target_size, use_lab_clahe)
    test_metrics = retrieval_metrics(test_f_z, gallery_z, test_idx)

    report_path = os.path.join(save_dir, "training_report.json")
    with open(report_path, "w", encoding="utf-8") as fp:
        json.dump(
            {
                "model_type": "siglip",
                "parent_model": parent_id,
                "save_id": save_id,
                "pairs": n,
                "train_count": len(train_idx),
                "val_count": len(val_idx),
                "test_count": len(test_idx),
                "use_lab_clahe": use_lab_clahe,
                "target_size": target_size,
                "baseline_metrics": baseline_metrics,
                "best_epoch": best_epoch,
                "best_val_mrr": best_mrr,
                "test_metrics": test_metrics,
                "history": history,
            },
            fp,
            ensure_ascii=False,
            indent=2,
        )

    print(
        f"\n[OK] Best epoch: {best_epoch}\n"
        f"TEST (out of {n} gallery images): Top-1={test_metrics['top1']:.3f}, "
        f"Top-3={test_metrics['top3']:.3f}, Top-5={test_metrics['top5']:.3f}, MRR={test_metrics['mrr']:.4f}\n"
        f"Model saved to: {save_dir}"
    )


if __name__ == "__main__":
    main()

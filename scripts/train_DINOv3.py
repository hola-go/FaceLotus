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

import json
import math
import random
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
from transformers import AutoImageProcessor, AutoModel

# --- PATHS ---
FACES_DIR = os.path.join(BASE_DIR, "dataset", "faces")
BODY_DIR = os.path.join(BASE_DIR, "dataset", "bodys")
MODEL_NAME = os.path.join(BASE_DIR, "models_base", "dinov3-vitb16")
MODEL_SAVE_DIR = os.path.join(BASE_DIR, "models_trained", "dinov3_geom")

# --- SETTINGS ---
SEED = 42
BATCH_SIZE = 16          # Can be increased to 24 or 32 on 12+ GB VRAM
EPOCHS = 25
PATIENCE = 6
WARMUP_EPOCHS = 2
BACKBONE_LR = 1e-5       # Gentle LR for full DINOv3 backbone
HEAD_LR = 2e-4           # Higher LR for projection heads
WEIGHT_DECAY = 1e-2
EMBED_DIM = 256
DROPOUT = 0.2
VAL_RATIO = 0.10
TEST_RATIO = 0.10
USE_LAB_CLAHE = False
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
        print("Check first 5 pairs:")
        for f, b in pairs[:5]:
            print(f"  {f}  <-->  {b}")

    return pairs


def preprocess_image(path, target_size=224, use_lab_clahe=False):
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
        return self.processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0)

    def __getitem__(self, idx):
        return (
            self._load_one(FACES_DIR, self.face_files[idx]),
            self._load_one(BODY_DIR, self.body_files[idx]),
        )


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
def encode_faces(backbone, head_face, loader):
    backbone.eval()
    head_face.eval()
    zs = []
    for face_px, _ in loader:
        face_px = face_px.to(DEVICE, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
            base = extract_cls_and_patch_features(backbone, face_px)
            zs.append(head_face(base).float())
    return torch.cat(zs, dim=0)


@torch.inference_mode()
def encode_body_gallery(backbone, head_body, processor, body_files, target_size, use_lab_clahe):
    backbone.eval()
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
            base = extract_cls_and_patch_features(backbone, inputs["pixel_values"])
            zs.append(head_body(base).float())
    return torch.cat(zs, dim=0)


def main():
    set_seed()
    if not os.path.isdir(MODEL_NAME):
        raise FileNotFoundError(f"Local model DINOv3 not found: {MODEL_NAME}")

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

    print(f"Device: {DEVICE.upper()} | Full fine-tuning DINOv3...")
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME, local_files_only=True)
    backbone = AutoModel.from_pretrained(MODEL_NAME, local_files_only=True).to(DEVICE)

    for p in backbone.parameters():
        p.requires_grad = True

    size_cfg = getattr(processor, "size", {}) or {}
    target_size = int(size_cfg.get("height") or size_cfg.get("shortest_edge") or 224)
    hidden_size = int(backbone.config.hidden_size)
    feature_dim = hidden_size * 2

    head_face = ProjectionHead(feature_dim, EMBED_DIM, DROPOUT).to(DEVICE)
    head_body = ProjectionHead(feature_dim, EMBED_DIM, DROPOUT).to(DEVICE)
    logit_scale = nn.Parameter(torch.tensor(np.log(1.0 / 0.07), dtype=torch.float32, device=DEVICE))

    def make_loader(ids, augment=False, shuffle=False):
        ds = PairedDataset(
            [face_files[i] for i in ids],
            [body_files[i] for i in ids],
            processor, target_size, USE_LAB_CLAHE, augment=augment
        )
        return DataLoader(
            ds, batch_size=BATCH_SIZE, shuffle=shuffle,
            num_workers=NUM_WORKERS, drop_last=(shuffle and len(ids) >= BATCH_SIZE)
        )

    train_loader = make_loader(train_idx, augment=True, shuffle=True)
    val_loader = make_loader(val_idx, augment=False, shuffle=False)
    test_loader = make_loader(test_idx, augment=False, shuffle=False)

    head_params = list(head_face.parameters()) + list(head_body.parameters()) + [logit_scale]
    backbone_params = list(backbone.parameters())
    all_params = backbone_params + head_params

    optimizer = optim.AdamW(
        [
            {"params": backbone_params, "lr": BACKBONE_LR},
            {"params": head_params, "lr": HEAD_LR},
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

    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    heads_path = os.path.join(MODEL_SAVE_DIR, "projection_heads.pt")

    best_mrr = -1.0
    best_epoch = 0
    patience_cnt = 0
    history = []

    for epoch in range(1, EPOCHS + 1):
        backbone.train()
        head_face.train()
        head_body.train()

        total_loss = 0.0
        steps = 0
        bar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")

        for face_px, body_px in bar:
            face_px = face_px.to(DEVICE, non_blocking=True)
            body_px = body_px.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
                f_base = extract_cls_and_patch_features(backbone, face_px)
                b_base = extract_cls_and_patch_features(backbone, body_px)
                f_z = head_face(f_base)
                b_z = head_body(b_base)

                scale = logit_scale.exp().clamp(max=100.0)
                logits = (f_z @ b_z.T) * scale
                labels = torch.arange(face_px.size(0), device=DEVICE)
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

        val_f_z = encode_faces(backbone, head_face, val_loader)
        gallery_z = encode_body_gallery(backbone, head_body, processor, body_files, target_size, USE_LAB_CLAHE)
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

            backbone.save_pretrained(MODEL_SAVE_DIR)
            processor.save_pretrained(MODEL_SAVE_DIR)
            torch.save(
                {
                    "face_head": head_face.state_dict(),
                    "body_head": head_body.state_dict(),
                    "hidden_size": hidden_size,
                    "feature_dim": feature_dim,
                    "embed_dim": EMBED_DIM,
                    "dropout": DROPOUT,
                    "target_size": target_size,
                    "use_lab_clahe": USE_LAB_CLAHE,
                    "best_epoch": best_epoch,
                    "validation_metrics": metrics,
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

    best_backbone = AutoModel.from_pretrained(MODEL_SAVE_DIR, local_files_only=True).to(DEVICE).eval()
    ckpt = torch.load(heads_path, map_location=DEVICE, weights_only=False)
    head_face.load_state_dict(ckpt["face_head"])
    head_body.load_state_dict(ckpt["body_head"])

    test_f_z = encode_faces(best_backbone, head_face, test_loader)
    gallery_z = encode_body_gallery(best_backbone, head_body, processor, body_files, target_size, USE_LAB_CLAHE)
    test_metrics = retrieval_metrics(test_f_z, gallery_z, test_idx)

    report_path = os.path.join(MODEL_SAVE_DIR, "training_report.json")
    with open(report_path, "w", encoding="utf-8") as fp:
        json.dump(
            {
                "pairs": n,
                "train_count": len(train_idx),
                "val_count": len(val_idx),
                "test_count": len(test_idx),
                "use_lab_clahe": USE_LAB_CLAHE,
                "target_size": target_size,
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
        f"Model and heads saved to: {MODEL_SAVE_DIR}"
    )


if __name__ == "__main__":
    main()
import os
import re
import json

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)

MODELS_TRAINED_DIR = os.path.join(BASE_DIR, "models_trained")
MODELS_CUSTOM_DIR = os.path.join(BASE_DIR, "models_custom")
MODELS_BASE_DIR = os.path.join(BASE_DIR, "models_base")

DEFAULTS = {
    "dino": {
        "trained_sub": "dinov3_geom",
        "base_sub": "dinov3-vitb16",
        "index_official": "body_index_dinov3_v2.npz",
        "index_prefix": "body_index_dinov3_custom_",
        "title": "DINOv3",
    },
    "siglip": {
        "trained_sub": "siglip2_geom",
        "base_sub": "siglip2-base",
        "index_official": "body_index_siglip2_v2.npz",
        "index_prefix": "body_index_siglip2_custom_",
        "title": "SigLIP2",
    },
}


def sanitize_model_name(raw_name, default_name="custom_v1"):
    name = str(raw_name or "").strip()
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f\s]+', "_", name).strip(" ._")
    return name or default_name


def _is_valid_model_dir(path, require_heads=True):
    if not os.path.isdir(path):
        return False
    has_cfg = os.path.isfile(os.path.join(path, "config.json"))
    if not require_heads:
        return has_cfg
    has_heads = os.path.isfile(os.path.join(path, "projection_heads.pt"))
    return has_heads and has_cfg


def _infer_family_from_dir(folder_path):
    heads_path = os.path.join(folder_path, "projection_heads.pt")
    # 1. Folder name hint
    low = os.path.basename(folder_path).lower()
    if "siglip" in low:
        return "siglip"
    if "dino" in low:
        return "dino"
    # 2. config.json model_type hint
    cfg_path = os.path.join(folder_path, "config.json")
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as fp:
                mtype = str(json.load(fp).get("model_type") or "").lower()
            if "siglip" in mtype:
                return "siglip"
            if "dino" in mtype:
                return "dino"
        except Exception:
            pass
    # 3. projection_heads.pt metadata
    if os.path.isfile(heads_path):
        try:
            import torch
            ckpt = torch.load(heads_path, map_location="cpu", weights_only=False)
            mt = str(ckpt.get("model_type") or "").lower()
            if mt in ("dino", "siglip"):
                return mt
        except Exception:
            pass
    return ""


def list_model_variants(model_type, include_base=False, require_heads=True):
    cfg = DEFAULTS[model_type]
    variants = []

    official_dir = os.path.join(MODELS_TRAINED_DIR, cfg["trained_sub"])
    if _is_valid_model_dir(official_dir, require_heads=require_heads):
        variants.append({
            "id": "official",
            "name": f"Official ({cfg['trained_sub']})",
            "path": official_dir,
            "kind": "official",
        })

    if os.path.isdir(MODELS_CUSTOM_DIR):
        for entry in sorted(os.listdir(MODELS_CUSTOM_DIR), key=str.lower):
            full = os.path.join(MODELS_CUSTOM_DIR, entry)
            if not _is_valid_model_dir(full, require_heads=require_heads):
                continue
            fam = _infer_family_from_dir(full)
            if fam == model_type:
                variants.append({
                    "id": f"custom:{entry}",
                    "name": f"Custom: {entry}",
                    "path": full,
                    "kind": "custom",
                })

    if include_base:
        base_dir = os.path.join(MODELS_BASE_DIR, cfg["base_sub"])
        if _is_valid_model_dir(base_dir, require_heads=False):
            variants.append({
                "id": "base",
                "name": f"Base ({cfg['base_sub']})",
                "path": base_dir,
                "kind": "base",
            })

    return variants


def resolve_model_dir(model_type, model_id="official"):
    cfg = DEFAULTS[model_type]
    mid = str(model_id or "official").strip()
    if mid in ("", "official"):
        return os.path.join(MODELS_TRAINED_DIR, cfg["trained_sub"]), "official"
    if mid == "base":
        return os.path.join(MODELS_BASE_DIR, cfg["base_sub"]), "base"
    if mid.startswith("custom:"):
        sub = mid.split(":", 1)[1].strip()
        return os.path.join(MODELS_CUSTOM_DIR, sub), f"custom:{sub}"
    if os.path.isdir(mid):
        return mid, os.path.basename(os.path.normpath(mid))
    # Fallback: treat as custom folder name
    cand = os.path.join(MODELS_CUSTOM_DIR, mid)
    if os.path.isdir(cand):
        return cand, f"custom:{mid}"
    return os.path.join(MODELS_TRAINED_DIR, cfg["trained_sub"]), "official"


def resolve_save_dir(model_type, save_name=""):
    cfg = DEFAULTS[model_type]
    raw = str(save_name or "").strip()
    if raw.lower() == "official":
        return os.path.join(MODELS_TRAINED_DIR, cfg["trained_sub"]), "official"
    if not raw:
        raw = f"{cfg['trained_sub']}_custom"
    safe = sanitize_model_name(raw, default_name=f"{cfg['trained_sub']}_custom")
    return os.path.join(MODELS_CUSTOM_DIR, safe), f"custom:{safe}"


def get_model_index_path(features_dir, model_type, model_id="official"):
    cfg = DEFAULTS[model_type]
    mid = str(model_id or "official").strip()
    if mid in ("", "official"):
        return os.path.join(features_dir, cfg["index_official"])
    safe = sanitize_model_name(mid.replace(":", "_"), default_name="custom")
    return os.path.join(features_dir, f"{cfg['index_prefix']}{safe}.npz")


def get_heads_sig(heads_path):
    return f"{os.path.getmtime(heads_path):.6f}_{os.path.getsize(heads_path)}"


def get_checkpoint_sig(model_dir):
    heads_path = os.path.join(model_dir, "projection_heads.pt")
    parts = [get_heads_sig(heads_path)]
    weights_path = os.path.join(model_dir, "model.safetensors")
    if os.path.isfile(weights_path):
        parts.append(f"{os.path.getmtime(weights_path):.2f}_{os.path.getsize(weights_path)}")
    return "|".join(parts)


def sig_matches(cached_sig, model_dir):
    heads_path = os.path.join(model_dir, "projection_heads.pt")
    if cached_sig == get_checkpoint_sig(model_dir):
        return True
    # Compatibility with existing HF indexes (which stored heads-only signature)
    return cached_sig == get_heads_sig(heads_path)


def format_model_label(model_type, model_id="official"):
    cfg = DEFAULTS[model_type]
    mid = str(model_id or "official").strip()
    if mid in ("", "official"):
        return f"Official ({cfg['trained_sub']})"
    if mid == "base":
        return f"Base ({cfg['base_sub']})"
    if mid.startswith("custom:"):
        return f"Custom: {mid.split(':', 1)[1]}"
    return mid

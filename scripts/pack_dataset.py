import os
import sys

sys.dont_write_bytecode = True

import io
import re
import struct
import shutil
import argparse
from PIL import Image
from tqdm import tqdm

# --- PROJECT PATHS (script resides in scripts/, root one level up) ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
MAIN_BIN_NAME = "bodys.bin"
GALLERY_SEP = "::"


def sanitize_bin_name(raw_name, default_name="bodys_custom.bin"):
    name = str(raw_name or "").strip()
    if not name:
        name = default_name
    name = os.path.basename(name)
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(" .")
    if not name:
        name = default_name
    if not name.lower().endswith(".bin"):
        name = f"{name}.bin"
    return name


def pack_folder(folder_path, output_bin_path):
    """
    Packs all images from a folder into a single binary container.
    Source files remain untouched.
    Format: [4B uint32 count][for each: 2B name_len, name (utf-8), 8B size, 8B offset][raw bytes]
    """
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    files = sorted(
        f for f in os.listdir(folder_path)
        if f.lower().endswith(IMAGE_EXTS)
    )
    if not files:
        raise RuntimeError(f"No images in {folder_path}.")

    metadata = []
    for f in files:
        path = os.path.join(folder_path, f)
        metadata.append((f.encode("utf-8"), os.path.getsize(path), path))

    header_size = 4 + sum(2 + len(n) + 8 + 8 for n, _, _ in metadata)
    current_offset = header_size

    os.makedirs(os.path.dirname(os.path.abspath(output_bin_path)), exist_ok=True)
    with open(output_bin_path, "wb") as out:
        out.write(struct.pack("<I", len(metadata)))
        for name_bytes, size, _ in metadata:
            out.write(struct.pack("<H", len(name_bytes)))
            out.write(name_bytes)
            out.write(struct.pack("<Q", size))
            out.write(struct.pack("<Q", current_offset))
            current_offset += size

        for _, _, path in tqdm(metadata, desc=f"Packing {os.path.basename(output_bin_path)}", unit="img"):
            with open(path, "rb") as src:
                shutil.copyfileobj(src, out, length=1024 * 1024)

    return len(metadata), os.path.getsize(output_bin_path)


def read_container_index(bin_path):
    """Reads only the .bin header and returns {filename: (offset, size)}."""
    index = {}
    with open(bin_path, "rb") as f:
        count = struct.unpack("<I", f.read(4))[0]
        for _ in range(count):
            name_len = struct.unpack("<H", f.read(2))[0]
            name = f.read(name_len).decode("utf-8")
            size = struct.unpack("<Q", f.read(8))[0]
            offset = struct.unpack("<Q", f.read(8))[0]
            index[name] = (offset, size)
    return index


def resolve_image_source(folder_path, bin_path):
    """Returns ('bin', bin_path) if container exists, else ('dir', folder_path)."""
    if bin_path and os.path.isfile(bin_path):
        return "bin", bin_path
    if folder_path and os.path.isdir(folder_path):
        return "dir", folder_path
    return None, None


def list_dataset_bins(dataset_dir):
    """Returns all *.bin files in dataset_dir, with bodys.bin first."""
    if not os.path.isdir(dataset_dir):
        return []
    bins = [
        f for f in os.listdir(dataset_dir)
        if f.lower().endswith(".bin") and os.path.isfile(os.path.join(dataset_dir, f))
    ]
    bins.sort(key=lambda fn: (0 if fn.lower() == MAIN_BIN_NAME else 1, fn.lower()))
    return [os.path.join(dataset_dir, fn) for fn in bins]


def build_gallery_manifest(dataset_dir, fallback_dir=None):
    """
    Loads headers from all *.bin files inside dataset_dir.
    - Main container (bodys.bin) keeps raw filenames as keys for full compatibility with existing HF indexes.
    - Extra *.bin containers use '<bin_name>::<filename>' keys to avoid collisions.
    Returns: (sorted_keys, entry_map, loaded_bins)
      entry_map[key] = (source_type, source_path, raw_filename, offset, size)
    """
    entry_map = {}
    loaded_bins = []
    bin_paths = list_dataset_bins(dataset_dir)

    for bpath in bin_paths:
        bname = os.path.basename(bpath)
        is_main = (bname.lower() == MAIN_BIN_NAME)
        idx = read_container_index(bpath)
        count = 0
        for fname in sorted(idx.keys()):
            if not fname.lower().endswith(IMAGE_EXTS):
                continue
            offset, size = idx[fname]
            key = fname if is_main else f"{bname}{GALLERY_SEP}{fname}"
            entry_map[key] = ("bin", bpath, fname, offset, size)
            count += 1
        loaded_bins.append({
            "name": bname,
            "path": bpath,
            "count": count,
            "size_mb": round(os.path.getsize(bpath) / (1024 * 1024), 1),
            "is_main": is_main,
            "mtime": os.path.getmtime(bpath),
            "bytes": os.path.getsize(bpath),
        })

    if not entry_map and fallback_dir and os.path.isdir(fallback_dir):
        files = sorted(f for f in os.listdir(fallback_dir) if f.lower().endswith(IMAGE_EXTS))
        for fname in files:
            fpath = os.path.join(fallback_dir, fname)
            entry_map[fname] = ("dir", fallback_dir, fname, 0, os.path.getsize(fpath))
        loaded_bins.append({
            "name": "dataset/bodys (folder)",
            "path": fallback_dir,
            "count": len(files),
            "size_mb": 0.0,
            "is_main": True,
            "mtime": 0.0,
            "bytes": len(files),
        })

    return sorted(entry_map.keys()), entry_map, loaded_bins


def list_source_images(source_type, source_path, container_index=None):
    if source_type == "bin":
        idx = container_index if container_index is not None else read_container_index(source_path)
        return sorted(f for f in idx.keys() if f.lower().endswith(IMAGE_EXTS))
    if source_type == "dir":
        return sorted(f for f in os.listdir(source_path) if f.lower().endswith(IMAGE_EXTS))
    return []


def read_bytes_from_gallery(key, entry_map, bin_handles=None):
    src_type, src_path, raw_name, offset, size = entry_map[key]
    if src_type == "dir":
        with open(os.path.join(src_path, raw_name), "rb") as f:
            return f.read()
    if bin_handles is not None:
        fh = bin_handles.get(src_path)
        if fh is None:
            fh = open(src_path, "rb")
            bin_handles[src_path] = fh
        fh.seek(offset)
        return fh.read(size)
    with open(src_path, "rb") as f:
        f.seek(offset)
        return f.read(size)


def close_bin_handles(bin_handles):
    if not bin_handles:
        return
    for fh in bin_handles.values():
        try:
            fh.close()
        except Exception:
            pass
    bin_handles.clear()


def open_pil_from_gallery(key, entry_map, bin_handles=None):
    raw = read_bytes_from_gallery(key, entry_map, bin_handles)
    with Image.open(io.BytesIO(raw)) as im:
        return im.convert("RGB")


def save_original_from_gallery(key, dst_path, entry_map, bin_handles=None):
    raw = read_bytes_from_gallery(key, entry_map, bin_handles)
    with open(dst_path, "wb") as out:
        out.write(raw)


def save_as_jpg_from_gallery(key, dst_path, entry_map, bin_handles=None):
    raw_name = entry_map[key][2]
    ext = os.path.splitext(raw_name)[1].lower()
    if ext in (".jpg", ".jpeg"):
        save_original_from_gallery(key, dst_path, entry_map, bin_handles)
    else:
        img = open_pil_from_gallery(key, entry_map, bin_handles)
        img.save(dst_path, format="JPEG", quality=95)


def open_pil_from_source(source_type, source_path, filename, container_index=None, bin_file_obj=None):
    """Opens an image as RGB PIL.Image from a folder or directly from .bin in memory."""
    if source_type == "dir":
        with Image.open(os.path.join(source_path, filename)) as im:
            return im.convert("RGB")

    offset, size = container_index[filename]
    if bin_file_obj is not None:
        bin_file_obj.seek(offset)
        raw = bin_file_obj.read(size)
    else:
        with open(source_path, "rb") as f:
            f.seek(offset)
            raw = f.read(size)

    with Image.open(io.BytesIO(raw)) as im:
        return im.convert("RGB")


def save_source_original(source_type, source_path, filename, dst_path, container_index=None, bin_file_obj=None):
    """Copies the original file bytes without re-encoding (from folder or .bin)."""
    if source_type == "dir":
        shutil.copy2(os.path.join(source_path, filename), dst_path)
        return

    offset, size = container_index[filename]
    if bin_file_obj is not None:
        bin_file_obj.seek(offset)
        raw = bin_file_obj.read(size)
    else:
        with open(source_path, "rb") as f:
            f.seek(offset)
            raw = f.read(size)

    with open(dst_path, "wb") as out:
        out.write(raw)


def save_source_as_jpg(source_type, source_path, filename, dst_path, container_index=None, bin_file_obj=None):
    """Saves file at dst_path as a valid .jpg."""
    ext = os.path.splitext(filename)[1].lower()
    if ext in (".jpg", ".jpeg"):
        save_source_original(source_type, source_path, filename, dst_path, container_index, bin_file_obj)
    else:
        img = open_pil_from_source(source_type, source_path, filename, container_index, bin_file_obj)
        img.save(dst_path, format="JPEG", quality=95)


def verify_container(bin_path):
    idx = read_container_index(bin_path)
    names = list(idx.keys())
    if not names:
        raise RuntimeError(f"Container is empty: {bin_path}")
    with open(bin_path, "rb") as f:
        for check_name in (names[0], names[-1]):
            img = open_pil_from_source("bin", bin_path, check_name, idx, f)
            if img.width <= 0 or img.height <= 0:
                raise RuntimeError(f"Failed to decode image from container: {check_name}")
    return len(names)


def gallery_signature(loaded_bins):
    """Builds a stable signature across all loaded *.bin files."""
    parts = [f"{b['name']}:{b['count']}:{b['bytes']}:{b['mtime']:.2f}" for b in loaded_bins]
    return "|".join(parts)


def make_safe_output_stem(gallery_key):
    """Converts '<bin>::<file>' into a Windows-safe filename stem."""
    return gallery_key.replace(GALLERY_SEP, "__")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", "-n", default="", help="Output .bin name inside dataset/ (e.g. my_pack or bodys)")
    parser.add_argument("--source", "-s", default=os.path.join(BASE_DIR, "dataset", "bodys"))
    args = parser.parse_args()

    folder_path = args.source
    raw_name = args.name or os.environ.get("PACK_BIN_NAME", "")
    if not raw_name and sys.stdin.isatty():
        raw_name = input("Output .bin name (without .bin, Enter = bodys_custom): ").strip()

    bin_name = sanitize_bin_name(raw_name, default_name="bodys_custom.bin")
    bin_path = os.path.join(BASE_DIR, "dataset", bin_name)

    count, total_bytes = pack_folder(folder_path, bin_path)
    checked = verify_container(bin_path)
    size_mb = total_bytes / (1024 * 1024)

    print(f"\n[OK] Container built and verified: {bin_path}")
    print(f"Packed images: {checked}/{count} ({size_mb:.1f} MB)")
    print("Source files in dataset/bodys and dataset/faces remain untouched.")


if __name__ == "__main__":
    main()

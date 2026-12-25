import os
import sys

sys.dont_write_bytecode = True

import io
import struct
import shutil
from PIL import Image
from tqdm import tqdm

# --- PROJECT PATHS (script resides in scripts/, root one level up) ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")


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


def list_source_images(source_type, source_path, container_index=None):
    if source_type == "bin":
        idx = container_index if container_index is not None else read_container_index(source_path)
        return sorted(f for f in idx.keys() if f.lower().endswith(IMAGE_EXTS))
    if source_type == "dir":
        return sorted(f for f in os.listdir(source_path) if f.lower().endswith(IMAGE_EXTS))
    return []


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


def main():
    folder_path = os.path.join(BASE_DIR, "dataset", "bodys")
    bin_path = os.path.join(BASE_DIR, "dataset", "bodys.bin")

    count, total_bytes = pack_folder(folder_path, bin_path)
    checked = verify_container(bin_path)
    size_mb = total_bytes / (1024 * 1024)

    print(f"\n[OK] Container built and verified: {bin_path}")
    print(f"Packed images: {checked}/{count} ({size_mb:.1f} MB)")
    print("Source files in dataset/bodys and dataset/faces remain untouched.")


if __name__ == "__main__":
    main()
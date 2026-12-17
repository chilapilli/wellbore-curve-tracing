"""Extract selected parts of the full competition zip (Kaggle "Download All", ~104 GB) into data/raw/.
Unpacking everything needs 112 GB, so take only what you need; files already present are skipped.

  python scripts/extract.py --zip data/rogii.zip --images b01,b02,b03,b12      # + all masks, CSVs, tools files
  python scripts/extract.py --zip data/rogii.zip --images b04 --no-masks
  python scripts/extract.py --zip data/rogii.zip --test
"""
import argparse
import os
import shutil
import sys
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from rogii.paths import RAW  # noqa: E402


def wanted(name, a):
    top = name.split("/")[0] if "/" in name else None
    if top is None:                                   # root files: CSVs, manifest, metric, ...
        return not a.no_root
    if top.startswith("train_images_"):
        return top[len("train_images_"):] in a.images
    if top.startswith("train_masks_"):
        return not a.no_masks
    if top.startswith("test_images_"):
        return a.test
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="data/rogii.zip")
    ap.add_argument("--images", default="", help="batches whose images to extract, e.g. b01,b02,b12")
    ap.add_argument("--no-masks", action="store_true", help="skip train masks (default: all masks, 4.3 GB)")
    ap.add_argument("--no-root", action="store_true", help="skip root files (CSVs, manifest; 5 GB)")
    ap.add_argument("--test", action="store_true", help="extract test images (12.9 GB)")
    a = ap.parse_args()
    a.images = set(filter(None, a.images.split(",")))

    z = zipfile.ZipFile(a.zip)
    todo = [i for i in z.infolist() if not i.is_dir() and wanted(i.filename, a)
            and not (os.path.exists(os.path.join(RAW, i.filename)) and os.path.getsize(os.path.join(RAW, i.filename)) == i.file_size)]
    need = sum(i.file_size for i in todo)
    free = shutil.disk_usage(os.path.dirname(os.path.abspath(RAW)) if not os.path.exists(RAW) else RAW).free
    print(f"{len(todo)} files, {need / 1e9:.1f} GB to extract, {free / 1e9:.1f} GB free", flush=True)
    if need > free - 10e9:
        sys.exit("not enough disk space (keeping a 10 GB margin)")
    done = 0
    for k, i in enumerate(todo, 1):
        target = os.path.join(RAW, i.filename)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        tmp = target + ".part"
        with z.open(i) as src, open(tmp, "wb") as dst:   # CRC is checked by zipfile on read
            shutil.copyfileobj(src, dst, 1 << 24)
        os.replace(tmp, target)
        done += i.file_size
        if k % 200 == 0 or k == len(todo):
            print(f"  {k}/{len(todo)} files, {done / 1e9:.1f}/{need / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()

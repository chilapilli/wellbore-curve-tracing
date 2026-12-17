"""Where the data lives. Locally: data/raw (set ROGII_DATA to override). On Kaggle/Colab: point ROGII_DATA at the
mounted competition folder (the one containing train_curves_b12.csv); find() also searches /kaggle/input."""
import os

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.environ.get("ROGII_DATA", os.path.join(ROOT, "data", "raw"))
TOOLS = os.path.join(ROOT, "tools")
COMP = "rogii-2-wellbore-curve-tracing"
SEED = 0


def find(name, roots=None):
    """Path of a competition file/folder: ROGII_DATA first, then /kaggle/input (depth-limited walk)."""
    roots = roots or [RAW, "/kaggle/input"]
    for root in roots:
        if os.path.exists(os.path.join(root, name)):
            return os.path.join(root, name)
        if not os.path.isdir(root):
            continue
        for d, dirs, files in os.walk(root):
            if name in dirs or name in files:
                return os.path.join(d, name)
            if d[len(root):].count(os.sep) > 3:
                dirs[:] = []
    raise FileNotFoundError(name)


def image_path(wid, batch):
    return find(f"train_images_{batch}") + f"/{wid}.tif"


def cleaned_folder(batch):
    """Sub-folder of a cleaned-scan cache (scripts/clean_cache.py) for a training batch (b01) or test folder
    (test_images_01): named like the raw folder, train_images_b01 or test_images_01."""
    return batch if batch.startswith("test") else f"train_images_{batch}"


def cleaned_path(images, wid, batch):
    """A well's scan in the cache `images`: <images>/<train_images_bNN or test_images_0N>/<id>.png if it was cleaned,
    <id>.tif if its mode is not cleaned (clean_cache.py links the raw scan there: only bilevel scans are cleaned).
    Older caches hold <images>/<id>.png (no sub-folders): that is used if it is there."""
    path = f"{images}/{cleaned_folder(batch)}/{wid}.png"
    if os.path.exists(path):
        return path
    if os.path.exists(path[:-4] + ".tif"):
        return path[:-4] + ".tif"
    flat = f"{images}/{wid}.png"
    return flat if os.path.exists(flat) else path


def mask_path(wid, batch):
    return find(f"train_masks_{batch}") + f"/{wid}.png"


def read_curves(batch):
    return pd.read_csv(find(f"train_curves_{batch}.csv"), dtype={"id": str})


def val_ids(n=60):
    """The validation sample of b12 used by the host baseline (pandas .sample with random_state=0)."""
    v = read_curves("b12")
    return list(v.sample(min(n, len(v)), random_state=SEED)["id"]) if n else list(v["id"])

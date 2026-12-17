"""Image / submission I/O."""
import json
import os
import zipfile

import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # the scans are huge


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))


def load_mask(path):
    return np.asarray(Image.open(path)) > 0


def prob_file(folder, wid):
    """A well's cached probability map: <folder>/<id>.npy, or <id>.npz (compressed, key "p", as the viewer and
    pipeline/unet/predict.py write them). None if neither exists."""
    for ext in (".npy", ".npz"):
        path = f"{folder}/{wid}{ext}"
        if os.path.exists(path):
            return path
    return None


def load_prob(path, mmap=False):
    """(H, W) uint8 map from a .npy or .npz (key "p") file."""
    if path.endswith(".npz"):
        with np.load(path) as z:
            return z["p"]
    return np.load(path, mmap_mode="r" if mmap else None)


def dumps(curves):
    return json.dumps(curves, separators=(",", ":"))


def write_submission(rows, ids, path="submission.csv.zip"):
    """rows: dict id -> JSON string. Every id of `ids` is written; missing ones as []."""
    out = pd.DataFrame({"id": list(ids), "curves": [rows.get(i, "[]") for i in ids]})
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("submission.csv", out.to_csv(index=False))
    return out

"""Build the per-well label cache (outputs/unet/labels/<batch>/<id>.npz) from the curve CSVs, once per batch.

  python -m pipeline.unet.labels b01 b12        # about 20-30 s a batch; wells already cached are skipped
"""
import sys
import time

from . import data as D
from . import targets as T
from rogii.paths import read_curves

if __name__ == "__main__":
    for b in sys.argv[1:] or ["b01", "b12"]:
        t = time.time()
        print(b, T.build_cache(b, D.LABELS, read_curves), "wells written", f"{time.time() - t:.0f} s", flush=True)

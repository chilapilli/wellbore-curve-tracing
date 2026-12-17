# Getting the data and looking at it

The data is **not in this repo**: the licence forbids redistributing it, and it is too big for GitHub. Everything goes
to `data/raw/`, which git ignores. For what the files contain, see [DATA_FORMAT.md](DATA_FORMAT.md).

## Getting the data

**Everything (recommended):** on the competition's Data tab, click *Download All* (~104 GB zip). Move it to
`data/rogii.zip`, then extract only what you need. Unpacking everything takes 112 GB; files already there are skipped.

```bash
python scripts/extract.py --zip data/rogii.zip --images b01,b02,b03,b12   # those training images + all masks, CSVs, tools files
python scripts/extract.py --zip data/rogii.zip --images b04 --no-masks    # one more batch of images
python scripts/extract.py --zip data/rogii.zip --test                     # the 1,000 test images (12.9 GB)
```

**A few wells only:** fetch them from the Kaggle API (needs a token in `$KAGGLE_API_TOKEN` or
`~/.kaggle/access_token`; daily quota of a few GB).

```bash
python scripts/download.py --batch b12 --n 60   # the 60 validation wells of b12
python scripts/download.py --test               # all test images
```

Sizes in the zip: each training image batch is 5–9 GB, the masks are about 0.4 GB per batch, the curve CSVs about
0.4 GB each, and the test images 6.8 + 6.1 GB.

## Getting the trained model

The trained weights are **not in git** either (`checkpoints/` is ignored). Train the baseline with
[stage 0](stages/0-baseline.md) to get `baseline_b01_132w.pt` and `baseline_b01_132w.json` (6 MB) in `checkpoints/`,
and the final U-Net with [stage 3](stages/3-unet.md) (`unet3_r18_v2.pt`). You need them to run the
model (`scripts/validate.py --weights`, `python -m viewer setup`); you don't need them just to view versions someone
has already built.

## Looking at a well

The `.tif` scans are binary image files and very tall (up to ~115,000 px). Opening one in a text editor shows random
symbols, whatever the encoding, and most image viewers struggle. Save a slice as PNG instead:

```bash
python scripts/show_well.py                      # first well of b12: summary + picture
python scripts/show_well.py --id f0380104 --batch b12 --y0 0 --rows 3000
```

It prints the well's curves and zone and saves `outputs/show/<id>_<y0>.png`: the scan, the zone rectangles, each
labelled curve in its own colour, and the mask.

To see the mask pixel by pixel, with its values printed:

```bash
python scripts/show_mask.py                      # finds a spot in b12 where curves run close together
python scripts/show_mask.py --id f08db1c4 --batch b12 --y0 62532 --x0 1112
```

The colours in these pictures are added for display; the mask file only holds the numbers.

For a test well (no labels), save a slice of the scan directly:

```bash
.venv/bin/python -c "
from PIL import Image; Image.MAX_IMAGE_PIXELS = None
i, y0, rows = '003bf3a0', 0, 3000
im = Image.open(f'data/raw/test_images_01/{i}.tif').convert('RGB')
im.crop((0, y0, im.width, min(im.height, y0 + rows))).save(f'outputs/show/test_{i}_{y0}.png')"
```

Use `test_images_02` for ids in the second half.

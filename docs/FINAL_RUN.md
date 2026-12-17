# The final submission: all 1,000 test wells

[← Architecture](ARCHITECTURE.md) · [Stage 6](stages/6-submission.md) · [Upload log](submission-log.md)

Decoding one test well (download the scan, run the U-Net, run the path finder) takes about 4 minutes on an
Apple-silicon laptop, so the whole test set is about 60–70 machine-hours. `scripts/final_run.py` shares that work
between several machines with nothing but git, and guarantees they all run the same code.

## How it works

```text
configs/final_run/units.csv     the 1,000 test wells cut into units of about the same amount of work (~2 h each)
configs/final_run/frozen.json   a hash of every file that affects the output, plus the weights
configs/final_run/claims/       one file per claimed unit, committed and pushed: who runs it, and its state
```

* **Units of equal work.** Wells are grouped by their estimated decode time (from the scan's size), so a unit takes
  about 2 hours whichever wells it holds. The largest scans are only given to machines with at least 16 GB of RAM.
* **Claims through git.** A machine claims the next free unit by committing a claim file and pushing it. If the push
  is refused, someone else claimed first: it pulls and tries the next unit. No server or queue is needed.
* **Frozen code.** Before every unit, `check` compares the decoder, the U-Net code, the preprocessing and the weights
  with `frozen.json`, and refuses to run if any of them differs. Curves decoded with different code would not be
  comparable.
* **Resumable.** Each well is saved as it finishes, so stopping loses nothing. Unfinished units can be resumed or
  released for another machine.
* **Merge and fill.** Each machine packs its decoded wells into a small zip (about 0.5 MB a well). `merge` collects
  the zips into one submission, and `fill` decodes any wells still missing on a machine that has every test scan.

## Run it

Once per machine: set up the environment ([Setup for every stage](stages/README.md#setup-for-every-stage)), put the
trained `unet3_r18_v2.pt` in `checkpoints/`, and save a Kaggle API token in `~/.kaggle/access_token`
([GETTING_DATA.md](GETTING_DATA.md)). Then:

```bash
python scripts/final_run.py check            # must print "Ready: ..."; also writes the decoder's gap statistics
python scripts/final_run.py go --units 3     # claim 3 units, run them, pack outputs/final_run/send/final_<name>_<date>.zip
python scripts/final_run.py status           # who has which unit
python scripts/final_run.py run              # resume your claimed, unfinished units
python scripts/final_run.py release U07 U08  # give units back
python scripts/final_run.py pack             # zip what this machine has decoded
```

To collect the results and write the submission:

```bash
python scripts/final_run.py merge path/to/final_*.zip   # writes outputs/final_run/submission.csv.zip and checks it
python scripts/final_run.py fill                       # decode every well still missing
```

A submission with $K$ of the 1,000 wells decoded scores about $\bar{s} \cdot K / 1000$ (missing wells score 0), so a
partial upload is a progress check, not a result: see [submission-log.md](submission-log.md).

## If something goes wrong

| Message | What to do |
|---|---|
| `Not ready: ... differs from the frozen code` | Undo the change to that file (`git checkout -- <file>`) |
| `Not ready: no Kaggle token` | Save the token as in [GETTING_DATA.md](GETTING_DATA.md) |
| `local changes to tracked files` | `git stash`, then run again |
| A unit ends `partial` with wells "not decoded" | Nothing to do: `fill` decodes them at the end |
| Every well fails to download | Check the token and that the competition rules are accepted on that account |
| `could not push the claim` | Check the network and push access to the repo, then run again |

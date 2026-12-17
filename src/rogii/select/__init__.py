"""Stage 5: choose which of stage 4's candidate curves to submit. See docs/stages/5-choose-curves.md.

features.py  one row of numbers per candidate
labels.py    keep / drop for training, by the metric's own matching
train_ranker.py  LightGBM: cross-validated by well, and the final model
choose.py    the rules, then greedy selection by keep score
"""

"""Stage 5 model: LightGBM keep score for each candidate. See docs/stages/5-choose-curves.md, "Model".

Cross-validation is by WELL: every candidate of a well is in one fold, so a well's scores come from a model that never
saw it (candidates of one well share its scan, its curves and each other). Early stopping uses a slice of the
training wells, never the fold being scored: on b12 the scored fold is also the validation set, and stopping on it
would leak.

LightGBM is imported only to train; predicting uses `Forest`, which reads the saved trees with NumPy.
"""
import hashlib
import json

import numpy as np
import pandas as pd

PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=255, min_data_in_leaf=20, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=0, num_threads=4)
ROUNDS, PATIENCE = 2000, 100


def folds_of(ids, modes, k=5):
    """Fold (0..k-1) per well id, stratified by scan mode and otherwise fixed by a hash of the id."""
    df = pd.DataFrame({"id": ids, "mode": [modes.get(i, "?") for i in ids]})
    df["h"] = [hashlib.md5(i.encode()).hexdigest() for i in ids]
    df = df.sort_values(["mode", "h"]).reset_index(drop=True)
    df["fold"] = np.arange(len(df)) % k
    return dict(zip(df.id, df.fold))


def train(X, y, Xv=None, yv=None, params=None, rounds=None):
    """A booster; with (Xv, yv) it stops early on them, else it runs `rounds` rounds."""
    import lightgbm as lgb                             # here, not at the top: see Forest
    p = {**PARAMS, **(params or {})}
    d = lgb.Dataset(X, y, free_raw_data=False)
    if Xv is None:
        return lgb.train(p, d, num_boost_round=rounds or ROUNDS)
    dv = lgb.Dataset(Xv, yv, reference=d)
    return lgb.train(p, d, num_boost_round=ROUNDS, valid_sets=[dv],
                     callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])


def cross_val(df, feats, folds, params=None):
    """Out-of-fold keep scores for every row of df (columns: id, label, and feats), and the best round of each fold.
    Rows without a label are scored but never trained on."""
    oof = np.full(len(df), np.nan)
    best = []
    k = max(folds.values()) + 1
    fold = df.id.map(folds).to_numpy()
    lab = df.label.notna().to_numpy()
    for f in range(k):
        tr_ids = sorted({i for i, v in folds.items() if v != f})
        stop = set(tr_ids[::k])                        # a slice of the training wells for early stopping
        is_tr = (fold != f) & lab & ~df.id.isin(stop).to_numpy()
        is_st = (fold != f) & lab & df.id.isin(stop).to_numpy()
        b = train(df.loc[is_tr, feats], df.label[is_tr], df.loc[is_st, feats], df.label[is_st], params)
        best.append(b.best_iteration or ROUNDS)
        te = fold == f
        oof[te] = b.predict(df.loc[te, feats], num_iteration=b.best_iteration)
    return oof, best


def auc(y, s):
    """Area under the ROC curve (ties counted half)."""
    y, s = np.asarray(y, bool), np.asarray(s, float)
    r = pd.Series(s).rank().to_numpy()
    npos, nneg = y.sum(), (~y).sum()
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg)) if npos and nneg else np.nan


class Forest:
    """A trained binary LightGBM model evaluated in NumPy from its JSON dump (`Booster.dump_model()`), so predicting
    needs no LightGBM. LightGBM and torch each bring their own libomp, and on macOS a process that loads both aborts
    (OMP Error #15) -- and stage 6 runs the U-Net and the selection in one process. Numeric splits only (the
    features have no categoricals); missing values as LightGBM treats them: with missing_type None a NaN is read as
    0, with Zero or NaN the missing value goes the default way."""

    def __init__(self, dump):
        if dump.get("objective", "").split()[0] != "binary" or dump.get("num_tree_per_iteration", 1) != 1:
            raise ValueError("Forest evaluates single-output binary models only")
        self.trees = []
        for t in dump["tree_info"]:
            nodes, leaves = [], []
            self._flatten(t["tree_structure"], nodes, leaves)
            self.trees.append(tuple(np.asarray(v) for v in zip(*nodes)) if nodes else None)
            self.trees[-1] = (self.trees[-1], np.asarray(leaves, np.float64))
        sig = dump["objective"].split("sigmoid:")
        self.sigmoid = float(sig[1].split()[0]) if len(sig) > 1 else 1.0

    def _flatten(self, n, nodes, leaves):
        """Node i: (feature, threshold, left, right, default_left, missing); a child < 0 is leaf ~child."""
        if "leaf_value" in n:
            leaves.append(n["leaf_value"])
            return ~(len(leaves) - 1)
        if n.get("decision_type", "<=") != "<=":
            raise ValueError("Forest evaluates numeric (<=) splits only")
        i = len(nodes)
        nodes.append(None)
        left = self._flatten(n["left_child"], nodes, leaves)
        right = self._flatten(n["right_child"], nodes, leaves)
        nodes[i] = (n["split_feature"], n["threshold"], left, right, n["default_left"],
                    {"None": 0, "Zero": 1, "NaN": 2}[n["missing_type"]])
        return i

    def raw(self, X):
        X = np.asarray(X, np.float64)
        out = np.zeros(len(X))
        rows = np.arange(len(X))
        for (nodes, leaves) in self.trees:
            if nodes is None:                          # a single-leaf tree
                out += leaves[0]
                continue
            feat, thr, left, right, dleft, miss = nodes
            at = np.zeros(len(X), np.int64)            # node index; ~leaf once at a leaf
            live = np.ones(len(X), bool)
            while live.any():
                r, k = rows[live], at[live]
                v = X[r, feat[k]]
                nan = np.isnan(v)
                v = np.where(nan & (miss[k] != 2), 0.0, v)
                is_missing = ((miss[k] == 1) & (np.abs(v) <= 1e-35)) | ((miss[k] == 2) & nan)
                go_left = np.where(is_missing, dleft[k], v <= thr[k])
                at[r] = np.where(go_left, left[k], right[k])
                live[r] = at[r] >= 0
            out += leaves[~at]
        return out

    def predict(self, X):
        return 1 / (1 + np.exp(-self.sigmoid * self.raw(X)))


def save(booster, path, thr, feats, extra=None):
    """The model to <path> (LightGBM text), <path>.trees.json (its JSON dump, which `load` reads) and <path>.json:
    threshold, feature order and notes."""
    booster.save_model(path)
    json.dump(booster.dump_model(), open(f"{path}.trees.json", "w"))
    json.dump({"threshold": thr, "features": feats, **(extra or {})}, open(f"{path}.json", "w"), indent=1)


def load(path):
    """(model, threshold, features) of a saved model; model.predict gives keep scores without LightGBM."""
    meta = json.load(open(f"{path}.json"))
    return Forest(json.load(open(f"{path}.trees.json"))), meta["threshold"], meta["features"]

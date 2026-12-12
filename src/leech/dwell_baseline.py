"""Read-median-dwell logistic baseline (issue #396).

If charged and uncharged libraries translocate at different speeds, a
classifier can score well on dwell without learning anything about the
charged tRNA. The honest floor for "dwell works" is therefore a model whose
only input is the read's own median dwell: a feature arm has to beat this on
the same run-held-out split to claim it learned more than speed.

The read median is recovered from the corpus itself. ``dwell_rel`` is
``dwell / (read_median + 1e-6)`` per base, so ``dwell / dwell_rel`` at any base
with ``dwell > 0`` is the read median. That needs a corpus prepared with both
``dwell`` and ``dwell_rel`` (``--feature-channels all`` has both). When
``dwell_rel`` is absent the fallback is the median over the chunk's own
dwell window -- a noisier proxy, reported as such.

numpy + scikit-learn only; no torch.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from leech.constants import corpus_recorded_feature_channels

_EPS = 1e-6


def read_median_dwell(features: np.ndarray, names: list[str]) -> tuple[np.ndarray, str]:
    """Per-chunk read-median dwell from a ``(N, F, W)`` feature array.

    Returns ``(values, source)`` where source is ``"dwell_rel"`` (exact read
    median) or ``"chunk_window"`` (median of the chunk's own dwell window).
    """
    if "dwell" not in names:
        raise ValueError(f"corpus has no 'dwell' channel (channels: {names})")
    dwell = features[:, names.index("dwell"), :].astype(np.float64)
    if "dwell_rel" in names:
        rel = features[:, names.index("dwell_rel"), :].astype(np.float64)
        ok = (dwell > 0) & (rel > 0)
        ratio = np.where(ok, dwell / np.where(ok, rel, 1.0) - _EPS, np.nan)
        # Every valid base of a read gives the same value; the median is
        # robust to padded zeros at chunk edges.
        out = np.nanmedian(np.where(np.isfinite(ratio), ratio, np.nan), axis=1)
        return np.nan_to_num(out, nan=0.0), "dwell_rel"
    masked = np.where(dwell > 0, dwell, np.nan)
    return np.nan_to_num(np.nanmedian(masked, axis=1), nan=0.0), "chunk_window"


def _load(path: Path) -> tuple[np.ndarray, np.ndarray, str]:
    from leech.chunking import load_chunks

    chunks = load_chunks(path)
    names = corpus_recorded_feature_channels(path)
    feats = np.stack([np.asarray(c["features"]) for c in chunks])
    x, source = read_median_dwell(feats, names)
    y = np.array([int(c["label"]) for c in chunks])
    return np.log(x + 1.0), y, source


def run_baseline(train_path: Path, test_path: Path) -> dict:
    """Fit logistic regression on log read-median dwell; AUROC on ``test_path``.

    Pass the merge's run-held-out train/test files so the number answers "can
    speed alone separate the classes in a run the model never saw".
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    x_tr, y_tr, src_tr = _load(Path(train_path))
    x_te, y_te, src_te = _load(Path(test_path))
    if len(set(y_tr)) < 2 or len(set(y_te)) < 2:
        raise ValueError("baseline needs both classes in train and test")
    clf = LogisticRegression().fit(x_tr.reshape(-1, 1), y_tr)
    score = clf.predict_proba(x_te.reshape(-1, 1))[:, 1]
    return {
        "model": "logistic_regression_on_log_read_median_dwell",
        "auroc": float(roc_auc_score(y_te, score)),
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "median_source": src_tr if src_tr == src_te else f"{src_tr}/{src_te}",
        "coef": float(clf.coef_[0, 0]),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train-data", required=True, type=Path)
    ap.add_argument("--test-data", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args(argv)
    result = run_baseline(args.train_data, args.test_data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

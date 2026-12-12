"""Read-median dwell baseline (issue #396)."""

import numpy as np

from leech.dwell_baseline import read_median_dwell


def test_recovers_read_median_from_dwell_rel():
    rng = np.random.default_rng(0)
    medians = np.array([6.0, 9.0, 12.0])
    dwell = rng.integers(1, 30, size=(3, 4, 11)).astype(np.float32)
    dwell[:, :, 0] = 0  # padded edge
    rel = np.where(dwell > 0, dwell / (medians[:, None, None] + 1e-6), 0).astype(np.float32)
    feats = np.concatenate([dwell[:, :1], rel[:, :1]], axis=1)
    out, src = read_median_dwell(feats, ["dwell", "dwell_rel"])
    assert src == "dwell_rel"
    np.testing.assert_allclose(out, medians, rtol=1e-4)


def test_falls_back_to_chunk_window_without_dwell_rel():
    feats = np.array([[[0, 2, 4, 6]]], dtype=np.float32)
    out, src = read_median_dwell(feats, ["dwell"])
    assert src == "chunk_window"
    assert out[0] == 4.0

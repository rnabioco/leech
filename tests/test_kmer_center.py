"""The k-mer center index is resolved once, in Python (issue #514, S6).

Both backends are handed the same non-negative integer, so "default" has one
meaning; a level table that is not a full table is refused; the label-divergence
lookahead follows the center rather than assuming the midpoint.
"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import LEVELS_FILE
from test_backend_parity import _assert_npz_parity, _config, _run_both_backends

from leech.data import get_kmer_table
from leech.leakage import refiner_lookahead
from leech.signal_refine import SigMapRefiner, resolve_center_idx, validate_full_table


@pytest.fixture(scope="module")
def _rust_available():
    pytest.importorskip("leech_core")
    from leech._rust_accel import HAS_RUST, _rs_extract_training_chunks

    if not HAS_RUST or _rs_extract_training_chunks is None:
        pytest.skip("leech_core Rust acceleration not available")


# --- resolution -----------------------------------------------------------


@pytest.mark.parametrize(
    ("kmer_len", "given", "expected"),
    [(9, None, 4), (9, -1, 4), (9, 6, 6), (9, 0, 0), (9, 8, 8), (5, None, 2)],
)
def test_resolve_center_idx(kmer_len, given, expected):
    assert resolve_center_idx(kmer_len, given) == expected


def test_out_of_range_center_raises():
    with pytest.raises(ValueError, match="outside a 9-mer"):
        resolve_center_idx(9, 9)


def test_refiner_resolves_to_a_non_negative_integer():
    for given in (None, -1):
        r = SigMapRefiner.from_table(get_kmer_table(), scale_iters=-1, center_idx=given)
        assert r.center_idx == 4
    assert SigMapRefiner.from_table(LEVELS_FILE, center_idx=6).center_idx == 6
    assert SigMapRefiner(kmer_to_level={}, kmer_len=9).center_idx == 4


def test_rna004_default_stays_at_the_midpoint():
    """D4: no behaviour change for rna004 until the dominant-base work lands."""
    assert SigMapRefiner.from_table(get_kmer_table()).center_idx == 4


# --- full-table check -----------------------------------------------------


def test_a_partial_table_raises(tmp_path):
    full = LEVELS_FILE.read_text().splitlines()
    partial = tmp_path / "partial.txt"
    partial.write_text("\n".join(full[:1000]) + "\n")
    with pytest.raises(ValueError, match=r"a full table has 262144"):
        SigMapRefiner.from_table(partial)
    with pytest.raises(ValueError, match="4\\*\\*"):
        validate_full_table({"AAA": 0.0}, 3)
    validate_full_table({a + b: 0.0 for a in "ACGT" for b in "ACGT"}, 2)


# --- lookahead follows the center ----------------------------------------


@pytest.mark.parametrize(
    ("center", "expected"), [(None, 4), (-1, 4), (4, 4), (6, 2), (8, 0), (0, 8)]
)
def test_lookahead_follows_the_center(center, expected):
    assert refiner_lookahead(9, center) == expected


def test_reach_uses_the_declared_lookahead():
    """At center 6 the lookahead is 2, so the residual and the level channels
    reach two bases less far than under the midpoint's 4."""
    from leech.leakage import compute_reach

    mid = compute_reach(lookahead=refiner_lookahead(9, 4))
    at6 = compute_reach(lookahead=refiner_lookahead(9, 6))
    assert mid["signal_residual"] - at6["signal_residual"] == 2
    assert mid["kmer_features"] - at6["kmer_features"] == 2
    assert mid["signal"] == at6["signal"]


# --- both backends, at a center that is not the midpoint -------------------


def _config_at(center: int):
    cfg = _config(refine=True, scale_iters=2)
    r = SigMapRefiner.from_table(LEVELS_FILE, scale_iters=2, center_idx=center)
    cfg.signal.signal_refiner = r
    cfg.signal.refine_kmer_center_idx = r.center_idx
    return cfg


def test_backend_parity_at_a_non_midpoint_center(_rust_available, tmp_path):
    py6, rs6 = _run_both_backends(_config_at(6), tmp_path)
    _assert_npz_parity(py6, rs6)


def test_the_center_actually_moves_the_corpus(_rust_available, tmp_path):
    """Guard against the parity test above passing vacuously because the
    center never reaches either backend."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    py4, rs4 = _run_both_backends(_config_at(4), tmp_path / "a")
    py6, rs6 = _run_both_backends(_config_at(6), tmp_path / "b")
    for a, b in ((py4, py6), (rs4, rs6)):
        assert not np.allclose(a["features_flat"], b["features_flat"], atol=1e-3)


def test_cli_exposes_the_option():
    from leech.cli import cli

    params = {p.name for p in cli.commands["data"].commands["prepare"].params}
    assert "kmer_center_idx" in params

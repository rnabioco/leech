"""
Tests for feature extraction module.
"""

import numpy as np
import pytest

from leech.features import (
    MoveTable,
    compute_dwell_features,
    compute_dwell_times,
    compute_signal_levels,
    normalize_read_signal,
)


def test_move_table_basic():
    """Test basic MoveTable functionality."""
    stride = 5
    moves = np.array([1, 1, 0, 1, 0, 0, 0, 1], dtype=np.int8)

    mt = MoveTable(stride=stride, moves=moves, read_id="test_read", num_samples=1000, trim_offset=0)

    assert mt.num_bases == 4  # Four 1s in the move array
    assert mt.stride == 5


def test_seq_to_sig_map():
    """Test conversion of move table to sequence-to-signal mapping.

    Follows Remora convention: move=1 at position i means a new base
    starts at signal index i * stride. The last entry is num_samples.
    """
    stride = 5
    moves = np.array([1, 1, 0, 1, 0, 0, 0, 1], dtype=np.int8)

    mt = MoveTable(stride=stride, moves=moves, read_id="test_read", num_samples=40, trim_offset=0)

    seq_to_sig = mt.to_seq_to_sig_map()

    # move_positions = [0, 1, 3, 7]
    # Base 0 starts at 0*5=0, Base 1 at 1*5=5, Base 2 at 3*5=15, Base 3 at 7*5=35
    # Last entry = num_samples = 40
    expected = np.array([0, 5, 15, 35, 40])
    np.testing.assert_array_equal(seq_to_sig, expected)


def test_compute_dwell_times():
    """Test dwell time computation."""
    stride = 5
    moves = np.array([1, 1, 0, 1, 0, 0, 0, 1], dtype=np.int8)

    mt = MoveTable(stride=stride, moves=moves, read_id="test_read", num_samples=40, trim_offset=0)

    dwells = compute_dwell_times(mt)

    # move_positions = [0, 1, 3, 7], boundaries = [0, 5, 15, 35, 40]
    # Base 0: [0,5) → 5, Base 1: [5,15) → 10, Base 2: [15,35) → 20, Base 3: [35,40) → 5
    expected = np.array([5, 10, 20, 5])
    np.testing.assert_array_equal(dwells, expected)


def test_normalize_read_signal_median_mad():
    """Test median-MAD normalization."""
    # Create signal with known statistics
    signal = np.array([100, 102, 98, 105, 95, 101, 99, 103, 97], dtype=np.float32)

    norm_signal, params = normalize_read_signal(signal, method="median_mad")

    # Check that normalization parameters are computed
    assert "median" in params
    assert "mad" in params

    # Normalized signal should have median ~0
    assert abs(np.median(norm_signal)) < 0.1


def test_normalize_read_signal_zscore():
    """Test z-score normalization."""
    signal = np.array([100, 102, 98, 105, 95, 101, 99, 103, 97], dtype=np.float32)

    norm_signal, params = normalize_read_signal(signal, method="zscore")

    # Check parameters
    assert "mean" in params
    assert "std" in params

    # Normalized signal should have mean ~0 and std ~1
    assert abs(np.mean(norm_signal)) < 1e-6
    assert abs(np.std(norm_signal) - 1.0) < 1e-6


def test_compute_signal_levels():
    """Test per-base signal level computation."""
    # Create synthetic signal
    signal = np.array([1.0, 1.1, 0.9, 2.0, 2.1, 1.9, 3.0, 3.1, 2.9], dtype=np.float32)
    seq_to_sig = np.array([0, 3, 6, 9])  # 3 bases

    levels_mean = compute_signal_levels(signal, seq_to_sig, stat="mean")

    # Expected means: [1.0, 2.0, 3.0]
    expected = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    np.testing.assert_array_almost_equal(levels_mean, expected, decimal=1)


def test_compute_dwell_features():
    """Test dwell feature extraction."""
    dwells = np.array([5, 10, 8, 12, 6, 9], dtype=np.float32)

    features = compute_dwell_features(dwells, window=3)

    # Check that all expected features are present
    assert "dwell" in features
    assert "dwell_log" in features
    assert "dwell_mean" in features
    assert "dwell_std" in features
    assert "dwell_ratio" in features

    # Check shapes
    assert len(features["dwell"]) == len(dwells)
    assert len(features["dwell_log"]) == len(dwells)
    assert len(features["dwell_mean"]) == len(dwells)

    # Check that log transform is correct
    np.testing.assert_array_almost_equal(features["dwell_log"], np.log(dwells + 1e-6), decimal=5)


def test_dwell_rel_is_dwell_over_read_median():
    """`dwell_rel` (issue #396) divides by the whole read's median dwell, using
    numpy's even-length convention, and is invariant to a uniform speed change."""
    dwells = np.array([5, 10, 8, 12, 6, 9], dtype=np.int64)
    feats = compute_dwell_features(dwells, window=3)
    assert feats["dwell_rel"].dtype == np.float32
    np.testing.assert_allclose(feats["dwell_rel"], dwells / (8.5 + 1e-6), rtol=1e-6)
    slow = compute_dwell_features(dwells * 2, window=3)
    np.testing.assert_allclose(slow["dwell_rel"], feats["dwell_rel"], rtol=1e-5)


def test_compute_signal_features():
    """Test comprehensive signal feature extraction."""
    from leech.features import compute_signal_features

    # Create signal with known statistics per base
    signal = np.concatenate(
        [
            np.array([1.0, 1.0, 1.0]),  # Base 0: constant
            np.array([2.0, 3.0, 4.0]),  # Base 1: varying
            np.array([0.5, 0.5, 0.5]),  # Base 2: constant
        ]
    )
    seq_to_sig = np.array([0, 3, 6, 9])

    features = compute_signal_features(signal, seq_to_sig)

    # Check features
    assert "level_mean" in features
    assert "level_median" in features
    assert "level_std" in features
    assert "level_range" in features

    # Base 0 should have mean ~1.0, std ~0
    assert abs(features["level_mean"][0] - 1.0) < 1e-5
    assert features["level_std"][0] < 1e-5

    # Base 1 should have mean ~3.0, std > 0
    assert abs(features["level_mean"][1] - 3.0) < 1e-5
    assert features["level_std"][1] > 0.5


class TestSkewKurtosis:
    """`level_skew`/`level_kurtosis` (escapepod-rs#396, rnabioco/leech#358):
    population skewness / Fisher excess kurtosis, `scipy.stats.skew`/
    `kurtosis` at their defaults. Always computed by `compute_signal_features`
    regardless of whether a run's `--feature-channels` list actually selects
    them (they are not in the default list).
    """

    @pytest.fixture
    def no_rust(self, monkeypatch):
        """Force the pure-Python fallback (what `pip install leech` runs)."""
        import leech.features as features_mod

        monkeypatch.setattr(features_mod, "HAS_RUST", False)

    def test_always_present(self, no_rust):
        from leech.features import compute_signal_features

        signal = np.array([1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 100.0], dtype=np.float32)
        seq_to_sig = np.array([0, 3, 7], dtype=np.int64)
        feats = compute_signal_features(signal, seq_to_sig)
        assert "level_skew" in feats
        assert "level_kurtosis" in feats
        # A long right tail on base 1 reads a positive skew.
        assert feats["level_skew"][1] > 0

    def test_degenerate_span_is_zero_not_nan(self, no_rust):
        """A constant span, or a single-sample one, reads 0.0 -- the same
        clamp `level_std` already has -- not scipy's `NaN`.
        """
        from leech.features import compute_signal_features

        signal = np.array([5.0, 5.0, 5.0, 7.0], dtype=np.float32)
        seq_to_sig = np.array([0, 3, 4], dtype=np.int64)  # base0: constant, base1: single sample
        feats = compute_signal_features(signal, seq_to_sig)
        assert feats["level_skew"][0] == 0.0
        assert feats["level_kurtosis"][0] == 0.0
        assert feats["level_skew"][1] == 0.0
        assert feats["level_kurtosis"][1] == 0.0

    def test_nan_in_span_propagates(self, no_rust):
        from leech.features import compute_signal_features

        signal = np.array([1.0, np.nan, 3.0], dtype=np.float32)
        seq_to_sig = np.array([0, 3], dtype=np.int64)
        feats = compute_signal_features(signal, seq_to_sig)
        assert np.isnan(feats["level_skew"][0])
        assert np.isnan(feats["level_kurtosis"][0])

    def test_matches_scipy(self, no_rust):
        scipy_stats = pytest.importorskip("scipy.stats")
        from leech.features import compute_signal_features

        rng = np.random.default_rng(5)
        base0 = rng.standard_normal(37).astype(np.float32)
        base1 = np.array([1.0, 1.0, 1.0, 50.0], dtype=np.float32)
        signal = np.concatenate([base0, base1])
        seq_to_sig = np.array([0, len(base0), len(signal)], dtype=np.int64)

        feats = compute_signal_features(signal, seq_to_sig)
        expected_skew = [
            scipy_stats.skew(base0.astype(np.float64)),
            scipy_stats.skew(base1.astype(np.float64)),
        ]
        expected_kurtosis = [
            scipy_stats.kurtosis(base0.astype(np.float64)),
            scipy_stats.kurtosis(base1.astype(np.float64)),
        ]
        np.testing.assert_allclose(feats["level_skew"], expected_skew, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(feats["level_kurtosis"], expected_kurtosis, rtol=1e-5, atol=1e-6)

    def test_rust_and_python_agree(self, monkeypatch):
        from leech.features import HAS_RUST, compute_signal_features

        if not HAS_RUST:
            pytest.skip("leech_core not installed")
        rng = np.random.default_rng(9)
        signal = rng.standard_normal(40).astype(np.float32)
        seq_to_sig = np.array([0, 5, 13, 22, 40], dtype=np.int64)

        rust_feats = compute_signal_features(signal, seq_to_sig)
        rust_skew = rust_feats["level_skew"]
        rust_kurtosis = rust_feats["level_kurtosis"]

        import leech.features as features_mod

        monkeypatch.setattr(features_mod, "HAS_RUST", False)
        python_feats = compute_signal_features(signal, seq_to_sig)
        np.testing.assert_allclose(python_feats["level_skew"], rust_skew, rtol=1e-3, atol=1e-5)
        np.testing.assert_allclose(
            python_feats["level_kurtosis"], rust_kurtosis, rtol=1e-3, atol=1e-5
        )


class TestMeanFastPathTail:
    """The per-base mean must not absorb signal past the end of the map.

    `np.add.reduceat` sums its *final* segment to the end of the array, so the
    Python fallback charged everything after the last mapped base to that base
    (audit C3). Median/std/range come from the explicit loop and never had the
    bug, which is why nothing caught it. These tests pin the Python fallback
    specifically -- `monkeypatch`, not "hope the extension is missing", because
    with `leech-core` installed the Rust path answers first and is correct.
    """

    # Base 0 -> [1, 1, 1], base 1 -> [2, 2, 2], and a tail belonging to no base.
    SIGNAL = np.array([1, 1, 1, 2, 2, 2, 100, 100, 100, 100], dtype=np.float32)
    MAP = np.array([0, 3, 6], dtype=np.int64)
    EXPECTED = np.array([1.0, 2.0], dtype=np.float32)

    @pytest.fixture
    def no_rust(self, monkeypatch):
        """Force the pure-Python fallback (what `pip install leech` runs)."""
        import leech.features as features_mod

        monkeypatch.setattr(features_mod, "HAS_RUST", False)

    def test_compute_signal_features(self, no_rust):
        from leech.features import compute_signal_features

        feats = compute_signal_features(self.SIGNAL, self.MAP)
        np.testing.assert_array_equal(feats["level_mean"], self.EXPECTED)
        # The loop-computed stats were always right; they are the cross-check.
        np.testing.assert_array_equal(feats["level_median"], self.EXPECTED)

    def test_compute_signal_levels(self, no_rust):
        levels = compute_signal_levels(self.SIGNAL, self.MAP, stat="mean")
        np.testing.assert_array_equal(levels, self.EXPECTED)

    def test_compute_kmer_residual_features(self, no_rust):
        from leech.features import compute_kmer_residual_features

        # Empty level table -> every expected level is 0, so the residual is
        # exactly the observed per-base mean.
        feats = compute_kmer_residual_features(self.SIGNAL, self.MAP, "AC", {}, kmer_len=1)
        np.testing.assert_array_equal(feats["kmer_residual"], self.EXPECTED)

    @pytest.mark.parametrize(
        "seq_to_sig",
        [
            np.array([0, 3, 6], dtype=np.int64),  # map ends before the signal
            np.array([0, 3, 6, 10], dtype=np.int64),  # map covers the signal
            np.array([0, 3, 3, 6, 10], dtype=np.int64),  # zero-dwell base
            np.array([2, 5, 10], dtype=np.int64),  # map starts late
            np.array([0, 4, 14], dtype=np.int64),  # map runs past the signal
        ],
    )
    def test_matches_per_base_numpy_mean(self, no_rust, seq_to_sig):
        """The fast path must equal `np.mean` over each base's own slice."""
        from leech.features import compute_signal_features

        rng = np.random.default_rng(0)
        signal = rng.standard_normal(10).astype(np.float32)
        expected = np.array(
            [
                np.mean(signal[s:e]) if e > s and len(signal[s:e]) else 0.0
                for s, e in zip(seq_to_sig[:-1], seq_to_sig[1:], strict=True)
            ],
            dtype=np.float32,
        )
        got = compute_signal_features(signal, seq_to_sig)["level_mean"]
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-7)

    def test_full_coverage_is_bit_identical_to_the_old_expression(self, no_rust):
        """No value moves on the normal case -- chunks must not change.

        The reference is the pre-fix expression verbatim. It has to be: the
        rounding of a `reduceat` segment sum is not reproducible with
        `np.add.reduce` over the same slice (they accumulate in a different
        order and differ by an ulp), and "same to an ulp" is not the claim.
        The claim is that a map covering its signal produces the same bits it
        always did.
        """
        from leech.features import compute_signal_features

        rng = np.random.default_rng(7)
        seq_to_sig = np.array([0, 5, 9, 15, 20], dtype=np.int64)
        signal = rng.standard_normal(20).astype(np.float32)

        sums = np.add.reduceat(signal, seq_to_sig[:-1])
        expected = (sums / np.diff(seq_to_sig)).astype(np.float32)

        got = compute_signal_features(signal, seq_to_sig)["level_mean"]
        np.testing.assert_array_equal(got, expected)
        np.testing.assert_array_equal(compute_signal_levels(signal, seq_to_sig, "mean"), expected)

    def test_rust_and_python_agree_on_a_partial_map(self, monkeypatch):
        """Both backends must charge the tail to nobody."""
        from leech.features import HAS_RUST, compute_signal_features

        if not HAS_RUST:
            pytest.skip("leech_core not installed")
        rust = compute_signal_features(self.SIGNAL, self.MAP)["level_mean"]

        import leech.features as features_mod

        monkeypatch.setattr(features_mod, "HAS_RUST", False)
        python = compute_signal_features(self.SIGNAL, self.MAP)["level_mean"]
        np.testing.assert_allclose(python, rust, rtol=1e-5, atol=1e-6)


class TestEncodeSignalKmerShortContext:
    """`sequence_ints` shorter than `seq_len + kmer_before + kmer_after` --

    a chunk whose k-mer context runs off the edge of the read -- must not
    raise: both backends skip the affected k-mer positions and leave an
    all-zero block, per `escapepod_signal::seq_encoding::encode_signal_kmer`'s
    own `missing_context_is_skipped_not_padded` test upstream. Before #347,
    Python's pure fallback indexed `sequence_ints` unconditionally and raised
    `IndexError` on exactly this input, which is invisible whenever
    `leech-core` is installed -- every CI job and dev environment -- since
    Rust answers first and never hits the Python loop at all.
    """

    # 3 core bases, kmer_context=(2, 2) wants a 7-long sequence_ints
    # (3 + 2 + 2); only the 3 core bases are supplied, matching what
    # `LeechDataset`'s streaming path stores for a chunk near a read's edge.
    SEQUENCE_INTS = np.array([2, 0, 3], dtype=np.int8)  # G, A, T -- no context
    SEQ_TO_SIG_MAP = np.array([0, 4, 8, 12], dtype=np.int64)
    SIGNAL_LEN = 12
    KMER_CONTEXT = (2, 2)

    def test_python_fallback_does_not_raise(self, monkeypatch):
        import leech.features as features_mod

        monkeypatch.setattr(features_mod, "HAS_RUST", False)
        from leech.features import encode_signal_kmer

        enc = encode_signal_kmer(
            self.SEQUENCE_INTS, self.SEQ_TO_SIG_MAP, self.SIGNAL_LEN, self.KMER_CONTEXT
        )
        assert enc.shape == (4 * 5, self.SIGNAL_LEN)
        # No leading context margin was supplied, so kmer_pos=0 reads
        # `sequence_ints[seq_pos]` directly -- each base's own identity --
        # and must be fully encoded.
        block0 = enc[0:4]
        assert block0[2, 0:4].sum() == 4  # G over base 0's span
        assert block0[0, 4:8].sum() == 4  # A over base 1's span
        assert block0[3, 8:12].sum() == 4  # T over base 2's span
        # kmer_pos=4 needs sequence_ints[seq_pos + 4], never in range for a
        # 3-long array -- skipped entirely, not an error.
        assert enc[4 * 4 : 4 * 4 + 4].sum() == 0

    def test_rust_and_python_agree_on_missing_context(self, monkeypatch):
        from leech.features import HAS_RUST, encode_signal_kmer

        if not HAS_RUST:
            pytest.skip("leech_core not installed")
        rust = encode_signal_kmer(
            self.SEQUENCE_INTS, self.SEQ_TO_SIG_MAP, self.SIGNAL_LEN, self.KMER_CONTEXT
        )

        import leech.features as features_mod

        monkeypatch.setattr(features_mod, "HAS_RUST", False)
        python = encode_signal_kmer(
            self.SEQUENCE_INTS, self.SEQ_TO_SIG_MAP, self.SIGNAL_LEN, self.KMER_CONTEXT
        )
        np.testing.assert_array_equal(python, rust)

    def test_batch_pure_python_fallback_does_not_raise(self, monkeypatch):
        """`encode_signal_kmer_batch`'s fallback just loops the single-row one."""
        import leech.features as features_mod

        monkeypatch.setattr(features_mod, "HAS_RUST", False)
        from leech.features import encode_signal_kmer_batch

        batch = encode_signal_kmer_batch(
            self.SEQUENCE_INTS[None, :],
            self.SEQ_TO_SIG_MAP[None, :],
            self.SIGNAL_LEN,
            self.KMER_CONTEXT,
        )
        assert batch.shape == (1, 4 * 5, self.SIGNAL_LEN)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

"""Refinement failures are counted, not silent (issue #514 S10).

Both backends used to fall back to the move-table map when refinement was
requested and could not run: the Python ``SigMapRefiner.refine`` returned its
input on any error, and the Rust backend ignored the ``refined`` flag
escapepod's ``chunk::process_read`` already returns. A read that fell back has
chunks in a different base-to-signal frame from every refined read's, with
nothing to say so. Both now count it, over the same set of reads, and the
prepare run reports, warns or raises.
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from leech.preparation import parallel as parallel_mod
from leech.preparation.parallel import (
    MAX_FAILED_READ_FRACTION,
    REFINE_ATTEMPTED,
    REFINE_FAILED,
    _check_refinement,
    _refinement_summary,
)
from leech.signal_refine import SigMapRefiner

FIXTURES = Path(__file__).parent / "fixtures"
CAN_BAM = FIXTURES / "can_mappings.bam"
CAN_POD5 = FIXTURES / "can_reads.pod5"
LEVELS_FILE = FIXTURES / "levels.txt"
FIXTURES_AVAILABLE = CAN_BAM.exists() and CAN_POD5.exists() and LEVELS_FILE.exists()


@pytest.fixture(scope="module")
def dna_refiner() -> SigMapRefiner:
    if not LEVELS_FILE.exists():
        pytest.skip("DNA level table fixture not available")
    return SigMapRefiner.from_table(LEVELS_FILE, scale_iters=2, center_idx=6)


# ---------------------------------------------------------------------------
# Python refiner status
# ---------------------------------------------------------------------------


def _synthetic_read(n_bases: int = 60, dwell: int = 10, seed: int = 0):
    rng = np.random.default_rng(seed)
    seq = "".join(rng.choice(list("ACGT"), size=n_bases))
    seq_to_sig = np.arange(n_bases + 1, dtype=np.int64) * dwell
    signal = rng.normal(size=n_bases * dwell).astype(np.float32)
    return signal, seq, seq_to_sig


class TestRefineWithStatus:
    def test_refined_read_reports_true(self, dna_refiner):
        signal, seq, seq_to_sig = _synthetic_read()
        _sig, new_map, refined = dna_refiner.refine_with_status(signal, seq, seq_to_sig)
        assert refined
        assert len(new_map) == len(seq_to_sig)

    def test_mismatched_map_reports_false_and_returns_input(self, dna_refiner):
        signal, seq, seq_to_sig = _synthetic_read()
        short_map = seq_to_sig[:-5]
        _sig, new_map, refined = dna_refiner.refine_with_status(signal, seq, short_map)
        assert not refined
        assert new_map is short_map

    def test_out_of_range_boundary_reports_false(self, dna_refiner):
        signal, seq, seq_to_sig = _synthetic_read()
        _sig, _map, refined = dna_refiner.refine_with_status(signal[:100], seq, seq_to_sig)
        assert not refined

    def test_refine_keeps_its_two_tuple(self, dna_refiner):
        signal, seq, seq_to_sig = _synthetic_read()
        out = dna_refiner.refine(signal, seq, seq_to_sig)
        assert isinstance(out, tuple) and len(out) == 2

    def test_negative_scale_iters_is_not_requested(self):
        refiner = SigMapRefiner(kmer_to_level={}, kmer_len=9, scale_iters=-1)
        assert not refiner.requested
        assert SigMapRefiner(kmer_to_level={}, kmer_len=9, scale_iters=0).requested


# ---------------------------------------------------------------------------
# Run-level rule
# ---------------------------------------------------------------------------


class _Cfg:
    """Stand-in for PrepareConfig: only what ``_refinement_requested`` reads."""

    def __init__(self, refine: bool, scale_iters: int = 2):
        class _Sig:
            pass

        self.signal = _Sig()
        self.signal.refine_signal_map = refine
        self.signal.signal_refiner = (
            SigMapRefiner(kmer_to_level={}, kmer_len=9, scale_iters=scale_iters) if refine else None
        )


class TestRefinementRule:
    def test_summary_counts_attempted_and_failed(self):
        summary = _refinement_summary(_Cfg(True), Counter({REFINE_ATTEMPTED: 10, REFINE_FAILED: 2}))
        assert summary == {
            "requested": True,
            "reads_with_focus": 10,
            "reads_refine_failed": 2,
            "refine_failed_fraction": 0.2,
        }

    @pytest.mark.parametrize(("refine", "scale_iters"), [(False, 2), (True, -1)])
    def test_summary_not_requested(self, refine, scale_iters):
        summary = _refinement_summary(
            _Cfg(refine, scale_iters), Counter({REFINE_ATTEMPTED: 10, REFINE_FAILED: 2})
        )
        assert not summary["requested"]
        assert summary["reads_refine_failed"] == 0

    def test_refine_failures_warn_below_threshold(self, caplog):
        summary = _refinement_summary(_Cfg(True), Counter({REFINE_ATTEMPTED: 10, REFINE_FAILED: 1}))
        with caplog.at_level(logging.WARNING, logger="leech.preparation.parallel"):
            _check_refinement(summary, "python")
        assert "refinement failed for 1/10" in caplog.text

    def test_refine_failures_raise_above_threshold(self):
        n = 10
        failed = int(n * MAX_FAILED_READ_FRACTION) + 1
        summary = _refinement_summary(
            _Cfg(True), Counter({REFINE_ATTEMPTED: n, REFINE_FAILED: failed})
        )
        with pytest.raises(RuntimeError, match="refinement failed"):
            _check_refinement(summary, "rust")

    def test_no_failures_is_silent(self, caplog):
        summary = _refinement_summary(_Cfg(True), Counter({REFINE_ATTEMPTED: 10}))
        with caplog.at_level(logging.WARNING, logger="leech.preparation.parallel"):
            _check_refinement(summary, "python")
        assert caplog.text == ""


# ---------------------------------------------------------------------------
# Both backends count the same reads
# ---------------------------------------------------------------------------


def _dna_prepare_config(refiner: SigMapRefiner):
    from leech.configs import ChunkConfig, LabelConfig, MotifConfig, PrepareConfig, SignalConfig

    return PrepareConfig(
        pod5_path=CAN_POD5,
        signal=SignalConfig(
            reverse_signal=False,
            anchor="reference",
            norm_method="median_mad",
            refine_signal_map=True,
            refine_scale_iters=refiner.scale_iters,
            refine_half_bandwidth=refiner.half_bandwidth,
            signal_refiner=refiner,
        ),
        motif=MotifConfig(motif="CG", motif_offset=0, motif_reference="bam"),
        chunk=ChunkConfig(base_justify="center", signal_context=(200, 200)),
        labeling=LabelConfig(label="dna", label_int=1),
    )


def _counts_both_backends(config) -> tuple[Counter, Counter]:
    from legacy_bam_helpers import collect_read_infos

    from leech._rust_accel import HAS_RUST, _rs_extract_training_chunks
    from leech.io import get_motif_searcher

    if not HAS_RUST or _rs_extract_training_chunks is None:
        pytest.skip("leech_core not built")
    read_infos = [ri for ri in collect_read_infos(CAN_BAM, min_mapq=0) if not ri.is_reverse]
    searcher = get_motif_searcher(
        mode=config.motif.motif_reference,
        reference_sequences=None,
        skip_indels=config.motif.skip_motif_indels,
        anchor=config.signal.anchor,
    )
    py: Counter = Counter()
    rs: Counter = Counter()
    parallel_mod._process_read_infos(list(read_infos), config, searcher, py)
    parallel_mod._prepare_batch_rust_with_failures(list(read_infos), config, searcher, None, rs)
    return py, rs


@pytest.mark.skipif(not FIXTURES_AVAILABLE, reason="DNA fixtures not available")
class TestBackendsCountTheSameReads:
    def test_refined_run_counts_every_focus_read_and_no_failures(self, dna_refiner):
        py, rs = _counts_both_backends(_dna_prepare_config(dna_refiner))
        assert py[REFINE_ATTEMPTED] > 0
        assert (py[REFINE_ATTEMPTED], py[REFINE_FAILED]) == (
            rs[REFINE_ATTEMPTED],
            rs[REFINE_FAILED],
        )
        assert py[REFINE_FAILED] == 0

    def test_failed_refinement_is_counted_by_both(self):
        """``half_bandwidth=0`` leaves escapepod no DP band to build, on either
        backend: every read falls back, and both say so for the same reads."""
        refiner = SigMapRefiner.from_table(
            LEVELS_FILE, scale_iters=2, center_idx=6, half_bandwidth=0
        )
        py, rs = _counts_both_backends(_dna_prepare_config(refiner))
        assert py[REFINE_ATTEMPTED] > 0
        assert py[REFINE_FAILED] == py[REFINE_ATTEMPTED]
        assert (py[REFINE_ATTEMPTED], py[REFINE_FAILED]) == (
            rs[REFINE_ATTEMPTED],
            rs[REFINE_FAILED],
        )

    @pytest.mark.parametrize("backend", ["python", "rust"])
    def test_prepare_raises_when_refinement_fails_systematically(self, backend, tmp_path):
        from leech._rust_accel import HAS_RUST
        from leech.preparation.parallel import prepare_training_data_parallel

        if backend == "rust" and not HAS_RUST:
            pytest.skip("leech_core not built")
        refiner = SigMapRefiner.from_table(
            LEVELS_FILE, scale_iters=2, center_idx=6, half_bandwidth=0
        )
        config = _dna_prepare_config(refiner)
        with pytest.raises(RuntimeError, match="refinement failed for"):
            _prepare_and_check(backend, config, prepare_training_data_parallel)

    def test_prepare_records_refinement_in_stats(self, dna_refiner):
        from leech._rust_accel import HAS_RUST
        from leech.preparation.parallel import prepare_training_data_parallel

        if not HAS_RUST:
            pytest.skip("leech_core not built")
        _chunks, stats = prepare_training_data_parallel(
            CAN_BAM,
            _dna_prepare_config(dna_refiner),
            num_workers=1,
            backend_choice="rust",
        )
        ref = stats["refinement"]
        assert ref["requested"] and ref["reads_with_focus"] > 0
        assert ref["reads_refine_failed"] == 0


def _prepare_and_check(backend, config, fn):
    """The Python backend forks an ``mp.Pool``; forking after this process has
    touched Rust/rayon can deadlock (see CLAUDE.md), so the Python case calls
    the pool-free per-batch core and applies the same run-level rule."""
    if backend == "rust":
        return fn(CAN_BAM, config, num_workers=1, backend_choice="rust")
    from legacy_bam_helpers import collect_read_infos

    from leech.io import get_motif_searcher

    read_infos = [ri for ri in collect_read_infos(CAN_BAM, min_mapq=0) if not ri.is_reverse]
    searcher = get_motif_searcher(
        mode=config.motif.motif_reference,
        reference_sequences=None,
        skip_indels=config.motif.skip_motif_indels,
        anchor=config.signal.anchor,
    )
    counts: Counter = Counter()
    parallel_mod._process_read_infos(read_infos, config, searcher, counts)
    _check_refinement(_refinement_summary(config, counts), "python")

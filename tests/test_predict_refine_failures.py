"""Predict counts refinement failures the way prepare does (issue #514 S10).

``data prepare`` counts a read whose refinement was requested and did not run
(escapepod's ``ProcessedRead::refined`` on Rust, ``SigMapRefiner.refine_with_status``
on Python), warns on any, and raises above ``MAX_FAILED_READ_FRACTION``.
Predict used to score such a read on the unrefined move-table map without a
word -- the same silent frame change, at the step whose output is trusted.
These tests hold both predict entry points (single model and bundle) and both
backends to the same tally and the same rule.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pytest
import torch
from conftest import TRNA_BAM, TRNA_FIXTURES_AVAILABLE, TRNA_POD5, TRNA_REF

from leech.inference.helpers import RefineTally, predict_refinement_requested
from leech.preparation.parallel import MAX_FAILED_READ_FRACTION
from leech.signal_refine import SigMapRefiner

# ---------------------------------------------------------------------------
# The tally and the run-level rule
# ---------------------------------------------------------------------------


class _Read:
    def __init__(self, failed: bool):
        self.metadata = {"refine_failed": failed}


class TestRefineTally:
    def test_requested_needs_flag_refiner_and_nonnegative_scale_iters(self):
        refiner = SigMapRefiner(kmer_to_level={}, kmer_len=9, scale_iters=2)
        assert predict_refinement_requested(True, refiner)
        assert not predict_refinement_requested(False, refiner)
        assert not predict_refinement_requested(True, None)
        remora = SigMapRefiner(kmer_to_level={}, kmer_len=9, scale_iters=-1)
        assert not predict_refinement_requested(True, remora)

    def test_counts_only_reads_with_a_focus_position(self):
        tally = RefineTally(requested=True)
        tally.add_read(_Read(failed=True), n_positions=0)
        tally.add_read(_Read(failed=True), n_positions=2)
        tally.add_read(_Read(failed=False), n_positions=1)
        tally.add(3, 1)  # a Rust batch / pool worker
        assert tally.summary() == {
            "requested": True,
            "reads_with_focus": 5,
            "reads_refine_failed": 2,
            "refine_failed_fraction": 0.4,
        }

    def test_not_requested_counts_nothing_and_reports_nothing(self, caplog):
        tally = RefineTally(requested=False)
        tally.add(10, 10)
        tally.add_read(_Read(failed=True), n_positions=1)
        assert tally.summary()["reads_with_focus"] == 0
        with caplog.at_level(logging.INFO, logger="leech.inference"):
            tally.report("rust")
        assert caplog.text == ""

    def test_no_failures_logs_the_tally_without_warning(self, caplog):
        tally = RefineTally(requested=True)
        tally.add(10, 0)
        with caplog.at_level(logging.INFO, logger="leech.inference"):
            tally.report("python")
        assert "Refinement [python]: failed for 0/10" in caplog.text
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    def test_failures_below_threshold_warn(self, caplog):
        tally = RefineTally(requested=True)
        tally.add(10, 1)
        with caplog.at_level(logging.WARNING, logger="leech.inference"):
            tally.report("rust")
        assert "refinement failed for 1/10" in caplog.text

    def test_failures_above_threshold_raise(self):
        n = 10
        tally = RefineTally(requested=True)
        tally.add(n, int(n * MAX_FAILED_READ_FRACTION) + 1)
        with pytest.raises(RuntimeError, match=r"predict failed \[rust\]: signal-map refinement"):
            tally.report("rust")

    def test_exactly_at_threshold_warns_not_raises(self):
        tally = RefineTally(requested=True)
        tally.add(10, int(10 * MAX_FAILED_READ_FRACTION))
        tally.report("python")


# ---------------------------------------------------------------------------
# End to end: both predict entry points, both backends
# ---------------------------------------------------------------------------

CLASS_NAMES = ["Ala", "Gly", "Met"]
_TALLY_RE = re.compile(r"Refinement \[(\w+)\]: failed for (\d+)/(\d+) reads")


def _rust_or_skip(backend: str) -> None:
    if backend == "rust":
        from leech._rust_accel import HAS_RUST

        if not HAS_RUST:
            pytest.skip("leech_core not built")


def _refining_bundle(tmp_path: Path, **config_overrides) -> Path:
    """A multiclass bundle (scored by ``run_inference``) with refinement on."""
    from test_inference import _create_multiclass_bundle

    path = _create_multiclass_bundle(tmp_path, CLASS_NAMES, refine=True)
    bundle = torch.load(path, weights_only=False)
    bundle["config"].update(config_overrides)
    torch.save(bundle, path)
    return path


def _refining_pairwise_bundle(tmp_path: Path, **config_overrides) -> Path:
    """A pairwise bundle (scored by ``run_bundle_inference``) with refinement on."""
    import json

    from test_inference import _ARCH_CONFIG, _NON_MODEL_KEYS

    from leech.bundling import create_bundle
    from leech.models import get_model

    arch = {**_ARCH_CONFIG, "refine_signal_map": True, "num_features": 12}
    config = {
        "model_name": "ConvLSTMDwell",
        **arch,
        "motif": "CCAGGC",
        "motif_offset": 2,
        **config_overrides,
    }
    model_dirs = {}
    for pair in ("Ala_Gly", "Ala_Met"):
        pair_dir = tmp_path / "pw_models" / pair
        pair_dir.mkdir(parents=True)
        (pair_dir / "config.json").write_text(json.dumps(config))
        model = get_model(
            "ConvLSTMDwell", **{k: v for k, v in arch.items() if k not in _NON_MODEL_KEYS}
        )
        torch.save({"model_state_dict": model.state_dict()}, pair_dir / "model_best.pt")
        model_dirs[pair] = pair_dir
    return create_bundle(model_dirs, tmp_path / "pw_bundle.pt", "pairwise", "0.0.1-test")


def _run_single(bundle_path: Path, out: Path, backend: str) -> None:
    from leech.bundling import load_model_from_multiclass_bundle
    from leech.inference import run_inference

    model, config = load_model_from_multiclass_bundle(bundle_path, device="cpu")
    run_inference(
        model_and_config=(model, config),
        pod5_path=TRNA_POD5,
        bam_path=TRNA_BAM,
        output_path=out,
        device="cpu",
        batch_size=16,
        reverse_signal=True,
        reference_fasta=TRNA_REF,
        backend=backend,
    )


def _run_bundle(bundle_path: Path, out: Path, backend: str) -> None:
    from leech.inference import run_bundle_inference

    run_bundle_inference(
        bundle_path=bundle_path,
        pod5_path=TRNA_POD5,
        bam_path=TRNA_BAM,
        output_path=out,
        device="cpu",
        batch_size=16,
        reverse_signal=True,
        reference_fasta=TRNA_REF,
        backend=backend,
    )


#: entry point -> (bundle builder, runner)
_ENTRY_POINTS = {
    "single": (_refining_bundle, _run_single),
    "bundle": (_refining_pairwise_bundle, _run_bundle),
}


def _logged_tally(caplog) -> tuple[str, int, int]:
    found = [_TALLY_RE.search(r.getMessage()) for r in caplog.records]
    found = [m for m in found if m]
    assert len(found) == 1, f"expected one refinement tally line, got {len(found)}"
    m = found[0]
    return m.group(1), int(m.group(2)), int(m.group(3))


@pytest.mark.skipif(not TRNA_FIXTURES_AVAILABLE, reason="tRNA fixtures not available")
class TestPredictCountsRefinement:
    @pytest.mark.parametrize("entry", sorted(_ENTRY_POINTS))
    def test_both_backends_report_the_same_tally(self, entry, tmp_path, caplog):
        """Same reads, same count: Rust's ``ProcessedRead::refined`` against
        Python's ``refine_with_status``, over reads with a focus position."""
        _rust_or_skip("rust")
        build, run = _ENTRY_POINTS[entry]
        bundle_path = build(tmp_path)
        tallies = {}
        for backend in ("python", "rust"):
            caplog.clear()
            with caplog.at_level(logging.INFO, logger="leech.inference"):
                run(bundle_path, tmp_path / f"{backend}.bam", backend)
            tallies[backend] = _logged_tally(caplog)
        assert tallies["python"][0] == "python" and tallies["rust"][0] == "rust"
        assert tallies["python"][1:] == tallies["rust"][1:]
        _failed, attempted = tallies["python"][1:]
        assert attempted > 0

    @pytest.mark.parametrize("backend", ["python", "rust"])
    @pytest.mark.parametrize("entry", sorted(_ENTRY_POINTS))
    def test_systematic_refine_failure_raises(self, entry, backend, tmp_path):
        """``half_bandwidth=0`` leaves escapepod no DP band to build: every read
        falls back to the move-table map, and predict refuses the run instead
        of writing scores computed in a frame the model never saw."""
        _rust_or_skip(backend)
        build, run = _ENTRY_POINTS[entry]
        bundle_path = build(tmp_path, refine_half_bandwidth=0)
        with pytest.raises(RuntimeError, match=r"refinement failed for (\d+)/\1 reads"):
            run(bundle_path, tmp_path / "out.bam", backend)

    def test_no_refinement_reports_nothing(self, tmp_path, caplog):
        from test_inference import _create_multiclass_bundle

        bundle_path = _create_multiclass_bundle(tmp_path, CLASS_NAMES)
        with caplog.at_level(logging.INFO, logger="leech.inference"):
            _run_single(bundle_path, tmp_path / "out.bam", "python")
        assert not any(_TALLY_RE.search(r.getMessage()) for r in caplog.records)

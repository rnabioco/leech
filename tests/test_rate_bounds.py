"""Sample-rate bounds are per chemistry and checked against the data (issue #514, S7).

RNA004's 24 samples/base floor on ~11 samples/base DNA would clear a window that
in fact reaches the label-defining sequence. DNA has no measured bound, so any
path that needs one is explicit, and a floor the data contradicts raises.
"""

from __future__ import annotations

import pytest
from conftest import CAN_BAM, CAN_POD5, TRNA_BAM, TRNA_POD5

from leech.chemistry import samples_per_base_bounds
from leech.chunking.extractor import default_signal_len_for_bases_context
from leech.io.bam_reader import measure_samples_per_base


def test_bounds_are_per_chemistry_and_dna_has_none():
    assert samples_per_base_bounds(None) == (24.0, 36)
    assert samples_per_base_bounds("rna004") == (24.0, 36)
    assert samples_per_base_bounds("dna-r10") is None
    assert samples_per_base_bounds("custom") is None


def test_default_signal_len_scales_with_the_ceiling():
    assert default_signal_len_for_bases_context(10, 10) == 21 * 36
    assert default_signal_len_for_bases_context(10, 10, 12) == 21 * 12
    assert default_signal_len_for_bases_context(10, 10, 11.5) == 242  # ceil(241.5)


def test_measured_rates_separate_the_chemistries():
    rna = measure_samples_per_base(TRNA_BAM)
    dna = measure_samples_per_base(CAN_BAM)
    assert rna is not None and dna is not None
    assert rna["n"] > 0 and dna["n"] > 0
    # The point of S7: DNA runs about twice as fast per base as the RNA floor.
    assert dna["median"] < 24.0 <= rna["median"] or dna["median"] < rna["median"]
    assert dna["median"] < 24.0


def _prepare(tmp_path, **kw):
    from leech.commands.prepare import handle_prepare

    base = {
        "pod5": CAN_POD5,
        "bam": CAN_BAM,
        "output_dir": tmp_path / "out",
        "motif": "CG",
        "motif_reference": "bam",
        "refine_signal_map": False,
        "reverse_signal": False,
        "chemistry": "dna-r10",
        "workers": 1,
    }
    base.update(kw)
    return handle_prepare(**base)


def test_dna_sample_window_with_a_divergence_needs_an_explicit_floor(tmp_path):
    with pytest.raises(ValueError, match="--min-samples-per-base"):
        _prepare(tmp_path, label_divergence_position=1000)


def test_dna_base_window_needs_signal_len_or_a_ceiling(tmp_path):
    with pytest.raises(ValueError, match="--signal-len"):
        _prepare(tmp_path, signal_context_bases=(10, 10))


def test_a_floor_the_data_contradicts_raises(tmp_path):
    """The DNA fixture runs well under 24 samples/base: claiming that floor must fail."""
    with pytest.raises(ValueError, match="the window reaches further than the guard cleared"):
        _prepare(tmp_path, label_divergence_position=1000, min_samples_per_base=24.0)


def test_a_floor_the_data_respects_passes_the_check_and_is_recorded(tmp_path):
    pytest.importorskip("leech_core")
    measured = measure_samples_per_base(CAN_BAM)
    floor = max(1.0, measured["p5"] * 0.5)
    try:
        _prepare(tmp_path, label_divergence_position=1000, min_samples_per_base=floor)
    except RuntimeError:
        pass  # extraction may find no chunks; only the sidecar below matters
    import json

    side = json.loads((tmp_path / "out" / "prepare_config.json").read_text())
    assert side["samples_per_base"]["floor"] == pytest.approx(floor)
    assert side["samples_per_base"]["measured"]["n"] == measured["n"]


def test_rna_defaults_are_unchanged(tmp_path):
    """No --chemistry and rna004 keep the 24/36 bounds and still run the guard."""
    import json

    from leech.commands.prepare import handle_prepare

    pytest.importorskip("leech_core")
    for chem in (None, "rna004"):
        out = tmp_path / str(chem)
        try:
            handle_prepare(
                pod5=TRNA_POD5,
                bam=TRNA_BAM,
                output_dir=out,
                motif="CCAGGC",
                motif_offset=2,
                motif_reference="bam",
                chemistry=chem,
                workers=1,
                label_divergence_position=20,
                signal_context_bases=(5, 5),
            )
        except RuntimeError:
            pass
        side = json.loads((out / "prepare_config.json").read_text())
        assert side["samples_per_base"]["floor"] == 24.0
        assert side["samples_per_base"]["ceiling"] == 36

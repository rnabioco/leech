"""The data contract is carried through train and enforced at merge (issue #514, S1).

Two corpora that disagree on reverse_signal, normalisation, anchor, refinement,
the k-mer center or the level table hold arrays that mean different things. The
merge used to log a warning for four of those and keep the first input's
values; the rest it never compared.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from leech.commands.merge_split import _propagate_prepare_config
from leech.contract import (
    CONTRACT_KEYS,
    check_level_channels,
    contract_view,
)
from leech.training import train_model

RNA = {
    "chemistry": "rna004",
    "reverse_signal": True,
    "signal_norm": "median_mad",
    "anchor": "reference",
    "refine_signal_map": True,
    "refine_scale_iters": 2,
    "refine_half_bandwidth": 5,
    "refine_kmer_center_idx": 4,
    "kmer_table_sha256": "a" * 64,
}

#: One alternative value per contract key.
ALTERNATIVE = {
    "reverse_signal": False,
    "signal_norm": "zscore",
    "anchor": "basecall",
    "refine_signal_map": False,
    "refine_scale_iters": 0,
    "refine_half_bandwidth": 9,
    "refine_kmer_center_idx": 6,
    "kmer_table_sha256": "b" * 64,
    "refine_revision": "current",
}


def _sidecar(directory, config):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "prepare_config.json").write_text(json.dumps(config))
    return directory / "train.npz"


def test_every_contract_key_has_an_alternative_in_this_suite():
    assert set(ALTERNATIVE) == set(CONTRACT_KEYS)


@pytest.mark.parametrize("key", CONTRACT_KEYS)
def test_merge_raises_on_contract_mismatch(tmp_path, key):
    a = _sidecar(tmp_path / "a", RNA)
    b = _sidecar(tmp_path / "b", {**RNA, key: ALTERNATIVE[key]})
    with pytest.raises(ValueError, match=f"'{key}'"):
        _propagate_prepare_config([a, b], tmp_path / "out")
    assert not (tmp_path / "out" / "prepare_config.json").exists()


def test_merge_error_names_both_values(tmp_path):
    a = _sidecar(tmp_path / "a", RNA)
    b = _sidecar(tmp_path / "b", {**RNA, "reverse_signal": False})
    with pytest.raises(ValueError, match=r"input 0 has True, input 1 has False"):
        _propagate_prepare_config([a, b], tmp_path / "out")


def test_merge_of_agreeing_contracts_is_unchanged(tmp_path):
    a = _sidecar(tmp_path / "a", RNA)
    b = _sidecar(tmp_path / "b", RNA)
    _propagate_prepare_config([a, b], tmp_path / "out")
    assert json.loads((tmp_path / "out" / "prepare_config.json").read_text()) == RNA


def test_chemistry_name_is_provenance_not_contract(tmp_path):
    """``custom`` that resolves to the rna004 values merges with ``rna004``."""
    a = _sidecar(tmp_path / "a", RNA)
    b = _sidecar(tmp_path / "b", {**RNA, "chemistry": "custom"})
    _propagate_prepare_config([a, b], tmp_path / "out")


def test_unrefined_corpora_do_not_conflict_on_refinement_only_keys(tmp_path):
    base = {**RNA, "refine_signal_map": False}
    a = _sidecar(tmp_path / "a", {**base, "refine_kmer_center_idx": -1, "kmer_table_sha256": None})
    b = _sidecar(tmp_path / "b", {**base, "refine_scale_iters": 0, "refine_kmer_center_idx": 4})
    _propagate_prepare_config([a, b], tmp_path / "out")


def test_legacy_sidecar_without_the_keys_is_legacy_rna(tmp_path):
    legacy = _sidecar(tmp_path / "a", {"anchor": "reference"})
    modern = _sidecar(tmp_path / "b", RNA)
    _propagate_prepare_config([legacy, modern], tmp_path / "out")  # -1 center == 4
    dna = _sidecar(tmp_path / "c", {**RNA, "reverse_signal": False, "chemistry": "dna-r10"})
    with pytest.raises(ValueError, match="reverse_signal"):
        _propagate_prepare_config([legacy, dna], tmp_path / "out2")


def test_input_with_no_sidecar_is_legacy_rna_not_skipped(tmp_path):
    """A DNA corpus must not merge with an unlabelled one on the strength of
    that input having nothing to compare."""
    (tmp_path / "bare").mkdir()
    dna = _sidecar(tmp_path / "dna", {**RNA, "reverse_signal": False})
    with pytest.raises(ValueError, match="reverse_signal"):
        _propagate_prepare_config([tmp_path / "bare" / "train.npz", dna], tmp_path / "out")


def test_unknown_table_hash_is_unverified_not_a_mismatch(tmp_path):
    a = _sidecar(tmp_path / "a", {**RNA, "kmer_table_sha256": None})
    b = _sidecar(tmp_path / "b", RNA)
    _propagate_prepare_config([a, b], tmp_path / "out")


def test_refinement_frame_mismatch_names_both_frames(tmp_path):
    """A pre-0.36.0 corpus (no record = legacy) cannot merge with a current one."""
    legacy = _sidecar(tmp_path / "a", RNA)
    current = _sidecar(tmp_path / "b", {**RNA, "refine_revision": "current"})
    with pytest.raises(ValueError, match=r"'refine_revision': input 0 has 'legacy'.*'current'"):
        _propagate_prepare_config([legacy, current], tmp_path / "out")


def test_unrefined_corpora_do_not_conflict_on_refinement_frame(tmp_path):
    base = {**RNA, "refine_signal_map": False}
    a = _sidecar(tmp_path / "a", base)
    b = _sidecar(tmp_path / "b", {**base, "refine_revision": "current"})
    _propagate_prepare_config([a, b], tmp_path / "out")


def test_new_sidecar_records_the_installed_frame():
    from leech.configs import PrepareConfig
    from leech.contract import REFINE_REVISION_CURRENT, escapepod_version

    record = PrepareConfig(pod5_path=Path("x.pod5")).to_dict()
    assert record["refine_revision"] == REFINE_REVISION_CURRENT
    assert record["escapepod_version"] == escapepod_version()


def test_refine_frame_warning_for_a_legacy_model_only_when_refining():
    from leech.contract import refine_frame_warning

    assert "legacy" in refine_frame_warning({"refine_signal_map": True})
    assert refine_frame_warning({"refine_signal_map": True, "refine_revision": "current"}) is None
    assert refine_frame_warning({"refine_signal_map": False}) is None


def test_train_config_copies_a_recorded_frame(temp_chunks_file, tmp_path):
    sidecar = {
        **RNA,
        "refine_revision": "current",
        "escapepod_version": "0.36.0",
        "feature_channels": ["dwell", "dwell_log", "level_mean", "level_median", "level_std"],
    }
    (temp_chunks_file.parent / "prepare_config.json").write_text(json.dumps(sidecar))
    out = tmp_path / "run"
    train_model(
        train_data_path=temp_chunks_file,
        val_data_path=None,
        output_dir=out,
        model_name="ConvLSTMDwell",
        epochs=1,
        batch_size=2,
        device="cpu",
        motif="CCAGGC",
        motif_offset=2,
        base_justify="center",
    )
    config = json.loads((out / "config.json").read_text())
    assert config["refine_revision"] == "current"
    assert config["escapepod_version"] == "0.36.0"


def test_absent_refine_revision_is_legacy():
    """A model trained on a legacy corpus must say so, not claim today's frame."""
    assert contract_view({})["refine_revision"] == "legacy"
    assert contract_view({"refine_revision": "current"})["refine_revision"] == "current"


def test_legacy_center_sentinel_resolves_to_the_midpoint():
    assert contract_view({"refine_kmer_center_idx": -1})["refine_kmer_center_idx"] == 4
    assert contract_view({"refine_kmer_center_idx": 6})["refine_kmer_center_idx"] == 6


def test_kfold_merge_applies_the_same_check(tmp_path):
    from leech.commands.merge_split import handle_merge_and_split_kfold

    a = _sidecar(tmp_path / "a", RNA)
    b = _sidecar(tmp_path / "b", {**RNA, "anchor": "basecall"})
    # The contract check runs before any array is read; the inputs only need to exist.
    a.touch()
    b.touch()
    with pytest.raises(ValueError, match="'anchor'"):
        handle_merge_and_split_kfold(
            input_chunks=(f"x={a}", f"y={b}"), output_dir=tmp_path / "out", k_fold=3
        )


# --- level channels -------------------------------------------------------


def test_level_channels_refused_without_a_table():
    with pytest.raises(ValueError, match="kmer_residual"):
        check_level_channels(["dwell", "kmer_residual"], {"refine_signal_map": False})
    check_level_channels(["dwell", "level_mean"], {"refine_signal_map": False})
    check_level_channels(["dwell", "kmer_residual"], RNA)
    check_level_channels(None, {"refine_signal_map": False})


def test_train_refuses_level_channels_on_a_corpus_without_them(temp_chunks_file, tmp_path):
    (temp_chunks_file.parent / "prepare_config.json").write_text(
        json.dumps(
            {
                "refine_signal_map": False,
                "feature_channels": ["dwell", "dwell_log", "level_mean", "kmer_residual"],
            }
        )
    )
    with pytest.raises(ValueError, match="need a k-mer level table"):
        train_model(
            train_data_path=temp_chunks_file,
            val_data_path=None,
            output_dir=tmp_path / "run",
            model_name="ConvLSTMDwell",
            epochs=1,
            batch_size=2,
            device="cpu",
            motif="CCAGGC",
            motif_offset=2,
            base_justify="center",
            feature_channels=["dwell", "kmer_residual"],
        )


def test_train_config_carries_the_contract_and_chemistry(temp_chunks_file, tmp_path):
    sidecar = {
        **RNA,
        "feature_channels": ["dwell", "dwell_log", "level_mean", "level_median", "level_std"],
        "basecaller": {"models": ["rna004_130bps_sup@v5.0.0"], "dorado_versions": ["0.9.1"]},
    }
    (temp_chunks_file.parent / "prepare_config.json").write_text(json.dumps(sidecar))
    out = tmp_path / "run"
    train_model(
        train_data_path=temp_chunks_file,
        val_data_path=None,
        output_dir=out,
        model_name="ConvLSTMDwell",
        epochs=1,
        batch_size=2,
        device="cpu",
        motif="CCAGGC",
        motif_offset=2,
        base_justify="center",
    )
    config = json.loads((out / "config.json").read_text())
    assert config["chemistry"] == "rna004"
    assert config["basecaller"]["models"] == ["rna004_130bps_sup@v5.0.0"]
    for key in CONTRACT_KEYS:
        if key == "refine_revision":
            # Copied from the corpus, never stamped: this sidecar has none, so
            # the model says nothing and reads back as legacy.
            assert key not in config
            assert contract_view(config)[key] == "legacy"
            continue
        assert config[key] == RNA[key], key

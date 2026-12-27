"""The deployment contract a shipped model declares (issue #514, S14).

``strand_policy``, ``molecule``, ``sample_rate`` and ``refine_revision`` travel
in every ONNX contract sidecar and ``leech model bundle``, derived from the
checkpoint's recorded config, and are checked again at predict.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from leech.deployment import (
    PREPROCESSING_KEYS,
    check_deployment_against_data,
    check_recorded_preprocessing,
    config_molecule,
    config_sample_rates,
    deployment_channels,
    deployment_geometry,
    deployment_preprocessing,
    deployment_provenance,
    escpod_blockers,
    resolve_molecule,
)

FIXTURES = Path(__file__).parent / "fixtures"

#: escapepod v0.37.0's `WaveformPreprocessing` optional keys this contract may
#: emit (crates/escapepod-classify/src/bundle.rs). The block is
#: `deny_unknown_fields`: anything else fails to load.
ESCAPEPOD_ACCEPTED = {"strand_policy", "molecule", "sample_rate", "refine_revision"}


def _verification(**evidence):
    return {"status": "verified", "evidence": evidence, "unverified": []}


DNA_CONFIG = {
    "chemistry": "dna-r10",
    "strand_policy": "both",
    "reverse_signal": False,
    "refine_signal_map": True,
    "refine_revision": "current",
    "kmer_table_sha256": "ab" * 32,
    "refine_kmer_center_idx": 6,
    "molecule": "dna",
    "sample_rates": [5000],
}


# ── derivation from the recorded config ─────────────────────────────────────


def test_preprocessing_keys_are_exactly_what_escapepod_accepts():
    assert set(PREPROCESSING_KEYS) == ESCAPEPOD_ACCEPTED


def test_dna_model_declares_all_four_keys():
    assert deployment_preprocessing(DNA_CONFIG) == {
        "strand_policy": "both",
        "molecule": "dna",
        "sample_rate": 5000,
        "refine_revision": "current",
    }


def test_legacy_config_reads_as_forward_rna_legacy_frame_rate_unrecorded():
    """Every checkpoint before #514: what escapepod assumes for an absent key."""
    assert deployment_preprocessing({}) == {
        "strand_policy": "forward",
        "molecule": "rna",
        "refine_revision": "legacy",
    }


def test_values_come_from_the_config_not_the_cli_defaults():
    """A DNA config with no recorded strand is `forward` (what the corpus did),
    never the `both` that `--chemistry dna-r10` would default the NEXT run to."""
    cfg = {k: v for k, v in DNA_CONFIG.items() if k != "strand_policy"}
    assert deployment_preprocessing(cfg)["strand_policy"] == "forward"


def test_molecule_follows_the_chemistry_registry():
    assert resolve_molecule("rna004") == "rna"
    assert resolve_molecule("dna-r10") == "dna"
    assert resolve_molecule(None) == "rna"


def test_custom_chemistry_takes_the_molecule_from_unanimous_run_metadata():
    ver = _verification(sequencing_kit=["sqk-lsk114"], basecaller_model=["dna_r10.4.1_e8.2"])
    assert resolve_molecule("custom", ver) == "dna"


def test_custom_chemistry_without_evidence_omits_molecule(caplog):
    caplog.set_level(logging.WARNING)
    cfg = {"chemistry": "custom", "chemistry_verification": _verification()}
    assert config_molecule(cfg) is None
    assert "molecule" not in deployment_preprocessing(cfg)
    assert "unrecorded" in caplog.text


def test_single_sample_rate_is_declared():
    cfg = {"chemistry_verification": _verification(sample_rate=[4000])}
    assert config_sample_rates(cfg) == [4000]
    assert deployment_preprocessing(cfg)["sample_rate"] == 4000


def test_mixed_sample_rates_are_omitted_not_guessed(caplog):
    caplog.set_level(logging.WARNING)
    cfg = {**DNA_CONFIG, "sample_rates": [4000, 5000]}
    assert "sample_rate" not in deployment_preprocessing(cfg)
    assert "4000, 5000" in caplog.text


def test_unrefined_model_keeps_its_recorded_revision():
    cfg = {"refine_signal_map": False, "refine_revision": "current"}
    assert deployment_preprocessing(cfg)["refine_revision"] == "current"


def test_unknown_strand_policy_is_refused_rather_than_shipped():
    with pytest.raises(ValueError, match="strand_policy"):
        deployment_preprocessing({"strand_policy": "reverse"})


def test_unknown_molecule_is_refused_rather_than_shipped():
    with pytest.raises(ValueError, match="molecule"):
        deployment_preprocessing({"molecule": "protein"})


def test_provenance_carries_names_and_hashes():
    prov = deployment_provenance(DNA_CONFIG)
    assert prov["chemistry"] == "dna-r10"
    assert prov["kmer_table_sha256"] == "ab" * 32
    assert prov["refine_kmer_center_idx"] == 6


# ── prepare -> merge -> train carry the facts ───────────────────────────────


def test_prepare_sidecar_records_molecule_and_sample_rates():
    from leech.configs import PrepareConfig

    cfg = PrepareConfig(
        pod5_path=Path("x.pod5"),
        chemistry="dna-r10",
        chemistry_verification=_verification(sample_rate=[5000]),
    )
    d = cfg.to_dict()
    assert d["molecule"] == "dna"
    assert d["sample_rates"] == [5000]


def test_training_carries_the_record_and_derives_it_for_older_sidecars():
    from leech.training import _deployment_record

    assert _deployment_record({}) == {}
    assert _deployment_record({"molecule": "dna", "sample_rates": [5000]}) == {
        "molecule": "dna",
        "sample_rates": [5000],
    }
    older = {"chemistry": "rna004", "chemistry_verification": _verification(sample_rate=[4000])}
    assert _deployment_record(older) == {"molecule": "rna", "sample_rates": [4000]}


def _write_sidecar(directory: Path, cfg: dict) -> Path:
    directory.mkdir(parents=True)
    (directory / "prepare_config.json").write_text(json.dumps(cfg))
    return directory / "chunks.npz"


def test_merge_unions_sample_rates(tmp_path):
    from leech.commands.merge_split import _propagate_prepare_config

    base = {"chemistry": "dna-r10", "reverse_signal": False, "molecule": "dna"}
    a = _write_sidecar(tmp_path / "a", {**base, "sample_rates": [4000]})
    b = _write_sidecar(tmp_path / "b", {**base, "sample_rates": [5000]})
    _propagate_prepare_config([a, b], tmp_path / "out")
    merged = json.loads((tmp_path / "out" / "prepare_config.json").read_text())
    assert merged["sample_rates"] == [4000, 5000]


def test_merge_refuses_two_molecules(tmp_path):
    from leech.commands.merge_split import _propagate_prepare_config

    a = _write_sidecar(tmp_path / "a", {"molecule": "dna"})
    b = _write_sidecar(tmp_path / "b", {"molecule": "rna"})
    with pytest.raises(ValueError, match="molecule"):
        _propagate_prepare_config([a, b], tmp_path / "out")


# ── the stored block at load ────────────────────────────────────────────────


def test_bundle_without_a_block_is_legacy_and_logged(caplog):
    caplog.set_level(logging.INFO)
    check_recorded_preprocessing(None, {}, source="old.pt")
    assert "legacy direct RNA" in caplog.text


def test_stored_block_matching_its_config_loads():
    check_recorded_preprocessing(deployment_preprocessing(DNA_CONFIG), DNA_CONFIG)


@pytest.mark.parametrize(
    "edit,match",
    [
        ({"molecule": "rna"}, "contradicts"),
        ({"strand_policy": "reverse"}, "strand_policy"),
        ({"refine_revision": "future"}, "refine_revision"),
        ({"sample_rate": 0}, "sample_rate"),
        ({"chemistry": "dna-r10"}, "unknown key"),
    ],
)
def test_stored_block_that_is_invalid_or_edited_is_refused(edit, match):
    stored = {**deployment_preprocessing(DNA_CONFIG), **edit}
    with pytest.raises(ValueError, match=match):
        check_recorded_preprocessing(stored, DNA_CONFIG)


# ── model vs data at predict ────────────────────────────────────────────────


def _run_meta(monkeypatch, **kw):
    from leech.io import run_info

    meta = run_info.RunMetadata(**{k: set(v) for k, v in kw.items()})
    monkeypatch.setattr(run_info, "read_run_metadata", lambda _p: meta)


def test_declared_sample_rate_mismatch_is_refused(monkeypatch):
    _run_meta(monkeypatch, sample_rates=[4000], kits=["sqk-lsk114"])
    with pytest.raises(ValueError, match="5000 Hz"):
        check_deployment_against_data(DNA_CONFIG, "x.pod5")


def test_declared_molecule_contradicted_by_the_kit_is_refused(monkeypatch):
    _run_meta(monkeypatch, sample_rates=[5000], kits=["sqk-rna004"])
    with pytest.raises(ValueError, match="DNA"):
        check_deployment_against_data(DNA_CONFIG, "x.pod5")


def test_matching_data_is_verified(monkeypatch):
    _run_meta(monkeypatch, sample_rates=[5000], kits=["sqk-lsk114"])
    assert check_deployment_against_data(DNA_CONFIG, "x.pod5")["status"] == "verified"


def test_legacy_model_on_dna_data_warns_as_unverified(monkeypatch, caplog):
    """A model recording no chemistry and no molecule is legacy RNA: a DNA POD5
    is a warning, not a refusal, since nothing in the model declared otherwise."""
    caplog.set_level(logging.WARNING)
    _run_meta(monkeypatch, sample_rates=[4000], kits=["sqk-lsk114"])
    record = check_deployment_against_data({}, "x.pod5")
    assert record["status"] == "unverified"
    assert "unverified" in caplog.text


def test_missing_run_metadata_is_unverified(monkeypatch):
    _run_meta(monkeypatch)
    record = check_deployment_against_data(DNA_CONFIG, "x.pod5")
    assert record["status"] == "unverified"
    assert any("sample_rate" in u for u in record["unverified"])


@pytest.mark.parametrize(
    "pod5,config",
    [
        ("trna_reads.pod5", {"chemistry": "rna004", "molecule": "rna"}),
        ("can_reads.pod5", {"chemistry": "dna-r10", "molecule": "dna"}),
    ],
)
def test_fixture_pod5s_pass_their_own_chemistry(pod5, config):
    """The real fixtures' run info agrees with the chemistry they were sequenced with."""
    check_deployment_against_data(config, FIXTURES / pod5)


# ── settings escapepod cannot represent (issue #561) ────────────────────────


@pytest.mark.parametrize(
    "setting,value",
    [("signal_context_bases", [8, 20]), ("mask_seq_side", "left"), ("anchor", "basecall")],
)
def test_a_setting_escapepod_has_no_key_for_is_a_blocker(setting, value):
    blockers = escpod_blockers({**DNA_CONFIG, setting: value})
    assert [(b["setting"], b["value"]) for b in blockers] == [(setting, value)]
    # And it is not smuggled into the block escapepod would refuse wholesale.
    assert set(deployment_preprocessing({**DNA_CONFIG, setting: value})) <= ESCAPEPOD_ACCEPTED


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"signal_context_bases": None, "mask_seq_side": None, "anchor": "reference"},
    ],
)
def test_null_or_absent_settings_block_nothing(config):
    assert escpod_blockers(config) == []


# ── the windows the model reads (issue #561) ────────────────────────────────

GEOMETRY_CONFIG = {
    "signal_len": 390,
    "kmer_len": 11,
    "feature_start": 0,
    "feature_end": 20,
    "left_context": 90,
    "right_context": 300,
    "dwell_offset": 0,
}


def _geometry(*, wide=True, features=True, **overrides):
    return deployment_geometry(
        {**GEOMETRY_CONFIG, **overrides}, requires_features=features, wide_features=wide
    )


def test_wide_model_reads_the_whole_stored_window():
    assert _geometry() == {
        "signal_context": [90, 300],
        "signal_len": 390,
        "feature_start": 0,
        "feature_end": 20,
        "feature_width": 21,
        "dwell_offset": 0,
    }


def test_model_without_features_has_no_feature_window():
    assert _geometry(features=False) == {"signal_context": [90, 300], "signal_len": 390}


@pytest.mark.parametrize(
    "corpus,signal_len,expected",
    [
        ([90, 300], 390, [90, 300]),  # exact: asymmetric stays asymmetric
        ([200, 200], 400, [200, 200]),
        ([90, 300], 290, [40, 250]),  # centre-cropped by 50 on each side
        ([90, 300], 289, [40, 249]),  # odd surplus comes off the right
        ([90, 200], 390, [90, 200]),  # narrower than signal_len: zero-filled on the right
    ],
)
def test_signal_context_follows_the_centre_crop(corpus, signal_len, expected):
    got = _geometry(
        left_context=None,
        right_context=None,
        corpus_signal_context=corpus,
        signal_len=signal_len,
    )
    assert got["signal_context"] == expected


def test_an_unresolvable_signal_context_is_omitted_not_guessed(caplog):
    caplog.set_level(logging.WARNING)
    assert "signal_context" not in _geometry(left_context=None, right_context=None)
    assert "omitted" in caplog.text


def test_unrecorded_feature_window_of_a_wide_model_is_omitted(caplog):
    caplog.set_level(logging.WARNING)
    assert "feature_start" not in _geometry(feature_start=None, feature_end=None)
    assert "omitted" in caplog.text


@pytest.mark.parametrize("model_type", ["ConvLSTMDwell", "TCNDwellResidualLN"])
@pytest.mark.parametrize("dwell_offset", [0, 3])
@pytest.mark.parametrize(
    "left,right,signal_len",
    [(30, 40, 70), (None, None, 121), (None, None, 160), (None, None, 200)],
    ids=["around-focus", "centre-crop", "exact", "zero-filled"],
)
def test_geometry_describes_the_tensors_the_dataset_feeds_the_model(
    model_type, dwell_offset, left, right, signal_len
):
    """The one check that matters: against `LeechDataset`, not a second copy of its rule.

    Every stored value is its own position relative to the focus, so the first
    and last column of what the dataset yields read back as window offsets.
    """
    import numpy as np

    from leech.dataset import LeechDataset
    from leech.models import requires_features, wide_features

    corpus_context, kmer_len = (60, 100), 11
    feat_start, feat_end = -12, 15
    offsets = np.arange(feat_start, feat_end + 1, dtype=np.float32)
    chunk = {
        "signal": np.arange(-corpus_context[0], corpus_context[1], dtype=np.float32),
        "sequence": "A" * kmer_len,
        "dwell": offsets,
        "features": np.stack([offsets, offsets]),
        "feature_start": feat_start,
        "feature_end": feat_end,
        "focus_signal_pos": corpus_context[0],
        "label_int": 0,
        "read_id": "r",
    }
    dataset = LeechDataset(
        chunks=[chunk],
        signal_len=signal_len,
        kmer_len=kmer_len,
        model_type=model_type,
        dwell_offset=dwell_offset,
        left_context=left,
        right_context=right,
        seq_encoding="base_onehot",
    )
    item = dataset[0]
    geometry = deployment_geometry(
        {
            "signal_len": signal_len,
            "kmer_len": kmer_len,
            "left_context": left,
            "right_context": right,
            "corpus_signal_context": list(corpus_context),
            "feature_start": feat_start,
            "feature_end": feat_end,
            "dwell_offset": dwell_offset,
        },
        requires_features=requires_features(model_type),
        wide_features=wide_features(model_type),
    )

    before, after = geometry["signal_context"]
    expected = np.zeros(geometry["signal_len"], dtype=np.float32)
    expected[: before + after] = np.arange(-before, after)
    np.testing.assert_array_equal(item["signal"].reshape(-1).numpy(), expected)

    row = item["features"][0]
    assert (float(row[0]), float(row[-1])) == (geometry["feature_start"], geometry["feature_end"])
    assert row.numel() == geometry["feature_width"]
    assert geometry["dwell_offset"] == (0 if wide_features(model_type) else dwell_offset)


def test_channels_name_the_rows_the_model_was_trained_on(caplog):
    caplog.set_level(logging.WARNING)
    rows = ["dwell", "level_mean", "kmer_residual"]
    cfg = {"signal_in_channels": 2, "num_features": 3, "feature_channels": rows}
    assert deployment_channels(cfg, requires_features=True) == {
        "signal": {"order": ["signal", "signal_kmer_residual"]},
        "features": {"order": rows},
    }
    # Without a level table prepare drops the residual rows it was asked for.
    unrefined = deployment_channels({**cfg, "num_features": 2}, requires_features=True)
    assert unrefined["features"]["order"] == ["dwell", "level_mean"]
    assert deployment_channels({"signal_mode": "residual"}, requires_features=False) == {
        "signal": {"order": ["signal_kmer_residual"]}
    }
    assert not caplog.text
    # Rows the recorded names do not account for: omitted, never mislabelled.
    assert "features" not in deployment_channels(
        {**cfg, "num_features": 23}, requires_features=True
    )
    assert "omitted" in caplog.text


# ── round trip through the shipped artifacts ────────────────────────────────


def _model_dir(tmp_path: Path, model_config: dict, name: str, extra: dict) -> Path:
    import torch

    from leech.models import get_model

    directory = tmp_path / name
    directory.mkdir(parents=True)
    config = {"model_name": "ConvLSTMDwell", **model_config, **extra}
    (directory / "config.json").write_text(json.dumps(config))
    model = get_model("ConvLSTMDwell", **model_config)
    torch.save({"model_state_dict": model.state_dict()}, directory / "model_best.pt")
    return directory


def test_onnx_contract_round_trips_the_deployment_contract(tmp_path, model_config):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    from leech.model_export import export_single_model_onnx

    directory = _model_dir(tmp_path, model_config, "m", DNA_CONFIG)
    out = tmp_path / "model.onnx"
    export_single_model_onnx(directory, out, verify=False)
    meta = json.loads(out.with_suffix(".json").read_text())
    assert set(meta["preprocessing"]) <= ESCAPEPOD_ACCEPTED
    assert meta["preprocessing"] == deployment_preprocessing(DNA_CONFIG)
    assert meta["provenance"]["chemistry"] == "dna-r10"
    # And it validates against the config travelling beside it.
    check_recorded_preprocessing(meta["preprocessing"], meta["leech_config"])


def test_onnx_contract_of_a_legacy_checkpoint_is_forward_rna(tmp_path, model_config):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    from leech.model_export import export_single_model_onnx

    directory = _model_dir(tmp_path, model_config, "m", {})
    out = tmp_path / "model.onnx"
    export_single_model_onnx(directory, out, verify=False)
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["preprocessing"] == {
        "strand_policy": "forward",
        "molecule": "rna",
        "refine_revision": "legacy",
    }


def test_onnx_contract_carries_geometry_and_marks_blockers(tmp_path, model_config, caplog):
    """A model escapepod cannot represent still exports (leech predict supports
    it), but its sidecar and the log both say it must not be bundled for escpod."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    from leech.model_export import export_single_model_onnx

    caplog.set_level(logging.WARNING)
    base = {
        "feature_start": -8,
        "feature_end": 12,
        "dwell_offset": 2,
        "corpus_signal_context": [100, 300],
        "feature_channels": ["dwell", "dwell_log", "level_mean", "level_median", "level_std"],
    }
    out = tmp_path / "ok.onnx"
    export_single_model_onnx(_model_dir(tmp_path, model_config, "ok", base), out, verify=False)
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["escpod_blockers"] == []
    assert "NOT deployable" not in caplog.text
    # ConvLSTMDwell reads the k-mer window, so the graph's own feature axis is
    # 11 wide while the corpus stored 21.
    assert meta["geometry"] == {
        "signal_len": 400,
        "signal_context": [100, 300],
        "feature_start": -3,
        "feature_end": 7,
        "feature_width": 11,
        "dwell_offset": 2,
    }
    shapes = {i["name"]: i["shape"] for i in meta["inputs"]}
    assert shapes["features"][-1] == meta["geometry"]["feature_width"]
    assert len(meta["channels"]["features"]["order"]) == shapes["features"][1]

    out = tmp_path / "blocked.onnx"
    blocked = {**base, "signal_context_bases": [8, 20], "mask_seq_side": "left"}
    export_single_model_onnx(
        _model_dir(tmp_path, model_config, "blocked", blocked), out, verify=False
    )
    meta = json.loads(out.with_suffix(".json").read_text())
    assert [b["setting"] for b in meta["escpod_blockers"]] == [
        "signal_context_bases",
        "mask_seq_side",
    ]
    assert "signal_context" not in meta["geometry"]
    assert set(meta["preprocessing"]) <= ESCAPEPOD_ACCEPTED
    assert "NOT deployable to escpod" in caplog.text


def test_bundle_marks_blockers_and_bundle_info_shows_them(tmp_path, model_config, capsys):
    from leech.bundling import create_bundle, list_bundle_models
    from leech.commands.bundle import handle_bundle_info

    dirs = {
        p: _model_dir(tmp_path, model_config, p, {"mask_seq_side": "left"}) for p in ("A_B", "A_C")
    }
    path = tmp_path / "bundle.pt"
    create_bundle(dirs, path, "pairwise", "0.1.0")
    assert [b["setting"] for b in list_bundle_models(path)["escpod_blockers"]] == ["mask_seq_side"]
    handle_bundle_info(path)
    assert "mask_seq_side" in capsys.readouterr().out


def test_bundle_round_trips_the_deployment_contract(tmp_path, model_config):
    from leech.bundling import create_bundle, list_bundle_models, load_model_from_bundle

    dirs = {p: _model_dir(tmp_path, model_config, p, DNA_CONFIG) for p in ("A_B", "A_C")}
    path = tmp_path / "bundle.pt"
    create_bundle(dirs, path, "pairwise", "0.1.0")
    meta = list_bundle_models(path)
    assert meta["preprocessing"] == deployment_preprocessing(DNA_CONFIG)
    assert meta["deployment_provenance"]["chemistry"] == "dna-r10"
    _, config = load_model_from_bundle(path, "A_B", device="cpu")
    check_recorded_preprocessing(meta["preprocessing"], config)


def test_bundle_members_must_agree_on_the_deployment_contract(tmp_path, model_config):
    from leech.bundling import create_bundle

    dirs = {
        "A_B": _model_dir(tmp_path, model_config, "A_B", DNA_CONFIG),
        "A_C": _model_dir(tmp_path, model_config, "A_C", {**DNA_CONFIG, "sample_rates": [4000]}),
    }
    with pytest.raises(ValueError, match="sample_rate"):
        create_bundle(dirs, tmp_path / "bundle.pt", "pairwise", "0.1.0")

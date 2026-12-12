"""Predict reads the data contract from the model (issue #514, S2).

Orientation belongs to the model: the CLI default (reverse = direct RNA) used to
decide it, so a DNA model was scored on reversed signal unless the user knew to
pass ``--no-reverse-signal``. And the level table was always the bundled RNA004
one, with a log line if its hash differed from the model's.
"""

from __future__ import annotations

import json

import pytest
from click.testing import CliRunner
from conftest import CAN_BAM, CAN_POD5

from leech.cli import cli
from leech.data import compute_kmer_table_sha256, get_kmer_table
from leech.inference.helpers import (
    InferenceConfigError,
    InferenceSpec,
    resolve_inference_kmer_table,
)

BASE = {"motif": "CG", "motif_offset": 0, "model_name": "ConvLSTMDwell"}


def _spec(config, **kw):
    return InferenceSpec.from_config({**BASE, **config}, model_type="ConvLSTMDwell", **kw)


# --- orientation ----------------------------------------------------------


def test_orientation_comes_from_the_model_not_the_cli_default():
    assert _spec({"reverse_signal": False}).reverse_signal is False
    assert _spec({"reverse_signal": True}).reverse_signal is True


def test_a_contradicting_flag_is_refused():
    with pytest.raises(InferenceConfigError, match="reverse_signal"):
        _spec(
            {"reverse_signal": True},
            reverse_signal=False,
            parameter_sources={"no_reverse_signal": True},
        )
    # ... and the same without click's source map (programmatic callers).
    with pytest.raises(InferenceConfigError, match="reverse_signal"):
        _spec({"reverse_signal": True}, reverse_signal=False)


def test_an_agreeing_explicit_flag_is_accepted():
    spec = _spec(
        {"reverse_signal": False},
        reverse_signal=False,
        parameter_sources={"no_reverse_signal": True},
    )
    assert spec.reverse_signal is False


def test_a_model_recording_nothing_takes_the_cli_value():
    assert _spec({}, reverse_signal=False).reverse_signal is False
    assert _spec({}).reverse_signal is True


# --- level table ----------------------------------------------------------


def test_bundled_table_matching_the_model_is_used():
    path = get_kmer_table()
    assert resolve_inference_kmer_table(compute_kmer_table_sha256(path)) == path


def test_a_model_trained_on_another_table_refuses_the_bundled_one():
    with pytest.raises(InferenceConfigError, match="--kmer-table"):
        resolve_inference_kmer_table("0" * 64)


def test_explicit_table_is_resolved_by_hash(tmp_path):
    from conftest import LEVELS_FILE

    sha = compute_kmer_table_sha256(LEVELS_FILE)
    assert resolve_inference_kmer_table(sha, LEVELS_FILE) == LEVELS_FILE
    with pytest.raises(InferenceConfigError, match="sha256"):
        resolve_inference_kmer_table("0" * 64, LEVELS_FILE)


def test_unrecorded_hash_is_unverified_not_refused(caplog):
    import logging

    with caplog.at_level(logging.INFO, logger="leech.inference"):
        assert resolve_inference_kmer_table(None) == get_kmer_table()
    assert "unverified" in caplog.text


def test_run_inference_refuses_a_model_trained_on_an_unidentifiable_table(
    temp_chunks_file, tmp_path
):
    from leech.inference import run_inference
    from leech.training import train_model

    (temp_chunks_file.parent / "prepare_config.json").write_text(
        json.dumps(
            {
                "reverse_signal": False,
                "refine_signal_map": True,
                "kmer_table_sha256": "0" * 64,
                "feature_channels": [
                    "dwell",
                    "dwell_log",
                    "level_mean",
                    "level_median",
                    "level_std",
                ],
            }
        )
    )
    out = tmp_path / "model"
    train_model(
        train_data_path=temp_chunks_file,
        val_data_path=None,
        output_dir=out,
        model_name="ConvLSTMDwell",
        epochs=1,
        batch_size=2,
        device="cpu",
        motif="CG",
        motif_offset=0,
        base_justify="center",
    )
    with pytest.raises(InferenceConfigError, match="--kmer-table"):
        run_inference(
            model_path=out,
            pod5_path=CAN_POD5,
            bam_path=CAN_BAM,
            output_path=tmp_path / "pred.bam",
            device="cpu",
        )


# --- CLI plumbing ---------------------------------------------------------


def test_cli_passes_kmer_table_through(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr("leech.commands.predict.handle_predict", lambda **kw: captured.update(kw))
    table = tmp_path / "levels.txt"
    table.write_text("AAAAAAAAA\t1.0\n")
    result = CliRunner().invoke(
        cli,
        [
            "predict",
            "--model",
            str(tmp_path),
            "--pod5",
            str(CAN_POD5),
            "--bam",
            str(CAN_BAM),
            "--output",
            str(tmp_path / "o.bam"),
            "--kmer-table",
            str(table),
            "--no-reverse-signal",
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    assert captured["kmer_table"] == table
    assert captured["parameter_sources"]["no_reverse_signal"] is True

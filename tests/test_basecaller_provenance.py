"""Basecaller provenance: recorded from the BAM header, checked at predict (issue #399)."""

from pathlib import Path

import pysam
import pytest

from leech.io.run_info import check_basecaller_provenance, read_basecaller_provenance

MODEL_A = "rna004_130bps_sup@v5.0.0"
MODEL_B = "rna004_130bps_sup@v5.1.0"


def _bam(path, model, dorado="0.9.1"):
    header = {
        "HD": {"VN": "1.6"},
        "PG": [
            {"ID": "basecaller", "PN": "dorado", "VN": dorado, "CL": f"dorado basecaller {model} x"}
        ]
        if model
        else [],
    }
    with pysam.AlignmentFile(str(path), "wb", header=header):
        pass
    return path


def test_prepare_records_model_and_dorado_version_from_pg_header(tmp_path):
    prov = read_basecaller_provenance(_bam(tmp_path / "a.bam", MODEL_A))

    assert prov == {"models": [MODEL_A], "dorado_versions": ["0.9.1"]}


def test_header_without_basecaller_records_empty_lists_not_a_guess(tmp_path):
    prov = read_basecaller_provenance(_bam(tmp_path / "none.bam", None))

    assert prov == {"models": [], "dorado_versions": []}


def test_matching_basecaller_passes_even_when_strict(tmp_path):
    check_basecaller_provenance(
        {"models": [MODEL_A]}, _bam(tmp_path / "a.bam", MODEL_A), strict=True
    )


def test_mismatched_basecaller_warns_by_default(tmp_path, caplog):
    with caplog.at_level("WARNING", logger="leech.io.run_info"):
        check_basecaller_provenance({"models": [MODEL_A]}, _bam(tmp_path / "b.bam", MODEL_B))

    assert "Basecaller mismatch" in caplog.text


def test_mismatched_basecaller_refuses_under_strict_provenance(tmp_path):
    with pytest.raises(ValueError, match="strict-provenance"):
        check_basecaller_provenance(
            {"models": [MODEL_A]}, _bam(tmp_path / "b.bam", MODEL_B), strict=True
        )


def test_model_without_recorded_basecaller_is_tolerated_unless_strict(tmp_path):
    bam = _bam(tmp_path / "a.bam", MODEL_A)

    check_basecaller_provenance(None, bam)  # older checkpoint: no raise
    with pytest.raises(ValueError, match="records no basecaller"):
        check_basecaller_provenance(None, bam, strict=True)


def test_prepare_config_serialises_basecaller_and_absent_stays_null():
    from leech.configs import PrepareConfig

    cfg = PrepareConfig(pod5_path=Path("x.pod5"))
    assert cfg.to_dict()["basecaller"] is None
    cfg.basecaller = {"models": [MODEL_A], "dorado_versions": []}
    assert cfg.to_dict()["basecaller"]["models"] == [MODEL_A]


def test_run_inference_refuses_a_basecaller_mismatch_before_touching_signal(tmp_path):
    from leech.inference import run_inference

    with pytest.raises(ValueError, match="Refusing under --strict-provenance"):
        run_inference(
            model_and_config=(object(), {"basecaller": {"models": [MODEL_A]}}),
            pod5_path=tmp_path / "unused.pod5",
            bam_path=_bam(tmp_path / "b.bam", MODEL_B),
            output_path=tmp_path / "out.bam",
            strict_provenance=True,
        )

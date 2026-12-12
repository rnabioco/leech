"""A declared chemistry is verified against the data (issue #514, S5).

Explicit first, then checked against the POD5 run info (kit, sample rate,
experiment type) and the BAM header's basecaller model. Contradiction raises;
absent metadata is "unverified"; DNA data with no ``--chemistry`` raises (it used
to get reversed signal and the RNA004 table without a word, issue #148's hole).
"""

from __future__ import annotations

import pysam
import pytest
from conftest import CAN_BAM, CAN_POD5, TRNA_BAM, TRNA_POD5

from leech.chemistry import CHEMISTRIES, REGISTRY, verify_chemistry, verify_chemistry_against_data
from leech.io.run_info import RunMetadata, read_basecaller_models, read_run_metadata

RNA_RUN = RunMetadata(kits={"sqk-rna004"}, sample_rates={4000}, experiment_types={"rna"})
DNA_RUN = RunMetadata(kits={"sqk-lsk114"}, sample_rates={5000}, experiment_types={"genomic_dna"})


def test_registry_covers_every_verifiable_chemistry():
    assert set(REGISTRY) | {"custom"} == set(CHEMISTRIES)


# --- run info from the fixtures ------------------------------------------


def test_run_metadata_is_read_from_the_pod5():
    dna = read_run_metadata(CAN_POD5)
    assert dna.kits == {"sqk-lsk114"}
    assert dna.sample_rates == {4000}
    assert dna.experiment_types == {"genomic_dna"}
    rna = read_run_metadata(TRNA_POD5)
    assert rna.kits == {"sqk-rna004"}
    assert rna.experiment_types == {"rna"}


def test_unreadable_pod5_is_unknown_not_an_error(tmp_path):
    assert read_run_metadata(tmp_path / "nope.pod5") == RunMetadata()


def test_basecaller_model_is_read_from_the_bam_header(tmp_path):
    header = {
        "HD": {"VN": "1.6"},
        "SQ": [{"SN": "chr1", "LN": 10}],
        "RG": [{"ID": "a", "DS": "runid=abc basecall_model=dna_r10.4.1_e8.2_400bps_sup@v5.0.0"}],
        "PG": [{"ID": "basecaller", "PN": "dorado", "CL": "dorado basecaller sup reads/"}],
    }
    path = tmp_path / "x.bam"
    with pysam.AlignmentFile(str(path), "wb", header=header):
        pass
    assert read_basecaller_models(path) == {"dna_r10.4.1_e8.2_400bps_sup@v5.0.0"}
    assert read_basecaller_models(CAN_BAM) == set()  # fixtures carry none


# --- verification ---------------------------------------------------------


def test_matching_declarations_are_accepted_and_missing_metadata_is_unverified():
    rec = verify_chemistry("rna004", RNA_RUN, {"rna004_130bps_sup@v5.1.0"})
    assert rec["status"] == "verified"
    rec = verify_chemistry("dna-r10", DNA_RUN, set())
    assert rec["status"] == "unverified"
    assert rec["unverified"] == ["basecaller_model"]
    assert verify_chemistry("dna-r10", RunMetadata(), set())["unverified"][0] == "sequencing_kit"


@pytest.mark.parametrize(
    ("chemistry", "run", "models", "match"),
    [
        ("rna004", DNA_RUN, set(), "contradicts the data"),
        ("dna-r10", RNA_RUN, set(), "contradicts the data"),
        ("dna-r10", DNA_RUN, {"rna004_130bps_sup@v5.1.0"}, "contradicts the data"),
        ("dna-r10", DNA_RUN, {"dna_r9.4.1_e8_sup@v3.3"}, "basecaller model"),
        ("rna004", RunMetadata(sample_rates={3012}, kits={"sqk-rna004"}), set(), r"\[3012\] Hz"),
        ("dna-r10", RunMetadata(kits={"sqk-lsk109"}), set(), "sequencing kit"),
    ],
)
def test_contradictions_raise(chemistry, run, models, match):
    with pytest.raises(ValueError, match=match):
        verify_chemistry(chemistry, run, models)


def test_dna_data_without_a_chemistry_raises():
    with pytest.raises(ValueError, match="--chemistry dna-r10"):
        verify_chemistry(None, DNA_RUN, set())


def test_rna_or_unknown_data_without_a_chemistry_keeps_the_legacy_path():
    assert verify_chemistry(None, RNA_RUN, set())["status"] == "not_applicable"
    assert verify_chemistry(None, RunMetadata(), set())["status"] == "not_applicable"


def test_custom_opts_out():
    assert verify_chemistry("custom", DNA_RUN, set())["status"] == "not_applicable"
    assert verify_chemistry("custom", RNA_RUN, set())["status"] == "not_applicable"


# --- against the fixtures, end to end -------------------------------------


def test_fixtures_agree_with_their_own_chemistry():
    assert verify_chemistry_against_data("rna004", TRNA_POD5, TRNA_BAM)["status"] == "unverified"
    assert verify_chemistry_against_data("dna-r10", CAN_POD5, CAN_BAM)["status"] == "unverified"
    assert verify_chemistry_against_data(None, TRNA_POD5, TRNA_BAM)["status"] == "not_applicable"


def test_fixtures_contradict_the_wrong_chemistry():
    with pytest.raises(ValueError, match="contradicts"):
        verify_chemistry_against_data("rna004", CAN_POD5, CAN_BAM)
    with pytest.raises(ValueError, match="contradicts"):
        verify_chemistry_against_data("dna-r10", TRNA_POD5, TRNA_BAM)
    with pytest.raises(ValueError, match="--chemistry dna-r10"):
        verify_chemistry_against_data(None, CAN_POD5, CAN_BAM)


def test_handle_prepare_refuses_dna_data_with_no_chemistry(tmp_path):
    from leech.commands.prepare import handle_prepare

    with pytest.raises(ValueError, match="--chemistry dna-r10"):
        handle_prepare(
            pod5=CAN_POD5,
            bam=CAN_BAM,
            output_dir=tmp_path / "out",
            motif="CG",
            motif_reference="bam",
            refine_signal_map=False,
            workers=1,
        )
    assert not (tmp_path / "out" / "prepare_config.json").exists()

"""The pipeline's DNA path (issue #514 S12).

CI never runs the Snakemake rules, so the ``common.smk`` helpers are exec'd
against the real shipped configs here (the technique of
``test_pipeline_leakage.py``), and the flags they render are checked against
the real ``data prepare`` command.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
import yaml

from leech import leakage
from leech.chemistry import (
    PIPELINE_PREPARE_FLAGS,
    check_pipeline_chemistry,
    pipeline_prepare_args,
    pipeline_rate_floor,
    pipeline_refiner_lookahead,
)

PIPELINE = Path(__file__).resolve().parent.parent / "pipeline"
COMMON = PIPELINE / "workflow" / "rules" / "common.smk"
CONFIG = PIPELINE / "config"
LEVELS_FILE = Path(__file__).parent / "fixtures" / "levels.txt"

HELPERS = ("build_chemistry_arg", "check_chemistry_config")


class WorkflowError(Exception):
    """Stand-in for snakemake.exceptions.WorkflowError."""


def _helpers(config: dict):
    tree = ast.parse(COMMON.read_text())
    wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in HELPERS]
    assert {n.name for n in wanted} == set(HELPERS), "common.smk lost a chemistry helper"
    namespace = {"config": config, "WorkflowError": WorkflowError}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), "common.smk", "exec"), namespace)
    return namespace["build_chemistry_arg"], namespace["check_chemistry_config"]


def _config(samples: str, **overrides) -> dict:
    config = yaml.safe_load((CONFIG / "config.yaml").read_text())
    config.update(yaml.safe_load((CONFIG / samples).read_text()))
    config.update(overrides)
    return config


def _trna(**overrides) -> dict:
    return _config("samples-alpine.yaml", **overrides)


def _dna(**overrides) -> dict:
    return _config("samples-dna-r10.yaml", **overrides)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def test_trna_config_renders_unchanged():
    build, check = _helpers(_trna())
    check()
    assert build() == ""


def test_trna_with_rna004_renders_only_the_chemistry():
    build, _ = _helpers(_trna(chemistry="rna004"))
    assert build() == "--chemistry rna004"


def test_dna_example_is_valid_and_renders_its_contract():
    build, check = _helpers(_dna())
    check()
    assert build() == "--chemistry dna-r10 --min-samples-per-base 8"


def test_zero_is_forwarded_not_dropped():
    """`max_chunks_per_read: 0` means "no cap", not "unset"."""
    assert "--max-chunks-per-read 0" in pipeline_prepare_args(_dna(max_chunks_per_read=0))


def test_every_forwarded_key_renders_a_declared_prepare_option():
    from test_pipeline_rules import _declared_flags, _resolve_command

    config = _dna(
        strand="both",
        kmer_table="/x/levels.txt",
        kmer_center_idx=6,
        max_samples_per_base=14,
        focus_positions="/x/sites.bed.gz",
        max_chunks_per_read=0,
    )
    rendered = pipeline_prepare_args(config)
    flags = set(re.findall(r"--[a-z][a-z0-9-]*", rendered))
    assert flags == {"--chemistry", *PIPELINE_PREPARE_FLAGS.values()}
    assert flags <= _declared_flags(_resolve_command(("data", "prepare")))


def test_every_prepare_rule_forwards_the_chemistry_args():
    from test_pipeline_rules import _prepare_rules

    for name, block in _prepare_rules():
        assert "chemistry_arg=build_chemistry_arg()" in block, name
        assert "{params.chemistry_arg}" in block, name


# ---------------------------------------------------------------------------
# Refused at parse time
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"chemistry": None}, "DNA model"),
        ({"chemistry": "rna004"}, "contradicts base_calling_model"),
        ({"base_calling_model": "rna004_130bps_sup@v5.2.0"}, "contradicts base_calling_model"),
        ({"base_calling_model": "dna_r9.4.1_e8_sup@v3.6"}, "contradicts base_calling_model"),
        ({"motif_reference": "fasta"}, "--motif-reference fasta"),
        ({"chemistry": "dna-r11"}, "must be one of"),
    ],
    ids=[
        "dna-model-no-chemistry",
        "rna-chem-dna-model",
        "dna-chem-rna-model",
        "r9",
        "strand",
        "bad",
    ],
)
def test_contradictions_raise_at_parse_time(overrides, match):
    _, check = _helpers(_dna(**overrides))
    with pytest.raises(WorkflowError, match=match):
        check()


def test_modified_base_suffix_does_not_hide_the_model():
    check_pipeline_chemistry(
        _dna(base_calling_model="dna_r10.4.1_e8.2_400bps_sup@v5.0.0,5mCG_5hmCG")
    )


def test_forward_strand_allows_fasta_motif_search():
    check_pipeline_chemistry(_dna(strand="forward", motif_reference="fasta"))


# ---------------------------------------------------------------------------
# The label-divergence pre-flight follows the chemistry
# ---------------------------------------------------------------------------


def test_trna_preflight_lookahead_and_floor_are_unchanged():
    config = _trna()
    assert pipeline_refiner_lookahead(config) == leakage.bundled_lookahead()
    assert pipeline_rate_floor(config) == 24.0


def test_dna_preflight_needs_a_rate_floor():
    config = _dna(label_divergence_position=8, min_samples_per_base=None)
    with pytest.raises(ValueError, match="min_samples_per_base"):
        leakage.preflight(config)


def test_dna_preflight_bounds_the_window_with_the_dna_floor():
    """At ~8 samples/base a 225-sample window reaches ~3x as far as RNA's 24."""
    dna = leakage.preflight(_dna(label_divergence_position=40))
    rna = leakage.preflight(_dna(label_divergence_position=40, min_samples_per_base=24))
    assert dna[0]["reach"]["signal"] > rna[0]["reach"]["signal"]
    with pytest.raises(ValueError):
        leakage.preflight(_dna(label_divergence_position=20))


def test_lookahead_is_never_understated_for_a_table_with_an_off_center_dominant_base():
    from leech.data import get_kmer_table

    # DNA table: dominant base 6 -> the midpoint's lookahead (4) is the larger.
    assert pipeline_refiner_lookahead(_dna(kmer_table=str(LEVELS_FILE))) == 4
    # RNA004 table under custom: dominant base 3 -> lookahead 5, not 4.
    custom = _dna(chemistry="custom", kmer_table=str(get_kmer_table()))
    assert pipeline_refiner_lookahead(custom) == 5
    # Explicit center wins.
    assert pipeline_refiner_lookahead(_dna(kmer_table=str(LEVELS_FILE), kmer_center_idx=6)) == 2

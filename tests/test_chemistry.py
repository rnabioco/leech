"""--chemistry makes the RNA004 defaults explicit (#148)."""

import logging
from pathlib import Path

import pytest

from leech.chemistry import enforce_chemistry, preset_defaults
from leech.data import get_kmer_table

TABLE = Path("some_table.txt")


def _preset(chem, rev=True, ref=True, table=None, rev_x=False, ref_x=False):
    return preset_defaults(chem, rev, ref, table, reverse_explicit=rev_x, refine_explicit=ref_x)


def test_none_leaves_legacy_defaults_untouched():
    assert _preset(None) == (True, True)


def test_rna004_preset():
    assert _preset("rna004") == (True, True)


def test_dna_preset_forward_signal_with_refinement():
    # Refinement on since #514 S11 (bundled DNA table); it was off before.
    assert _preset("dna-r10") == (False, True)


def test_dna_with_table_refines():
    assert _preset("dna-r10", table=TABLE) == (False, True)


def test_custom_refines_only_with_table():
    assert _preset("custom", rev=False)[1] is False
    assert _preset("custom", table=TABLE)[1] is True


def test_explicit_flags_win_over_preset():
    assert _preset("dna-r10", rev=True, rev_x=True)[0] is True


def test_legacy_rna_returns_bundled_table_and_warns(caplog):
    with caplog.at_level(logging.WARNING, logger="leech.chemistry"):
        t = enforce_chemistry(None, True, True, None)
    assert t == get_kmer_table()
    assert "No --chemistry given" in caplog.text


def test_legacy_with_table_is_silent(caplog):
    with caplog.at_level(logging.WARNING, logger="leech.chemistry"):
        assert enforce_chemistry(None, True, True, TABLE) == TABLE
    assert caplog.text == ""


def test_rna004_gets_bundled_table_silently(caplog):
    with caplog.at_level(logging.WARNING, logger="leech.chemistry"):
        assert enforce_chemistry("rna004", True, True, None) == get_kmer_table()
    assert caplog.text == ""


@pytest.mark.parametrize("rev,ref", [(False, True), (True, False)])
def test_rna004_contradiction_raises(rev, ref):
    with pytest.raises(ValueError, match="rna004"):
        enforce_chemistry("rna004", rev, ref, None)


def test_dna_refine_without_table_uses_the_bundled_dna_table():
    from leech.data import DNA_R10_KMER_TABLE

    assert enforce_chemistry("dna-r10", False, True, None) == get_kmer_table(DNA_R10_KMER_TABLE)


def test_dna_reversed_raises():
    with pytest.raises(ValueError, match="does not reverse"):
        enforce_chemistry("dna-r10", True, False, None)


def test_custom_refine_without_table_raises():
    with pytest.raises(ValueError, match="--kmer-table"):
        enforce_chemistry("custom", True, True, None)


def test_dna_off_off_passes():
    assert enforce_chemistry("dna-r10", False, False, None) is None


def test_cli_help_lists_chemistry():
    from click.testing import CliRunner

    from leech.cli import cli

    out = CliRunner().invoke(cli, ["data", "prepare", "--help"]).output
    assert "--chemistry" in out and "dna-r10" in out

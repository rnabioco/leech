"""Standard MM/ML modified-base tags at predict (issue #514 S13, D10).

The SAM side is checked against pysam's own MM/ML parser
(``AlignedSegment.modified_bases_forward``), not against this module's
arithmetic, and the coordinate walk against pysam's ``get_aligned_pairs`` on
the real DNA fixture's reads, both strands.
"""

from __future__ import annotations

import array
import json

import pysam
import pytest
from conftest import CAN_BAM, CAN_FIXTURES_AVAILABLE

from leech.inference.helpers import InferenceSpec, ModTagWriter, _write_mega_batch_predictions
from leech.modbase import (
    ModTagCounts,
    build_mm_ml,
    focus_to_read_position,
    ml_value,
    read_order_sequence,
    set_mod_tags,
    validate_mod_declaration,
)

HEADER = {"HD": {"VN": "1.6"}, "SQ": [{"SN": "c", "LN": 1000}]}


def _aln(seq, cigar, *, reverse=False, start=100):
    aln = pysam.AlignedSegment(pysam.AlignmentHeader.from_dict(HEADER))
    aln.query_name = "r"
    aln.query_sequence = seq
    aln.flag = 16 if reverse else 0
    aln.reference_id = 0
    aln.reference_start = start
    aln.cigartuples = cigar
    aln.query_qualities = pysam.qualitystring_to_array("I" * len(seq))
    return aln


def _forward_calls(aln, base="C", code="m"):
    """``{read-order position: ML byte}`` as pysam parses the record."""
    mods = aln.modified_bases_forward
    return dict(mods.get((base, 0, code), []))


# ---------------------------------------------------------------------------
# The declaration
# ---------------------------------------------------------------------------


class TestDeclaration:
    def test_nothing_declared(self):
        assert validate_mod_declaration(None, None) is None

    def test_normalised(self):
        assert validate_mod_declaration(" m", "c", motif="CG", motif_offset=0) == ("m", "C")

    def test_chebi_code(self):
        assert validate_mod_declaration("76792", "C") == ("76792", "C")

    @pytest.mark.parametrize(("code", "base"), [("m", None), (None, "C")])
    def test_half_a_declaration_raises(self, code, base):
        with pytest.raises(ValueError, match="go together"):
            validate_mod_declaration(code, base)

    @pytest.mark.parametrize("code", ["mC", "5mC", "", "m?"])
    def test_bad_code_raises(self, code):
        with pytest.raises(ValueError, match="not a SAM modification code"):
            validate_mod_declaration(code, "C")

    def test_bad_base_raises(self):
        with pytest.raises(ValueError, match="--mod-base"):
            validate_mod_declaration("m", "N")

    def test_multiclass_raises(self):
        with pytest.raises(ValueError, match="multiclass"):
            validate_mod_declaration("m", "C", num_out=3)

    def test_focus_base_must_fit(self):
        with pytest.raises(ValueError, match="cannot be the focus base"):
            validate_mod_declaration("m", "C", motif="CG", motif_offset=1)

    def test_iupac_focus_and_t_u_equivalence(self):
        assert validate_mod_declaration("a", "A", motif="GAYC", motif_offset=1)
        assert validate_mod_declaration("m", "C", motif="CNG", motif_offset=0)
        assert validate_mod_declaration("17802", "U", motif="TA", motif_offset=0)


@pytest.mark.parametrize(
    ("p", "expected"), [(0.0, 0), (0.5, 128), (0.999, 255), (1.0, 255), (1 / 256, 1)]
)
def test_ml_value_uses_256_bins(p, expected):
    assert ml_value(p) == expected


def test_ml_value_refuses_nan():
    with pytest.raises(ValueError):
        ml_value(float("nan"))


# ---------------------------------------------------------------------------
# Focus base -> read position
# ---------------------------------------------------------------------------


class TestFocusToReadPosition:
    # 2S 3M 1I 2M 2D 3M 1S over read "AAGCTTACGTCA"
    CIGAR = [(4, 2), (0, 3), (1, 1), (0, 2), (2, 2), (0, 3), (4, 1)]

    def _pos(self, i, reverse=False, anchor="reference"):
        return focus_to_read_position(
            i, anchor=anchor, cigar=self.CIGAR, is_reverse=reverse, read_length=12
        )

    def test_forward_walks_clips_and_insertions(self):
        assert [self._pos(i) for i in range(10)] == [2, 3, 4, 6, 7, None, None, 8, 9, 10]

    def test_reverse_walks_the_reversed_cigar(self):
        # Read order: 1S 3M 2D 2M 1I 3M 2S.
        assert [self._pos(i, reverse=True) for i in range(10)] == [
            1, 2, 3, None, None, 4, 5, 7, 8, 9,
        ]  # fmt: skip

    def test_out_of_range(self):
        assert self._pos(10) is None
        assert self._pos(-1) is None

    def test_basecall_anchor_is_the_read_index(self):
        assert self._pos(5, anchor="basecall") == 5
        assert self._pos(12, anchor="basecall") is None


@pytest.mark.skipif(not CAN_FIXTURES_AVAILABLE, reason="DNA fixtures not available")
def test_walk_agrees_with_pysam_aligned_pairs_on_real_reads():
    """Every matched reference base of every fixture read, both strands."""
    n_reverse = n_checked = 0
    with pysam.AlignmentFile(str(CAN_BAM), "rb", check_sq=False) as bam:
        for aln in bam:
            if aln.is_unmapped or aln.is_secondary or aln.is_supplementary:
                continue
            n_reverse += aln.is_reverse
            length = aln.query_length
            span = aln.reference_end - aln.reference_start
            pairs = {r: q for q, r in aln.get_aligned_pairs(matches_only=True)}
            for i in range(span):
                ref = aln.reference_end - 1 - i if aln.is_reverse else aln.reference_start + i
                expected = pairs.get(ref)
                if expected is not None and aln.is_reverse:
                    expected = length - 1 - expected
                got = focus_to_read_position(
                    i,
                    anchor="reference",
                    cigar=aln.cigartuples,
                    is_reverse=aln.is_reverse,
                    read_length=length,
                )
                assert got == expected, (aln.query_name, i)
                n_checked += 1
    assert n_reverse > 0 and n_checked > 1000


# ---------------------------------------------------------------------------
# MM/ML strings, checked by pysam's parser
# ---------------------------------------------------------------------------


def test_skip_counts_count_canonical_bases():
    entry, values, bad = build_mm_ml("ACGCCAC", [3, 1, 6, 0], [0.5, 0.25, 1.0, 0.9], "C", "m")
    # C occurrences at 1,3,4,6: sites 1 (k=0), 3 (k=1), 6 (k=3); 0 is an A.
    assert entry == "C+m?,0,0,1;"
    assert values == [64, 128, 255]
    assert bad == 1


def test_forward_record_round_trips_through_pysam():
    aln = _aln("ACGTCGACG", [(0, 9)])
    counts = ModTagCounts()
    assert set_mod_tags(
        aln, [(4, 0.9), (1, 0.1)], anchor="reference", mod_code="m", mod_base="C", counts=counts
    )
    assert _forward_calls(aln) == {1: ml_value(0.1), 4: ml_value(0.9)}
    assert aln.get_tag("MN") == 9
    assert counts.sites_written == 2 and counts.records_written == 1


def test_reverse_record_is_in_original_read_orientation():
    # Stored SEQ is reference-forward; the read itself is its reverse complement.
    stored = "CGTTACGGA"
    read = read_order_sequence(stored, True)
    assert read == "TCCGTAACG"
    aln = _aln(stored, [(0, 9)], reverse=True)
    counts = ModTagCounts()
    # Oriented reference index 2 is read position 2 ('C'), index 7 is 'C' too.
    set_mod_tags(aln, [(2, 0.75), (7, 0.25)], anchor="reference", mod_code="m", mod_base="C",
                 counts=counts)  # fmt: skip
    assert _forward_calls(aln) == {2: ml_value(0.75), 7: ml_value(0.25)}
    # And pysam's stored-orientation view puts them on the stored G's.
    stored_view = {p for p, _ in aln.modified_bases[("C", 1, "m")]}
    assert stored_view == {6, 1}
    assert all(stored[p] == "G" for p in stored_view)


def test_deleted_and_mismatched_sites_are_skipped_and_counted():
    aln = _aln("ACGTA", [(0, 2), (2, 1), (0, 3)])  # ref slice length 6
    counts = ModTagCounts()
    written = set_mod_tags(
        aln, [(2, 0.9), (0, 0.9)], anchor="reference", mod_code="m", mod_base="C", counts=counts
    )
    assert not written
    assert counts.sites_deleted == 1 and counts.sites_not_canonical == 1
    assert not aln.has_tag("MM") and not aln.has_tag("ML")


def test_hard_clipped_records_are_left_alone():
    aln = _aln("ACGT", [(5, 3), (0, 4)])
    counts = ModTagCounts()
    assert not set_mod_tags(aln, [(1, 0.5)], anchor="reference", mod_code="m", mod_base="C",
                            counts=counts)  # fmt: skip
    assert counts.records_hard_clipped == 1
    assert not aln.has_tag("MM")


def test_existing_calls_for_other_mods_are_kept_and_same_mod_replaced():
    aln = _aln("ACGCA", [(0, 5)])
    aln.set_tag("MM", "A+a?,0;C+m?,1;", value_type="Z")
    aln.set_tag("ML", array.array("B", [200, 17]))
    counts = ModTagCounts()
    set_mod_tags(aln, [(1, 0.5)], anchor="reference", mod_code="m", mod_base="C", counts=counts)
    assert aln.get_tag("MM") == "A+a?,0;C+m?,0;"
    assert list(aln.get_tag("ML")) == [200, ml_value(0.5)]
    assert counts.replaced_existing == 1
    assert _forward_calls(aln, "A", "a") == {0: 200}


def test_rna_reads_use_t_in_mm():
    entry, _, _ = build_mm_ml("ATTA", [1], [0.5], "U", "17802")
    assert entry == "T+17802?,0;"


# ---------------------------------------------------------------------------
# Wired into predict
# ---------------------------------------------------------------------------


def _spec(**config):
    base = {"signal_len": 400, "kmer_len": 11, "motif": "CG", "motif_offset": 0}
    return InferenceSpec.from_config({**base, **config}, motif="CG", anchor="reference")


def test_no_declaration_no_writer():
    assert ModTagWriter.for_spec(_spec()) is None


def test_multiclass_never_gets_a_writer():
    spec = _spec(mod_code="m", mod_canonical_base="C", num_out=3)
    assert ModTagWriter.for_spec(spec) is None


def test_declared_binary_model_writes_mm_ml_next_to_mp_lm(tmp_path):
    writer = ModTagWriter.for_spec(_spec(mod_code="m", mod_canonical_base="C"))
    assert writer is not None
    aln = _aln("ACGTCGACG", [(0, 9)])
    with pysam.AlignmentFile(str(tmp_path / "o.bam"), "wb", header=HEADER) as out:
        n = _write_mega_batch_predictions(
            [aln], {"r": [(4, 0.9), (1, 0.2)]}, out, False, None, None, False, 0, 0,
            mod_tags=writer,
        )  # fmt: skip
    assert n == 1
    assert list(aln.get_tag("MP")) == [1, 4]
    assert aln.has_tag("lm")
    assert _forward_calls(aln) == {1: ml_value(0.2), 4: ml_value(0.9)}
    with pysam.AlignmentFile(str(tmp_path / "o.bam"), "rb", check_sq=False) as bam:
        (back,) = list(bam)
    assert _forward_calls(back) == {1: ml_value(0.2), 4: ml_value(0.9)}


def test_contradictory_recorded_declaration_is_refused():
    spec = _spec(mod_code="m", mod_canonical_base="G")
    with pytest.raises(ValueError, match="cannot be the focus base"):
        ModTagWriter.for_spec(spec)


def test_training_records_the_declaration(temp_chunks_file, tmp_path):
    """The declaration reaches config.json under the keys predict reads."""
    from leech.configs import TrainConfig
    from leech.training import train_model

    out = tmp_path / "run"
    cfg = TrainConfig(
        epochs=1, batch_size=2, motif="CCAGGC", motif_offset=2, mod_code="a", mod_base="a"
    )
    train_model(
        train_data_path=temp_chunks_file,
        val_data_path=None,
        output_dir=out,
        model_name="ConvLSTMDwell",
        device="cpu",
        cfg=cfg,
    )
    config = json.loads((out / "config.json").read_text())
    assert (config["mod_code"], config["mod_canonical_base"]) == ("a", "A")
    spec = InferenceSpec.from_config(config, motif="CCAGGC", anchor="reference")
    assert ModTagWriter.for_spec(spec) is not None


def test_training_refuses_a_base_the_motif_focus_cannot_be(temp_chunks_file, tmp_path):
    from leech.configs import TrainConfig
    from leech.training import train_model

    cfg = TrainConfig(
        epochs=1, batch_size=2, motif="CCAGGC", motif_offset=2, mod_code="m", mod_base="C"
    )
    with pytest.raises(ValueError, match="cannot be the focus base"):
        train_model(
            train_data_path=temp_chunks_file,
            val_data_path=None,
            output_dir=tmp_path / "run",
            model_name="ConvLSTMDwell",
            device="cpu",
            cfg=cfg,
        )

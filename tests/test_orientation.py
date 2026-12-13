"""Reverse-strand orientation at prepare (issue #514, S8a).

The registration consequence -- an oriented minus-strand read registers, an
unoriented one does not -- is pinned in ``tests/test_refinement_registration.py``;
backend parity over both strands in ``tests/test_backend_parity.py``
(``TestDnaBackendParity::test_both_strands``). This file holds the unit
behaviour of :mod:`leech.io.orientation`, the ``--strand`` policy, and the two
new chunk columns.
"""

from __future__ import annotations

import numpy as np
import pysam
import pytest
from conftest import CAN_BAM, CAN_FIXTURES_AVAILABLE, CAN_POD5
from legacy_bam_helpers import collect_read_infos

from leech.chunking import ChunkTable, load_chunks, save_chunks
from leech.configs import ChunkConfig, LabelConfig, MotifConfig, PrepareConfig, SignalConfig
from leech.io.orientation import (
    orient_alignment,
    orient_read_info,
    reference_position,
    resolve_strand_policy,
    reverse_complement,
    validate_strand_policy,
)
from leech.preparation.parallel import prepare_training_data_parallel

pytestmark = pytest.mark.skipif(not CAN_FIXTURES_AVAILABLE, reason="DNA fixtures not available")

N_FORWARD, N_REVERSE = 10, 4  # the can_* fixture

M, I, D, S = 0, 1, 2, 4  # noqa: E741 - CIGAR op codes


@pytest.fixture
def rust_backend():
    """Prepare through the Rust backend (threads): the Python backend's
    ``mp.Pool`` forks, and forking after rayon can hang (CLAUDE.md)."""
    pytest.importorskip("leech_core")
    from leech._rust_accel import HAS_RUST, _rs_extract_training_chunks

    if not HAS_RUST or _rs_extract_training_chunks is None:
        pytest.skip("leech_core Rust acceleration not available")


def _config(strand: str = "both", anchor: str = "reference") -> PrepareConfig:
    return PrepareConfig(
        pod5_path=CAN_POD5,
        signal=SignalConfig(
            reverse_signal=False, anchor=anchor, refine_signal_map=False, signal_refiner=None
        ),
        motif=MotifConfig(motif="CG", motif_offset=0, motif_reference="bam"),
        chunk=ChunkConfig(signal_context=(200, 200)),
        labeling=LabelConfig(label="dna", label_int=1),
        strand=strand,
    )


# ---------------------------------------------------------------------------
# The one orientation function
# ---------------------------------------------------------------------------


def test_reverse_complement_keeps_case_and_maps_u():
    assert reverse_complement("ACGTN") == "NACGT"
    assert reverse_complement("acgu") == "acgt"


def test_forward_alignment_is_returned_unchanged():
    q = np.arange(4)
    seq, cigar, ref, (qq,) = orient_alignment("ACGT", [(S, 1), (M, 3)], "CGT", False, (q,))
    assert (seq, cigar, ref) == ("ACGT", [(S, 1), (M, 3)], "CGT")
    assert qq is q


def test_reverse_alignment_turns_every_field_together():
    q = np.array([10, 20, 30, 40, 50])
    seq, cigar, ref, (qq,) = orient_alignment("AACGT", [(S, 2), (M, 2), (I, 1)], "CGA", True, (q,))
    assert seq == "ACGTT"
    assert cigar == [(I, 1), (M, 2), (S, 2)]
    assert ref == "TCG"
    assert qq.tolist() == [50, 40, 30, 20, 10]


def test_per_base_array_of_the_wrong_length_is_refused():
    with pytest.raises(ValueError, match="does not match the sequence"):
        orient_alignment("ACGT", [(M, 4)], "ACGT", True, (np.arange(3),))


def test_orient_read_info_copies_and_is_idempotent():
    reverse = [ri for ri in collect_read_infos(CAN_BAM) if ri.is_reverse]
    assert len(reverse) == N_REVERSE
    ri = reverse[0]
    seq, cigar, ref = ri.sequence, list(ri.cigar_tuples), ri.reference_sequence
    out = orient_read_info(ri)
    assert out is not ri
    # The caller's record is untouched: the parity suite hands one list to both backends.
    assert (ri.sequence, list(ri.cigar_tuples), ri.reference_sequence) == (seq, cigar, ref)
    assert not ri.oriented
    assert out.oriented and out.is_reverse
    assert out.sequence == reverse_complement(seq)
    assert out.cigar_tuples == cigar[::-1]
    assert out.reference_sequence == reverse_complement(ref)
    assert orient_read_info(out) is out
    fwd = next(r for r in collect_read_infos(CAN_BAM) if not r.is_reverse)
    assert orient_read_info(fwd) is fwd


def _aligned_identity(seq: str, cigar, ref: str) -> float:
    """Fraction of M-op bases where query and reference agree."""
    qi = ri = same = total = 0
    for op, n in cigar:
        if op in (M, 7, 8):
            for k in range(n):
                same += seq[qi + k].upper() == ref[ri + k].upper()
            total += n
            qi += n
            ri += n
        elif op in (I, S):
            qi += n
        elif op in (D, 3):
            ri += n
    return same / total


def test_oriented_fields_still_align_with_each_other():
    """SEQ, CIGAR and reference turned together still describe one alignment:
    turning one without the others would drop identity to chance (~25%)."""
    for ri in collect_read_infos(CAN_BAM):
        if not ri.is_reverse:
            continue
        out = orient_read_info(ri)
        assert _aligned_identity(out.sequence, out.cigar_tuples, out.reference_sequence) > 0.8
        scrambled = _aligned_identity(out.sequence, ri.cigar_tuples, out.reference_sequence)
        assert scrambled < 0.5 or ri.cigar_tuples == out.cigar_tuples


def test_fasta_motif_search_refuses_an_oriented_read():
    ri = orient_read_info(next(r for r in collect_read_infos(CAN_BAM) if r.is_reverse))
    with pytest.raises(ValueError, match="FASTA-mode motif search"):
        ri.to_mock_alignment()


@pytest.mark.parametrize(
    ("base_idx", "is_reverse", "anchor", "expected"),
    [
        (0, False, "reference", 100),
        (9, False, "reference", 109),
        (0, True, "reference", 109),
        (9, True, "reference", 100),
        (10, False, "reference", -1),
        (3, False, "basecall", -1),
    ],
)
def test_reference_position(base_idx, is_reverse, anchor, expected):
    assert reference_position(base_idx, 100, 110, is_reverse, anchor) == expected


# ---------------------------------------------------------------------------
# --strand policy
# ---------------------------------------------------------------------------


def test_dna_defaults_to_both_strands_and_rna_to_forward():
    assert resolve_strand_policy(None, "dna-r10", anchor="reference") == "both"
    assert resolve_strand_policy(None, "rna004", anchor="reference") == "forward"
    assert resolve_strand_policy(None, None, anchor="reference") == "forward"
    assert resolve_strand_policy("forward", "dna-r10", anchor="reference") == "forward"


def test_dna_default_falls_back_to_forward_under_basecall_anchoring(caplog):
    assert resolve_strand_policy(None, "dna-r10", anchor="basecall") == "forward"
    assert "reverse-strand alignments will be excluded" in caplog.text


def test_strand_both_requires_reference_anchoring():
    with pytest.raises(ValueError, match="requires --anchor reference"):
        validate_strand_policy("both", anchor="basecall", motif_reference="bam", motif="CG")


def test_strand_both_refuses_fasta_motif_search():
    with pytest.raises(ValueError, match="--motif-reference fasta"):
        validate_strand_policy("both", anchor="reference", motif_reference="fasta", motif="CG")
    # No motif means no searcher: nothing to refuse.
    validate_strand_policy("both", anchor="reference", motif_reference="fasta", motif=None)


def test_handle_prepare_refuses_before_reading_data(tmp_path):
    from leech.commands.prepare import handle_prepare

    with pytest.raises(ValueError, match="--motif-reference fasta"):
        handle_prepare(
            pod5=CAN_POD5,
            bam=CAN_BAM,
            output_dir=tmp_path,
            motif="CG",
            chemistry="dna-r10",
            reverse_signal=False,
            refine_signal_map=False,
        )


# ---------------------------------------------------------------------------
# End to end: both strands through prepare, and the new columns
# ---------------------------------------------------------------------------


def test_strand_both_prepares_minus_strand_reads(rust_backend):
    chunks, stats = prepare_training_data_parallel(
        CAN_BAM, _config("both"), num_workers=1, chunk_size=5, backend_choice="rust"
    )
    assert stats["total_reads"] == N_FORWARD + N_REVERSE
    assert stats["bam_filter"]["reverse_strand"] == 0
    assert {c["strand"] for c in chunks} == {"+", "-"}

    by_id = {}
    with pysam.AlignmentFile(str(CAN_BAM), "rb") as bam:
        for aln in bam:
            by_id[aln.query_name] = aln
    for c in chunks:
        aln = by_id[c["read_id"]]
        assert c["strand"] == ("-" if aln.is_reverse else "+")
        expected = (
            aln.reference_end - 1 - c["base_idx"]
            if aln.is_reverse
            else aln.reference_start + c["base_idx"]
        )
        assert c["ref_pos"] == expected
        assert aln.reference_start <= c["ref_pos"] < aln.reference_end
    assert _config("both").to_dict()["strand_policy"] == "both"


def test_minus_strand_motif_is_found_on_the_read_strand(rust_backend):
    """A CG focus on a minus-strand read is a CG of the read strand: the focus
    base and the next one in the oriented reference read C, G."""
    chunks, _ = prepare_training_data_parallel(
        CAN_BAM, _config("both"), num_workers=1, chunk_size=5, backend_choice="rust"
    )
    oriented = {
        ri.read_id: orient_read_info(ri) for ri in collect_read_infos(CAN_BAM) if ri.is_reverse
    }
    minus = [c for c in chunks if c["strand"] == "-"]
    assert minus
    for c in minus:
        ref = oriented[c["read_id"]].reference_sequence.upper()
        assert ref[c["base_idx"] : c["base_idx"] + 2] == "CG"


def test_strand_forward_still_excludes_them(rust_backend):
    chunks, stats = prepare_training_data_parallel(
        CAN_BAM, _config("forward"), num_workers=1, chunk_size=5, backend_choice="rust"
    )
    assert stats["bam_filter"]["reverse_strand"] == N_REVERSE
    assert {c["strand"] for c in chunks} == {"+"}


def test_strand_and_ref_pos_columns_round_trip(rust_backend, tmp_path):
    chunks, _ = prepare_training_data_parallel(
        CAN_BAM, _config("both"), num_workers=1, chunk_size=5, backend_choice="rust"
    )
    path = tmp_path / "c.npz"
    save_chunks(chunks, path)
    with np.load(path) as npz:
        assert set(npz["strands"].tolist()) == {"+", "-"}
        assert (npz["ref_positions"] >= 0).all()
    loaded = load_chunks(path)
    assert [c["strand"] for c in loaded] == [c["strand"] for c in chunks]
    assert [c["ref_pos"] for c in loaded] == [c["ref_pos"] for c in chunks]
    table = ChunkTable.from_npz(path)
    assert table[0]["strand"] == chunks[0]["strand"]
    assert table[0]["ref_pos"] == chunks[0]["ref_pos"]


def test_basecall_anchor_records_unknown_position(rust_backend):
    chunks, _ = prepare_training_data_parallel(
        CAN_BAM,
        _config("forward", anchor="basecall"),
        num_workers=1,
        chunk_size=5,
        backend_choice="rust",
    )
    assert chunks
    assert all(c["ref_pos"] == -1 and c["strand"] == "+" for c in chunks)

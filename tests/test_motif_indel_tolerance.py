"""Indel tolerance scales with motif length instead of the 7-bp tRNA geometry (#146)."""

import pysam
import pytest

from leech.io.motif_search import (
    ReferenceMotifSearcher,
    default_edge_tolerance,
    default_max_length_delta,
    get_motif_searcher,
    map_reference_to_query_coords,
)

REF_NAME = "ref0"


def _setup(motif: str):
    ref = "A" * 110 + motif + "T" * 40
    header = pysam.AlignmentHeader.from_dict(
        {"HD": {"VN": "1.6"}, "SQ": [{"SN": REF_NAME, "LN": len(ref)}]}
    )
    return {REF_NAME: ref}, header


def _aln(header, ins_at: int, ins_len: int):
    """Alignment starting at ref 100 with an insertion after `ins_at` M bases."""
    total = 150
    aln = pysam.AlignedSegment(header=header)
    aln.query_name = "r"
    aln.reference_id = 0
    aln.query_sequence = "A" * (total + ins_len)
    aln.reference_start = 100
    aln.cigartuples = [(0, ins_at), (1, ins_len), (0, total - ins_at)]
    return aln


def test_defaults_preserve_trna_geometry():
    for n in (6, 7):
        assert default_max_length_delta(n) == 3
        assert default_edge_tolerance(n) == 3


def test_defaults_scale_with_motif_length():
    assert default_max_length_delta(2) == 1
    assert default_max_length_delta(1) == 1
    assert default_max_length_delta(15) == 7
    assert default_edge_tolerance(15) == 7
    assert default_edge_tolerance(2) == 1


@pytest.mark.parametrize(
    ("motif", "ins_len", "accepted"),
    [
        ("CCAGGC", 3, True),  # unchanged for 6 bp
        ("CCAGGC", 4, False),
        ("CC", 1, True),  # 2 bp: delta 1
        ("CC", 2, False),
        ("ACGTACGTACGTACG", 7, True),  # 15 bp: delta 7, previously capped at 3
        ("ACGTACGTACGTACG", 8, False),
    ],
)
def test_length_tolerance_scales(motif, ins_len, accepted):
    refs, header = _setup(motif)
    mid = 110 - 100 + len(motif) // 2
    s = ReferenceMotifSearcher(refs)
    pos = s.find_motif_positions("r", "", _aln(header, mid, ins_len), motif)
    assert bool(pos) is accepted


def test_explicit_max_length_delta_overrides():
    refs, header = _setup("CCAGGC")
    aln = _aln(header, 13, 4)
    assert ReferenceMotifSearcher(refs).find_motif_positions("r", "", aln, "CCAGGC") == []
    s = ReferenceMotifSearcher(refs, max_length_delta=4)
    assert len(s.find_motif_positions("r", "", aln, "CCAGGC")) == 1


def test_factory_threads_parameters():
    refs, _ = _setup("CC")
    s = get_motif_searcher("fasta", reference_sequences=refs, edge_tolerance=1, max_length_delta=2)
    assert (s.edge_tolerance, s.max_length_delta) == (1, 2)


def test_negative_values_refused():
    refs, _ = _setup("CC")
    with pytest.raises(ValueError):
        ReferenceMotifSearcher(refs, max_length_delta=-1)
    with pytest.raises(ValueError):
        ReferenceMotifSearcher(refs, edge_tolerance=-1)


def test_edge_indel_core_scales_with_motif():
    """A 15-bp motif protects a 1-bp core by default; an indel 3 bp in is edge."""
    motif = "ACGTACGTACGTACG"
    refs, header = _setup(motif)
    start, end = 110, 110 + len(motif)
    # insertion 3 bases into the motif: edge for 15 bp, so tolerated
    edge = _aln(header, 10 + 3, 1)
    assert (
        map_reference_to_query_coords(edge, start, end, skip_indels=True, allow_edge_indels=True)
        is not None
    )
    # insertion at the centre (base 7) hits the core
    core = _aln(header, 10 + 7, 1)
    assert (
        map_reference_to_query_coords(core, start, end, skip_indels=True, allow_edge_indels=True)
        is None
    )
    # narrower tolerance makes the same edge insertion count
    assert (
        map_reference_to_query_coords(
            edge, start, end, skip_indels=True, allow_edge_indels=True, edge_tolerance=1
        )
        is None
    )

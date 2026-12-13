"""Genome-scale focus selection (issue #514, S9).

IUPAC motifs, ``--focus-positions`` (a BED of sites, strand-aware) and
``--max-chunks-per-read`` (deterministic per seed and read id), all applied at
the one focus-selection site, ``find_focus_bases``. Backend parity for the last
two is ``tests/test_backend_parity.py::TestDnaBackendParity::test_focus_positions_and_cap``.
"""

from __future__ import annotations

import gzip
import json

import numpy as np
import pytest

from leech.chunking import find_focus_bases
from leech.configs import MotifConfig
from leech.io.focus_positions import (
    FocusPositions,
    ReadCoords,
    default_max_chunks_per_read,
    focus_index_to_genomic,
    genomic_to_focus_index,
    sample_focus,
)
from leech.io.motif_search import (
    MotifMatch,
    find_motif_in_sequence,
    iupac_pattern,
    validate_motif,
)

# ---------------------------------------------------------------------------
# IUPAC motifs
# ---------------------------------------------------------------------------


def test_plain_motif_keeps_exact_string_search():
    assert iupac_pattern("CCAGGC") is None
    assert find_motif_in_sequence("ACGTCCAGGCTTCCAGGC", "CCAGGC") == [4, 12]


@pytest.mark.parametrize(
    ("motif", "seq", "expected"),
    [
        ("CNG", "ACAGTCTGCGG", [1, 5, 8]),
        ("RG", "AGGGCG", [0, 1, 2]),  # overlapping, as the exact search reports
        ("GATC", "GATCGAUC", [0]),  # plain motif: T does not match U
        ("GAYC", "GATCGAUC", [0, 4]),  # IUPAC: Y matches T and U
        ("CWG", "CAGCNG", [0]),  # a sequence N never matches
    ],
)
def test_iupac_motif_matches_degenerate_bases(motif, seq, expected):
    assert find_motif_in_sequence(seq, motif) == expected


def test_iupac_respects_the_search_window():
    assert find_motif_in_sequence("CAGCAGCAG", "CNG", 2, 8) == [3]


def test_non_iupac_motif_is_refused():
    with pytest.raises(ValueError, match="non-IUPAC"):
        validate_motif("CXG")
    # The searcher itself does not raise mid-run: such a motif simply never matches.
    assert find_motif_in_sequence("ACXGT", "CXG") == [1]
    assert find_motif_in_sequence("ACAGT", "CXG") == []


# ---------------------------------------------------------------------------
# The BED
# ---------------------------------------------------------------------------


def test_focus_positions_from_bed(tmp_path):
    bed = tmp_path / "sites.bed.gz"
    with gzip.open(bed, "wt") as fh:
        fh.write("track name=x\n# comment\n")
        fh.write("chr1\t10\t11\tcpg\t0\t+\n")
        fh.write("chr1\t20\t23\tcpg\t0\t-\n")
        fh.write("chr2\t5\t6\n")
    sites = FocusPositions.from_bed(bed)
    assert sites.n_sites == 5
    assert sites.sites[("chr1", "+")].tolist() == [10]
    assert sites.sites[("chr1", "-")].tolist() == [20, 21, 22]
    assert sites.sites[("chr2", ".")].tolist() == [5]
    rec = sites.to_record()
    assert rec["n_sites"] == 5 and len(rec["sha256"]) == 64


def test_bed_errors_name_the_line(tmp_path):
    bed = tmp_path / "bad.bed"
    bed.write_text("chr1\t10\t11\nchr1\tten\t11\n")
    with pytest.raises(ValueError, match="bad.bed:2"):
        FocusPositions.from_bed(bed)
    bed.write_text("chr1\t10\t11\tn\t0\tx\n")
    with pytest.raises(ValueError, match="strand"):
        FocusPositions.from_bed(bed)


def test_sites_match_only_the_reads_strand():
    sites = FocusPositions(
        sites={
            ("c", "+"): np.array([12, 15], dtype=np.int64),
            ("c", "-"): np.array([13], dtype=np.int64),
            ("c", "."): np.array([18], dtype=np.int64),
        }
    )
    fwd = ReadCoords("c", 10, 20, False)
    rev = ReadCoords("c", 10, 20, True)
    assert sites.positions_in(fwd).tolist() == [12, 15, 18]
    assert sites.positions_in(rev).tolist() == [13, 18]
    assert sites.positions_in(ReadCoords("other", 10, 20, False)).size == 0
    assert sites.positions_in(ReadCoords(None, None, None, False)).size == 0


def test_focus_index_round_trips_on_both_strands():
    for coords in (ReadCoords("c", 100, 150, False), ReadCoords("c", 100, 150, True)):
        for i in (0, 7, 49):
            assert genomic_to_focus_index(focus_index_to_genomic(i, coords), coords) == i
    assert focus_index_to_genomic(0, ReadCoords("c", 100, 150, True)) == 149


# ---------------------------------------------------------------------------
# The cap
# ---------------------------------------------------------------------------


def test_max_chunks_per_read_is_deterministic_by_seed_and_read_id():
    items = list(range(40))
    a = sample_focus(items, 15, seed=1, read_id="r1")
    assert a == sample_focus(list(items), 15, seed=1, read_id="r1")
    assert len(a) == 15 and a == sorted(a)
    assert a != sample_focus(items, 15, seed=1, read_id="r2")
    assert a != sample_focus(items, 15, seed=2, read_id="r1")
    assert sample_focus(items[:10], 15, seed=1, read_id="r1") == items[:10]
    assert sample_focus(items, None, seed=1, read_id="r1") == items


def test_default_cap_is_per_chemistry():
    assert default_max_chunks_per_read("dna-r10") == 15
    assert default_max_chunks_per_read("rna004") is None
    assert default_max_chunks_per_read(None) is None


# ---------------------------------------------------------------------------
# find_focus_bases applies both
# ---------------------------------------------------------------------------


class _Searcher:
    def __init__(self, positions):
        self.positions = positions

    def find_motif_positions(self, read_id, sequence, alignment, motif):
        return [MotifMatch(p) for p in self.positions]


def test_find_focus_bases_filters_motif_sites_on_the_read_strand():
    seq = "A" * 30
    coords = ReadCoords("c", 100, 130, True)
    # Reverse read: index i is genomic 129 - i.
    sites = FocusPositions(sites={("c", "-"): np.array([129 - 4, 129 - 20], dtype=np.int64)})
    cfg = MotifConfig(motif="CG", motif_offset=0, focus_positions=sites)
    got = find_focus_bases("r", seq, None, cfg, _Searcher([4, 9, 20]), coords=coords)
    assert [m.position for m in got] == [4, 20]


def test_sites_are_the_focus_bases_without_a_motif():
    coords = ReadCoords("c", 100, 130, False)
    sites = FocusPositions(sites={("c", "+"): np.array([101, 115, 140], dtype=np.int64)})
    cfg = MotifConfig(motif=None, focus_positions=sites)
    got = find_focus_bases("r", "A" * 30, None, cfg, None, coords=coords)
    assert [m.position for m in got] == [1, 15]


def test_find_focus_bases_caps_per_read():
    cfg = MotifConfig(motif="CG", max_chunks_per_read=2, focus_seed=3)
    got = find_focus_bases("r", "A" * 30, None, cfg, _Searcher([1, 5, 9, 13]))
    assert len(got) == 2
    assert got == find_focus_bases("r", "A" * 30, None, cfg, _Searcher([1, 5, 9, 13]))


def test_focus_positions_need_coordinates():
    cfg = MotifConfig(motif=None, focus_positions=FocusPositions())
    with pytest.raises(ValueError, match="coordinates"):
        find_focus_bases("r", "A" * 30, None, cfg, None)


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------


def test_focus_positions_refused_under_basecall_anchor(tmp_path):
    from leech.commands.prepare import handle_prepare

    bed = tmp_path / "s.bed"
    bed.write_text("c\t1\t2\n")
    with pytest.raises(ValueError, match="--anchor reference"):
        handle_prepare(
            pod5=tmp_path / "x.pod5",
            bam=tmp_path / "x.bam",
            output_dir=tmp_path / "out",
            anchor="basecall",
            focus_positions=bed,
        )


def test_prepare_records_focus_selection(tmp_path):
    """End to end on the DNA fixture: the cap defaults to 15 for dna-r10,
    sites restrict the chunks, and prepare_config.json records both."""
    pytest.importorskip("leech_core")
    from conftest import CAN_BAM, CAN_FIXTURES_AVAILABLE, CAN_POD5

    if not CAN_FIXTURES_AVAILABLE:
        pytest.skip("DNA fixtures not available")
    import pysam

    from leech.commands.prepare import handle_prepare

    with pysam.AlignmentFile(str(CAN_BAM), "rb") as bam:
        aln = next(a for a in bam if not a.is_unmapped and not a.is_reverse)
        contig, start = aln.reference_name, aln.reference_start
    bed = tmp_path / "s.bed"
    bed.write_text("".join(f"{contig}\t{p}\t{p + 1}\t.\t0\t+\n" for p in range(start, start + 400)))

    out = tmp_path / "out"
    handle_prepare(
        pod5=CAN_POD5,
        bam=CAN_BAM,
        output_dir=out,
        chemistry="dna-r10",
        motif=None,
        motif_reference="bam",
        reverse_signal=False,
        refine_signal_map=False,
        focus_positions=bed,
        no_split=True,
    )
    cfg = json.loads((out / "prepare_config.json").read_text())
    assert cfg["max_chunks_per_read"] == 15
    assert cfg["focus_positions"]["n_sites"] == 400
    with np.load(out / "all.npz") as npz:
        pos = npz["ref_positions"]
        _, per_read = np.unique(npz["read_ids"], return_counts=True)
    assert pos.size > 0 and ((pos >= start) & (pos < start + 400)).all()
    assert per_read.max() <= 15

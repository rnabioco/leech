"""
Tests for inference logic.

Covers:
- _write_prediction_tags: compact/raw encoding, thresholds (min_confidence,
  min_margin), margin computation, edge cases
- Motif search: reference-based vs basecalled search
"""

import array

import pysam
import pytest
import torch
from conftest import TRNA_BAM, TRNA_FIXTURES_AVAILABLE, TRNA_POD5, TRNA_REF  # noqa: E402

from leech.configs import InferenceConfig, MotifConfig, SignalConfig
from leech.inference import _write_prediction_tags
from leech.io.bam_reader import MockAlignment
from leech.io.motif_search import (
    BasecalledMotifSearcher,
    MotifMatch,
    ReferenceMotifSearcher,
    find_motif_in_sequence,
    get_motif_searcher,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# pysam.AlignedSegment requires a BAM header to resolve reference_name from
# reference_id. We create a header containing our synthetic reference so that
# tests using real pysam objects work correctly.
_BAM_HEADER = pysam.AlignmentHeader.from_dict({"SQ": [{"SN": "tRNA-Ala", "LN": 40}]})


def _make_pysam_alignment(
    query_name: str,
    query_sequence: str,
    reference_name: str,
    reference_start: int,
    cigartuples: list[tuple[int, int]],
) -> pysam.AlignedSegment:
    """Create a minimal pysam.AlignedSegment for motif search tests."""
    aln = pysam.AlignedSegment(header=_BAM_HEADER)
    aln.query_name = query_name
    aln.query_sequence = query_sequence
    aln.reference_id = _BAM_HEADER.get_tid(reference_name)
    aln.reference_start = reference_start
    aln.cigartuples = cigartuples
    return aln


def _make_mock_alignment(
    reference_name: str,
    reference_start: int,
    reference_end: int,
    cigartuples: list[tuple[int, int]],
    is_reverse: bool = False,
) -> MockAlignment:
    """Create a MockAlignment directly (bypass ReadInfo/pysam dependency)."""
    mock = MockAlignment.__new__(MockAlignment)
    mock.reference_name = reference_name
    mock.reference_start = reference_start
    mock.reference_end = reference_end
    mock.cigartuples = cigartuples
    mock.is_reverse = is_reverse
    return mock


# ---------------------------------------------------------------------------
# Reference data — 40bp synthetic tRNA reference with CCAGGC at position 20
# ---------------------------------------------------------------------------

REFERENCE_NAME = "tRNA-Ala"
REFERENCE_SEQ = "ACGTACGTACGTACGTACGTCCAGGCTTACGTACGTACGT"
#                0         10        20        30
#                                    ^^^^^^ CCAGGC at [20, 26)
REFERENCE_SEQUENCES = {REFERENCE_NAME: REFERENCE_SEQ}


# ---------------------------------------------------------------------------
# Tests: get_motif_searcher factory
# ---------------------------------------------------------------------------


class TestGetMotifSearcher:
    """Tests for the motif searcher factory function."""

    def test_fasta_mode_returns_reference_searcher(self):
        searcher = get_motif_searcher("fasta", reference_sequences=REFERENCE_SEQUENCES)
        assert isinstance(searcher, ReferenceMotifSearcher)

    def test_bam_mode_returns_basecalled_searcher(self):
        searcher = get_motif_searcher("bam")
        assert isinstance(searcher, BasecalledMotifSearcher)

    def test_fasta_mode_without_refs_raises(self):
        with pytest.raises(ValueError, match="reference_sequences required"):
            get_motif_searcher("fasta", reference_sequences=None)

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="Invalid motif search mode"):
            get_motif_searcher("invalid")


# ---------------------------------------------------------------------------
# Tests: reference vs basecalled motif search
# ---------------------------------------------------------------------------


class TestReferenceVsBasecalledSearch:
    """Core bug test: basecalled search misses motifs with basecalling errors."""

    def test_basecalled_finds_motif_when_sequence_correct(self):
        """Basecalled search works when the basecalled sequence is correct."""
        # Basecalled sequence matches reference exactly
        sequence = "ACGTACGTACGTACGTACGTCCAGGCTTACGTACGTACGT"
        positions = find_motif_in_sequence(sequence, "CCAGGC")
        assert positions == [20]

    def test_basecalled_misses_motif_with_basecalling_error(self):
        """Basecalled search MISSES motif when basecalling error corrupts it."""
        # Basecalling error: CCAGGC → CCATGC (G→T substitution)
        sequence = "ACGTACGTACGTACGTACGTCCATGCTTACGTACGTACGT"
        positions = find_motif_in_sequence(sequence, "CCAGGC")
        assert positions == []  # Missed!

    def test_reference_finds_motif_despite_basecalling_error(self):
        """Reference search finds motif even when basecalled sequence is wrong."""
        # Basecalled sequence has error at motif, but reference is correct
        corrupted_sequence = "ACGTACGTACGTACGTACGTCCATGCTTACGTACGTACGT"

        aln = _make_pysam_alignment(
            query_name="read_001",
            query_sequence=corrupted_sequence,
            reference_name=REFERENCE_NAME,
            reference_start=0,
            cigartuples=[(0, 40)],  # Perfect alignment (40M)
        )

        searcher = ReferenceMotifSearcher(
            reference_sequences=REFERENCE_SEQUENCES,
            skip_indels=True,
            anchor="reference",
        )
        positions = searcher.find_motif_positions("read_001", corrupted_sequence, aln, "CCAGGC")
        assert positions == [MotifMatch(20, 0, True)]

    def test_reference_search_with_mock_alignment(self):
        """ReferenceMotifSearcher works with MockAlignment (used in parallel worker)."""
        mock_aln = _make_mock_alignment(
            reference_name=REFERENCE_NAME,
            reference_start=0,
            reference_end=40,
            cigartuples=[(0, 40)],
        )

        searcher = ReferenceMotifSearcher(
            reference_sequences=REFERENCE_SEQUENCES,
            skip_indels=True,
            anchor="reference",
        )
        positions = searcher.find_motif_positions("read_001", "X" * 40, mock_aln, "CCAGGC")
        assert positions == [MotifMatch(20, 0, True)]

    def test_reference_search_basecall_anchor(self):
        """With anchor='basecall', returns query coordinates instead of ref-relative."""
        sequence = "ACGTACGTACGTACGTACGTCCATGCTTACGTACGTACGT"

        aln = _make_pysam_alignment(
            query_name="read_001",
            query_sequence=sequence,
            reference_name=REFERENCE_NAME,
            reference_start=0,
            cigartuples=[(0, 40)],
        )

        searcher = ReferenceMotifSearcher(
            reference_sequences=REFERENCE_SEQUENCES,
            skip_indels=True,
            anchor="basecall",
        )
        positions = searcher.find_motif_positions("read_001", sequence, aln, "CCAGGC")
        # With perfect alignment and ref_start=0, query coords == ref coords
        assert positions == [MotifMatch(20, 0, True)]

    def test_reference_search_with_offset_alignment(self):
        """Alignment that starts partway into the reference."""
        # Read aligns to ref positions [10, 40) — still covers CCAGGC at [20, 26)
        sequence = "ACGTACGTACCCAGGCTTACGTACGTACGT"  # 30 bases

        aln = _make_pysam_alignment(
            query_name="read_002",
            query_sequence=sequence,
            reference_name=REFERENCE_NAME,
            reference_start=10,
            cigartuples=[(0, 30)],  # 30M starting at ref pos 10
        )

        searcher = ReferenceMotifSearcher(
            reference_sequences=REFERENCE_SEQUENCES,
            skip_indels=True,
            anchor="reference",
        )
        positions = searcher.find_motif_positions("read_002", sequence, aln, "CCAGGC")
        # Motif is at ref pos 20; relative to alignment start (10) → position 10
        assert positions == [MotifMatch(10, 0, True)]

    def test_reference_search_skips_indel_in_motif(self):
        """Reference search skips motif when indel overlaps the motif region."""
        # Insertion at ref position 22 (inside CCAGGC [20, 26))
        sequence = "ACGTACGTACGTACGTACGTCCAXGGCTTACGTACGTACGT"  # 41 bases (1 ins)

        aln = _make_pysam_alignment(
            query_name="read_003",
            query_sequence=sequence,
            reference_name=REFERENCE_NAME,
            reference_start=0,
            cigartuples=[(0, 22), (1, 1), (0, 18)],  # 22M 1I 18M
        )

        searcher = ReferenceMotifSearcher(
            reference_sequences=REFERENCE_SEQUENCES,
            skip_indels=True,
            anchor="reference",
        )
        positions = searcher.find_motif_positions("read_003", sequence, aln, "CCAGGC")
        assert positions == []  # Skipped due to indel

    def test_reference_search_allows_indel_when_disabled(self):
        """Reference search finds motif when skip_indels=False."""
        # Insertion at ref position 22 (inside CCAGGC)
        sequence = "ACGTACGTACGTACGTACGTCCAXGGCTTACGTACGTACGT"

        aln = _make_pysam_alignment(
            query_name="read_003",
            query_sequence=sequence,
            reference_name=REFERENCE_NAME,
            reference_start=0,
            cigartuples=[(0, 22), (1, 1), (0, 18)],
        )

        searcher = ReferenceMotifSearcher(
            reference_sequences=REFERENCE_SEQUENCES,
            skip_indels=False,
            anchor="reference",
        )
        positions = searcher.find_motif_positions("read_003", sequence, aln, "CCAGGC")
        # 1 bp insertion inside the motif: junction_indel == 1 (issue #282).
        assert positions == [MotifMatch(20, 1, True)]

    def test_reference_search_no_alignment_returns_empty(self):
        """Reference search gracefully returns empty when alignment is None."""
        searcher = ReferenceMotifSearcher(
            reference_sequences=REFERENCE_SEQUENCES,
            skip_indels=True,
        )
        positions = searcher.find_motif_positions("read_004", "ACGT", None, "CCAGGC")
        assert positions == []

    def test_reference_search_unknown_reference_returns_empty(self):
        """Reference search returns empty when reference name not in dict."""
        aln = _make_pysam_alignment(
            query_name="read_005",
            query_sequence="A" * 40,
            reference_name="unknown_ref",
            reference_start=0,
            cigartuples=[(0, 40)],
        )

        searcher = ReferenceMotifSearcher(
            reference_sequences=REFERENCE_SEQUENCES,
            skip_indels=True,
        )
        positions = searcher.find_motif_positions("read_005", "A" * 40, aln, "CCAGGC")
        assert positions == []


# ---------------------------------------------------------------------------
# Tests: InferenceConfig carries reference_sequences
# ---------------------------------------------------------------------------


class TestInferenceConfigMotifSearch:
    """Tests that InferenceConfig properly propagates reference_sequences."""

    def test_motif_config_carries_reference_sequences(self):
        """MotifConfig stores reference_sequences for workers."""
        mc = MotifConfig(
            motif="CCAGGC",
            motif_offset=2,
            reference_sequences=REFERENCE_SEQUENCES,
        )
        assert mc.reference_sequences is not None
        assert mc.reference_sequences[REFERENCE_NAME] == REFERENCE_SEQ

    def test_motif_config_default_reference_sequences_is_none(self):
        mc = MotifConfig(motif="CCAGGC", motif_offset=2)
        assert mc.reference_sequences is None

    def test_inference_config_motif_reference_sequences(self):
        """InferenceConfig.motif.reference_sequences is accessible."""
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            cfg = InferenceConfig(
                pod5_path=Path(td) / "dummy.pod5",
                signal=SignalConfig(anchor="reference"),
                motif=MotifConfig(
                    motif="CCAGGC",
                    motif_offset=2,
                    reference_sequences=REFERENCE_SEQUENCES,
                ),
            )
            assert cfg.motif.reference_sequences is REFERENCE_SEQUENCES

    def test_inference_config_is_picklable_with_reference_sequences(self):
        """InferenceConfig with reference_sequences must survive pickling (multiprocessing)."""
        import pickle
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            cfg = InferenceConfig(
                pod5_path=Path(td) / "dummy.pod5",
                motif=MotifConfig(
                    motif="CCAGGC",
                    motif_offset=2,
                    reference_sequences=REFERENCE_SEQUENCES,
                ),
            )
            restored = pickle.loads(pickle.dumps(cfg))
            assert restored.motif.reference_sequences == REFERENCE_SEQUENCES


# ---------------------------------------------------------------------------
# Tests: motif searcher selection logic (mirrors inference.py wiring)
# ---------------------------------------------------------------------------


class TestMotifSearcherSelection:
    """Tests the searcher selection logic used in run_inference / run_bundle_inference."""

    def test_selects_reference_searcher_when_refs_available(self):
        """When reference_sequences is available, use fasta mode."""
        searcher = get_motif_searcher(
            mode="fasta" if REFERENCE_SEQUENCES else "bam",
            reference_sequences=REFERENCE_SEQUENCES,
            skip_indels=True,
            anchor="reference",
        )
        assert isinstance(searcher, ReferenceMotifSearcher)

    def test_selects_basecalled_searcher_when_refs_unavailable(self):
        """When reference_sequences is None, fall back to bam mode."""
        reference_sequences = None
        searcher = get_motif_searcher(
            mode="fasta" if reference_sequences else "bam",
            reference_sequences=reference_sequences,
        )
        assert isinstance(searcher, BasecalledMotifSearcher)

    def test_reference_searcher_with_motif_offset(self):
        """Motif offset is applied after motif search (not inside searcher)."""
        aln = _make_pysam_alignment(
            query_name="read_001",
            query_sequence="X" * 40,
            reference_name=REFERENCE_NAME,
            reference_start=0,
            cigartuples=[(0, 40)],
        )

        searcher = ReferenceMotifSearcher(
            reference_sequences=REFERENCE_SEQUENCES,
            skip_indels=True,
            anchor="reference",
        )
        motif_offset = 2  # Focus on 'A' in CCA (the aminoacylation site)
        raw_positions = searcher.find_motif_positions("read_001", "X" * 40, aln, "CCAGGC")
        positions = [m.position + motif_offset for m in raw_positions]
        # CCAGGC at position 20, offset 2 → focus base at 22
        assert positions == [22]


# ---------------------------------------------------------------------------
# Tests: debug statistics
# ---------------------------------------------------------------------------


class TestReferenceSearcherStats:
    """Tests for ReferenceMotifSearcher debug statistics."""

    def test_stats_count_successful(self):
        aln = _make_pysam_alignment(
            query_name="read_001",
            query_sequence="X" * 40,
            reference_name=REFERENCE_NAME,
            reference_start=0,
            cigartuples=[(0, 40)],
        )

        searcher = ReferenceMotifSearcher(
            reference_sequences=REFERENCE_SEQUENCES,
            skip_indels=True,
            debug=True,
        )
        searcher.find_motif_positions("read_001", "X" * 40, aln, "CCAGGC")
        stats = searcher.get_stats()
        assert stats["motifs_in_reference"] == 1
        assert stats["successful"] == 1
        assert stats["failed_cigar_mapping"] == 0
        assert stats["failed_indels"] == 0

    def test_stats_count_indel_failures(self):
        # Insertion inside motif region
        sequence = "ACGTACGTACGTACGTACGTCCAXGGCTTACGTACGTACGT"
        aln = _make_pysam_alignment(
            query_name="read_003",
            query_sequence=sequence,
            reference_name=REFERENCE_NAME,
            reference_start=0,
            cigartuples=[(0, 22), (1, 1), (0, 18)],
        )

        searcher = ReferenceMotifSearcher(
            reference_sequences=REFERENCE_SEQUENCES,
            skip_indels=True,
            debug=True,
        )
        searcher.find_motif_positions("read_003", sequence, aln, "CCAGGC")
        stats = searcher.get_stats()
        assert stats["motifs_in_reference"] == 1
        assert stats["failed_indels"] == 1
        assert stats["successful"] == 0

    def test_stats_reset(self):
        searcher = ReferenceMotifSearcher(
            reference_sequences=REFERENCE_SEQUENCES,
            skip_indels=True,
            debug=True,
        )
        aln = _make_mock_alignment(REFERENCE_NAME, 0, 40, [(0, 40)])
        searcher.find_motif_positions("read_001", "X" * 40, aln, "CCAGGC")
        searcher.reset_stats()
        stats = searcher.get_stats()
        assert all(v == 0 for v in stats.values())


# ---------------------------------------------------------------------------
# Tests: _write_prediction_tags
# ---------------------------------------------------------------------------


def _make_bare_alignment() -> pysam.AlignedSegment:
    """Create a minimal AlignedSegment for tag-writing tests."""
    aln = pysam.AlignedSegment(header=_BAM_HEADER)
    aln.query_name = "test_read"
    aln.query_sequence = "ACGT"
    aln.reference_id = 0
    aln.reference_start = 0
    aln.cigartuples = [(0, 4)]
    return aln


class TestWritePredictionTagsCompact:
    """Tests for compact uint8 tag encoding (default mode)."""

    def test_basic_tags_written(self):
        aln = _make_bare_alignment()
        _write_prediction_tags(
            aln,
            "Ala",
            0.93,
            "Ala,Gly,Met",
            [0.93, 0.05, 0.02],
            raw=False,
            min_confidence=0,
        )
        assert aln.get_tag("aa") == "Ala"
        assert aln.get_tag("pn") == "Ala,Gly,Met"
        # ac should be uint8
        ac = aln.get_tag("ac")
        assert isinstance(ac, int)
        assert ac == round(0.93 * 255)
        # am should be uint8 margin: 0.93 - 0.05 = 0.88
        am = aln.get_tag("am")
        assert isinstance(am, int)
        assert am == round(0.88 * 255)
        # pp should be uint8 array
        pp = list(aln.get_tag("pp"))
        assert len(pp) == 3
        assert all(isinstance(p, int) for p in pp)
        assert pp[0] == round(0.93 * 255)

    def test_pp_array_type(self):
        """pp tag should be a B:B (unsigned byte array) in compact mode."""
        aln = _make_bare_alignment()
        _write_prediction_tags(
            aln,
            "Gly",
            0.8,
            "Ala,Gly",
            [0.2, 0.8],
            raw=False,
            min_confidence=0,
        )
        pp = aln.get_tag("pp")
        assert isinstance(pp, array.array)


class TestWritePredictionTagsRaw:
    """Tests for raw float tag encoding (--raw mode)."""

    def test_raw_float_tags(self):
        aln = _make_bare_alignment()
        probs = [0.93, 0.05, 0.02]
        _write_prediction_tags(
            aln,
            "Ala",
            0.93,
            "Ala,Gly,Met",
            probs,
            raw=True,
            min_confidence=0,
        )
        assert aln.get_tag("aa") == "Ala"
        ac = aln.get_tag("ac")
        assert isinstance(ac, float)
        assert ac == pytest.approx(0.93)
        am = aln.get_tag("am")
        assert isinstance(am, float)
        assert am == pytest.approx(0.88)
        pp = list(aln.get_tag("pp"))
        assert len(pp) == 3
        assert pp == pytest.approx(probs, abs=1e-5)


class TestWritePredictionTagsMargin:
    """Tests for margin (am tag) computation."""

    def test_margin_two_classes(self):
        """Margin = max_prob - 2nd_prob for two-class case."""
        aln = _make_bare_alignment()
        _write_prediction_tags(
            aln,
            "Ala",
            0.7,
            "Ala,Gly",
            [0.7, 0.3],
            raw=True,
            min_confidence=0,
        )
        assert aln.get_tag("am") == pytest.approx(0.4)

    def test_margin_single_class(self):
        """Margin = 1.0 when only one class exists."""
        aln = _make_bare_alignment()
        _write_prediction_tags(
            aln,
            "Ala",
            1.0,
            "Ala",
            [1.0],
            raw=True,
            min_confidence=0,
        )
        assert aln.get_tag("am") == pytest.approx(1.0)

    def test_margin_equal_probs(self):
        """Margin = 0 when top two classes have identical probability."""
        aln = _make_bare_alignment()
        _write_prediction_tags(
            aln,
            "Ala",
            0.5,
            "Ala,Gly",
            [0.5, 0.5],
            raw=True,
            min_confidence=0,
        )
        assert aln.get_tag("am") == pytest.approx(0.0)

    def test_margin_uses_sorted_probs(self):
        """Margin uses the two highest probs regardless of ordering."""
        aln = _make_bare_alignment()
        # probs are not sorted by value — 2nd highest is 0.20 (Met), not 0.05 (Gly)
        _write_prediction_tags(
            aln,
            "Ala",
            0.75,
            "Ala,Gly,Met",
            [0.75, 0.05, 0.20],
            raw=True,
            min_confidence=0,
        )
        assert aln.get_tag("am") == pytest.approx(0.55)

    def test_margin_compact_roundtrip(self):
        """Compact uint8 margin survives encode/decode within 1/255 tolerance."""
        aln = _make_bare_alignment()
        _write_prediction_tags(
            aln,
            "Ala",
            0.85,
            "Ala,Gly",
            [0.85, 0.15],
            raw=False,
            min_confidence=0,
        )
        am = aln.get_tag("am")
        assert abs(am / 255.0 - 0.70) < 1.5 / 255.0


class TestWritePredictionTagsMinConfidence:
    """Tests for --min-confidence threshold gating."""

    def test_above_threshold_is_called(self):
        aln = _make_bare_alignment()
        # conf=0.9 → uint8=230, threshold=200
        _write_prediction_tags(
            aln,
            "Ala",
            0.9,
            "Ala,Gly",
            [0.9, 0.1],
            raw=False,
            min_confidence=200,
        )
        assert aln.get_tag("aa") == "Ala"
        # ac should encode the actual confidence
        assert aln.get_tag("ac") == round(0.9 * 255)

    def test_below_threshold_is_unc(self):
        aln = _make_bare_alignment()
        # conf=0.6 → uint8=153, threshold=200
        _write_prediction_tags(
            aln,
            "Ala",
            0.6,
            "Ala,Gly",
            [0.6, 0.4],
            raw=False,
            min_confidence=200,
        )
        assert aln.get_tag("aa") == "unc"
        # ac keeps the winning class probability; it is not inverted
        assert aln.get_tag("ac") == round(0.6 * 255)

    def test_unc_raw_mode(self):
        """In raw mode, filtered reads still report the winning probability."""
        aln = _make_bare_alignment()
        _write_prediction_tags(
            aln,
            "Met",
            0.3,
            "Met,Ile",
            [0.3, 0.7],
            raw=True,
            min_confidence=200,
        )
        assert aln.get_tag("aa") == "unc"
        assert aln.get_tag("ac") == pytest.approx(0.3)

    def test_below_threshold_multiclass_ac_is_not_inverted(self):
        """Regression for #139.

        With more than two classes, 1-conf is not the probability of anything.
        A filtered 5-class read must not report a *higher* ac than its own
        winning probability, or `ac` becomes unfilterable.
        """
        aln = _make_bare_alignment()
        probs = [0.4, 0.3, 0.15, 0.1, 0.05]
        _write_prediction_tags(
            aln,
            "ClassA",
            0.4,
            "ClassA,ClassB,ClassC,ClassD,ClassE",
            probs,
            raw=True,
            min_confidence=200,
        )
        assert aln.get_tag("aa") == "unc"
        assert aln.get_tag("ac") == pytest.approx(0.4)

    def test_threshold_zero_passes_all(self):
        """min_confidence=0 means every read is called."""
        aln = _make_bare_alignment()
        _write_prediction_tags(
            aln,
            "Gly",
            0.01,
            "Gly,Ala",
            [0.01, 0.99],
            raw=False,
            min_confidence=0,
        )
        assert aln.get_tag("aa") == "Gly"


class TestWritePredictionTagsMinMargin:
    """Tests for --min-margin threshold gating."""

    def test_above_margin_threshold_is_called(self):
        aln = _make_bare_alignment()
        # margin = 0.9 - 0.1 = 0.8 → uint8=204, threshold=128
        _write_prediction_tags(
            aln,
            "Ala",
            0.9,
            "Ala,Gly",
            [0.9, 0.1],
            raw=False,
            min_confidence=0,
            min_margin=128,
        )
        assert aln.get_tag("aa") == "Ala"

    def test_below_margin_threshold_is_unc(self):
        aln = _make_bare_alignment()
        # margin = 0.55 - 0.45 = 0.1 → uint8=26, threshold=128
        _write_prediction_tags(
            aln,
            "Ala",
            0.55,
            "Ala,Gly",
            [0.55, 0.45],
            raw=False,
            min_confidence=0,
            min_margin=128,
        )
        assert aln.get_tag("aa") == "unc"

    def test_margin_threshold_zero_passes_all(self):
        aln = _make_bare_alignment()
        _write_prediction_tags(
            aln,
            "Met",
            0.51,
            "Met,Ile",
            [0.51, 0.49],
            raw=False,
            min_confidence=0,
            min_margin=0,
        )
        assert aln.get_tag("aa") == "Met"


class TestWritePredictionTagsJunctionIndel:
    """Tests for ``ji``/``jm`` tags and --abstain-on-junction-indel (issue #282)."""

    def test_junction_tags_written_when_measured(self):
        aln = _make_bare_alignment()
        _write_prediction_tags(
            aln,
            "Ala",
            0.9,
            "Ala,Gly",
            [0.9, 0.1],
            raw=False,
            min_confidence=0,
            junction_indel=1,
            junction_mapped=True,
        )
        assert aln.get_tag("ji") == 1
        assert aln.get_tag("jm") == 1

    def test_junction_tags_absent_when_not_measured(self):
        aln = _make_bare_alignment()
        _write_prediction_tags(
            aln,
            "Ala",
            0.9,
            "Ala,Gly",
            [0.9, 0.1],
            raw=False,
            min_confidence=0,
        )
        assert not aln.has_tag("ji")
        assert not aln.has_tag("jm")

    def test_abstain_flag_off_uses_plain_margin_gate_regardless_of_junction(self):
        """Default (flag off): unaffected by junction_indel -- existing behavior."""
        aln = _make_bare_alignment()
        # margin = 0.1 uint8=26 < threshold 128, and junction is disrupted --
        # would fail either way, but this pins that the flag isn't required
        # for the plain --min-margin gate to keep working.
        _write_prediction_tags(
            aln,
            "Ala",
            0.55,
            "Ala,Gly",
            [0.55, 0.45],
            raw=False,
            min_confidence=0,
            min_margin=128,
            junction_indel=1,
            junction_mapped=True,
        )
        assert aln.get_tag("aa") == "unc"

    def test_abstain_flag_abstains_on_disrupted_junction_below_margin(self):
        aln = _make_bare_alignment()
        _write_prediction_tags(
            aln,
            "Ala",
            0.55,
            "Ala,Gly",
            [0.55, 0.45],  # margin uint8 = 26
            raw=False,
            min_confidence=0,
            min_margin=128,
            junction_indel=1,
            junction_mapped=True,
            abstain_on_junction_indel=True,
        )
        assert aln.get_tag("aa") == "unc"

    def test_abstain_flag_abstains_on_unmapped_junction_below_margin(self):
        """junction_mapped=False (the measurement itself failed) counts as disrupted."""
        aln = _make_bare_alignment()
        _write_prediction_tags(
            aln,
            "Ala",
            0.55,
            "Ala,Gly",
            [0.55, 0.45],
            raw=False,
            min_confidence=0,
            min_margin=128,
            junction_indel=0,
            junction_mapped=False,
            abstain_on_junction_indel=True,
        )
        assert aln.get_tag("aa") == "unc"

    def test_abstain_flag_bypasses_margin_gate_when_junction_is_intact(self):
        """An intact junction (indel 0, mapped) skips the margin check entirely."""
        aln = _make_bare_alignment()
        _write_prediction_tags(
            aln,
            "Ala",
            0.55,
            "Ala,Gly",
            [0.55, 0.45],  # margin uint8 = 26, well below 128
            raw=False,
            min_confidence=0,
            min_margin=128,
            junction_indel=0,
            junction_mapped=True,
            abstain_on_junction_indel=True,
        )
        assert aln.get_tag("aa") == "Ala"

    def test_abstain_flag_still_honors_min_confidence(self):
        """min_confidence is independent of the junction-aware margin gate."""
        aln = _make_bare_alignment()
        _write_prediction_tags(
            aln,
            "Ala",
            0.4,  # ac uint8 = 102, below threshold 128
            "Ala,Gly",
            [0.9, 0.1],  # margin well above min_margin, junction intact
            raw=False,
            min_confidence=128,
            min_margin=0,
            junction_indel=0,
            junction_mapped=True,
            abstain_on_junction_indel=True,
        )
        assert aln.get_tag("aa") == "unc"


class TestWritePredictionTagsCombinedThresholds:
    """Tests for combined --min-confidence + --min-margin gating."""

    def test_passes_both_thresholds(self):
        aln = _make_bare_alignment()
        # conf=0.95 → uint8=242, margin=0.90 → uint8=230
        _write_prediction_tags(
            aln,
            "Ala",
            0.95,
            "Ala,Gly",
            [0.95, 0.05],
            raw=False,
            min_confidence=200,
            min_margin=200,
        )
        assert aln.get_tag("aa") == "Ala"

    def test_fails_confidence_passes_margin(self):
        aln = _make_bare_alignment()
        # conf=0.6 → uint8=153, margin=0.5 → uint8=128
        _write_prediction_tags(
            aln,
            "Ala",
            0.6,
            "Ala,Gly",
            [0.6, 0.1],
            raw=False,
            min_confidence=200,
            min_margin=50,
        )
        assert aln.get_tag("aa") == "unc"

    def test_passes_confidence_fails_margin(self):
        aln = _make_bare_alignment()
        # conf=0.55 → uint8=140, margin=0.1 → uint8=26
        _write_prediction_tags(
            aln,
            "Ala",
            0.55,
            "Ala,Gly",
            [0.55, 0.45],
            raw=False,
            min_confidence=100,
            min_margin=128,
        )
        assert aln.get_tag("aa") == "unc"

    def test_fails_both_thresholds(self):
        aln = _make_bare_alignment()
        _write_prediction_tags(
            aln,
            "Ala",
            0.4,
            "Ala,Gly",
            [0.4, 0.6],
            raw=False,
            min_confidence=200,
            min_margin=200,
        )
        assert aln.get_tag("aa") == "unc"

    def test_unc_still_writes_all_tags(self):
        """Even when unc, all 5 tags (aa, ac, am, pn, pp) are written."""
        aln = _make_bare_alignment()
        _write_prediction_tags(
            aln,
            "Ala",
            0.4,
            "Ala,Gly,Met",
            [0.4, 0.35, 0.25],
            raw=False,
            min_confidence=255,
            min_margin=255,
        )
        assert aln.get_tag("aa") == "unc"
        assert aln.has_tag("ac")
        assert aln.has_tag("am")
        assert aln.has_tag("pn")
        assert aln.has_tag("pp")
        # pp preserves the full distribution
        pp = list(aln.get_tag("pp"))
        assert len(pp) == 3


# ---------------------------------------------------------------------------
# Integration tests: run_inference / run_bundle_inference → output BAM tags
#
# Uses 20-read tRNA fixtures (AlaRS IVC) with CCAGGC motif and reference FASTA.
# Models are randomly initialized — outputs are garbage, but we verify that
# tags are written correctly, thresholds gate properly, and encodings work.
# ---------------------------------------------------------------------------

# Shared model architecture config (small, fast)
_ARCH_CONFIG = {
    "signal_len": 400,
    "kmer_len": 11,
    "num_features": 9,
    "conv_channels": [4, 16, 64],
    "lstm_hidden": 32,
    "dropout": 0.0,
    "refine_signal_map": False,
    "seq_encoding": "base_onehot",
}

# Keys in _ARCH_CONFIG that are config-level, not model constructor args
_NON_MODEL_KEYS = {"motif", "motif_offset", "model_name", "refine_signal_map", "seq_encoding"}


def _model_kwargs():
    """Filter _ARCH_CONFIG to only model constructor kwargs."""
    return {k: v for k, v in _ARCH_CONFIG.items() if k not in _NON_MODEL_KEYS}


def _create_multiclass_bundle(tmp_path, class_names, *, refine=False):
    """Create a multiclass bundle with a randomly initialized model.

    ``refine=True`` turns signal-map refinement on (so chunks carry a
    ``signal_residual`` and 12 feature channels) while the model stays
    1-channel: the issue #456 shape.
    """
    from leech.models import get_model

    num_out = len(class_names)
    arch = dict(_ARCH_CONFIG)
    if refine:
        arch.update(refine_signal_map=True, num_features=12)
    model = get_model(
        "ConvLSTMDwell",
        num_out=num_out,
        **{k: v for k, v in arch.items() if k not in _NON_MODEL_KEYS},
    )

    config = {
        "model_name": "ConvLSTMDwell",
        **arch,
        "num_out": num_out,
        "motif": "CCAGGC",
        "motif_offset": 2,
    }
    label_map = {name: i for i, name in enumerate(class_names)}
    bundle = {
        "metadata": {
            "format_version": 1,
            "bundle_version": "0.0.1-test",
            "architecture": "ConvLSTMDwell",
            "comparison_type": "multiclass",
            "num_classes": num_out,
            "label_map": label_map,
            "pairs": list(label_map.values()),
        },
        "config": config,
        "model": {"state_dict": model.state_dict()},
    }
    bundle_path = tmp_path / "mc_bundle.pt"
    torch.save(bundle, bundle_path)
    return bundle_path


def _create_pairwise_bundle(tmp_path, pair_names, motif="CCAGGC", motif_offset=2):
    """Create a pairwise bundle with randomly initialized models."""
    import json

    from leech.bundling import create_bundle
    from leech.models import get_model

    model_dirs = {}
    config = {
        "model_name": "ConvLSTMDwell",
        **_ARCH_CONFIG,
        "motif": motif,
        "motif_offset": motif_offset,
    }
    for pair in pair_names:
        pair_dir = tmp_path / "pw_models" / pair
        pair_dir.mkdir(parents=True)
        with open(pair_dir / "config.json", "w") as f:
            json.dump(config, f)
        model = get_model("ConvLSTMDwell", **_model_kwargs())
        torch.save({"model_state_dict": model.state_dict()}, pair_dir / "model_best.pt")
        model_dirs[pair] = pair_dir

    bundle_path = tmp_path / "pw_bundle.pt"
    create_bundle(model_dirs, bundle_path, "pairwise", "0.0.1-test")
    return bundle_path


def _write_wide_dwell_template(tmp_path, *, motif_offset=2, name="wide_dwell_template.tsv"):
    """A dwell-template TSV covering the full ``[-8, 8]`` stored window used
    by the issue #376 tests below, with a distinct value at every position
    for both AAs (``base + position``) -- so any column misalignment
    (issue #376's pool path narrowed a chunk's features, with no template,
    then appended the template afterward keyed to the *stored* window's
    origin, off by ``(-kmer_context + dwell_offset) - feature_start``
    columns) changes the looked-up ratio rather than coincidentally landing
    on the same value or falling outside the table.
    """
    lines = [f"# motif_offset: {motif_offset}", "aa\tposition\tdwell_mean"]
    for aa, base in [("Ala", 10.0), ("Gly", 20.0)]:
        for pos in range(-8, 9):
            lines.append(f"{aa}\t{pos}\t{base + pos}")
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n")
    return path


def _create_pairwise_bundle_with_template(
    tmp_path,
    pair_names,
    table_path,
    *,
    feature_start=None,
    feature_end=None,
    dwell_offset=0,
    name="pw_tmpl_bundle.pt",
):
    """A pairwise bundle carrying a ``dwell_template_table`` and, optionally,
    a stored feature window wider than ``kmer_len`` -- the shape
    ``run_bundle_inference``'s mp.Pool path (issue #376) needs to expose its
    narrow-then-append bug. Manual bundle dict, same pattern as
    ``_create_multiclass_bundle``, rather than ``create_bundle``'s on-disk
    model-dir plumbing (which this doesn't need: no Platt/arch-match checks
    are exercised here).
    """
    from leech.models import get_model

    num_features = _ARCH_CONFIG["num_features"] + 2  # + 2 template AA channels (Ala, Gly)
    config = {
        "model_name": "ConvLSTMDwell",
        **_ARCH_CONFIG,
        "num_features": num_features,
        "motif": "CCAGGC",
        "motif_offset": 2,
        "dwell_template_table": str(table_path),
        "dwell_offset": dwell_offset,
    }
    if feature_start is not None:
        config["feature_start"] = feature_start
    if feature_end is not None:
        config["feature_end"] = feature_end

    models_dict = {}
    for pair in pair_names:
        model = get_model("ConvLSTMDwell", **{**_model_kwargs(), "num_features": num_features})
        models_dict[pair] = {"state_dict": model.state_dict()}

    bundle = {
        "metadata": {
            "format_version": 1,
            "bundle_version": "0.0.1-test",
            "architecture": "ConvLSTMDwell",
            "comparison_type": "pairwise",
            "num_models": len(models_dict),
            "pairs": pair_names,
        },
        "config": config,
        "models": models_dict,
    }
    bundle_path = tmp_path / name
    torch.save(bundle, bundle_path)
    return bundle_path


# Driver for TestBundleExtractionPathParity's template test, same shape and
# same reason as _WORKER_PATH_DRIVER below: runs `--workers 2` FIRST, in one
# subprocess, because forking an mp.Pool after the sequential path's own
# thread pools/torch CPU use in the same process can hang (issue #308).
#
# `raw=True` -- comparing the float `pp` probability vector, not the
# rounded/argmax `aa`/`ac` tags -- is deliberate: with only 3 pairwise models
# voting naively over 20 reads, a wrong (but merely shifted) feature array
# often still rounds to the same winning class and the same uint8 confidence,
# so the coarse tags coincidentally agreed even on the unfixed code.
_BUNDLE_WORKER_PATH_TEMPLATE_DRIVER = """
import json, sys
from pathlib import Path
import pysam
from leech.inference import run_bundle_inference

bundle, pod5, bam, ref, workdir = sys.argv[1:6]
work = Path(workdir)


def dump(path):
    with pysam.AlignmentFile(str(path), "rb") as f:
        return {
            r.query_name: list(r.get_tag("pp"))
            for r in f
            if r.has_tag("pp")
        }


for workers in (2, 0):
    out_bam = work / ("bw%d.bam" % workers)
    run_bundle_inference(
        bundle_path=Path(bundle),
        pod5_path=Path(pod5),
        bam_path=Path(bam),
        output_path=out_bam,
        device="cpu",
        batch_size=8,
        reverse_signal=True,
        reference_fasta=Path(ref),
        num_workers=workers,
        backend="python",
        raw=True,
    )
    (work / ("bw%d.json" % workers)).write_text(json.dumps(dump(out_bam), sort_keys=True))
"""


def _run_multiclass_inference(tmp_path, class_names, *, raw=False, min_confidence=0, min_margin=0):
    """Run multiclass inference on tRNA fixtures and return output reads."""
    from leech.bundling import load_model_from_multiclass_bundle
    from leech.inference import run_inference

    bundle_path = _create_multiclass_bundle(tmp_path, class_names)
    model, config = load_model_from_multiclass_bundle(bundle_path, device="cpu")

    output_bam = tmp_path / "out.bam"
    run_inference(
        model_and_config=(model, config),
        pod5_path=TRNA_POD5,
        bam_path=TRNA_BAM,
        output_path=output_bam,
        device="cpu",
        batch_size=64,
        reverse_signal=True,  # RNA data
        reference_fasta=TRNA_REF,
        raw=raw,
        min_confidence=min_confidence,
        min_margin=min_margin,
    )

    with pysam.AlignmentFile(str(output_bam), "rb") as bam:
        return list(bam)


@pytest.mark.skipif(not TRNA_FIXTURES_AVAILABLE, reason="tRNA fixtures not available")
class TestRunInferenceTagsIntegration:
    """Integration: run_inference (multiclass) on tRNA fixtures → verify output BAM tags."""

    CLASS_NAMES = ["Ala", "Gly", "Met"]

    def test_all_five_tags_written(self, tmp_path):
        """Every predicted read has aa, ac, am, pn, pp tags."""
        reads = _run_multiclass_inference(tmp_path, self.CLASS_NAMES)
        tagged = [r for r in reads if r.has_tag("aa")]
        assert len(tagged) > 0, "No reads were tagged"
        for read in tagged:
            assert read.has_tag("ac"), f"Missing ac on {read.query_name}"
            assert read.has_tag("am"), f"Missing am on {read.query_name}"
            assert read.has_tag("pn"), f"Missing pn on {read.query_name}"
            assert read.has_tag("pp"), f"Missing pp on {read.query_name}"

    def test_compact_encoding_types(self, tmp_path):
        """Compact mode writes uint8 for ac/am/pp."""
        reads = _run_multiclass_inference(tmp_path, self.CLASS_NAMES, raw=False)
        tagged = [r for r in reads if r.has_tag("aa")]
        read = tagged[0]
        assert isinstance(read.get_tag("ac"), int)
        assert isinstance(read.get_tag("am"), int)
        assert 0 <= read.get_tag("ac") <= 255
        assert 0 <= read.get_tag("am") <= 255
        pp = read.get_tag("pp")
        assert isinstance(pp, array.array)
        assert all(0 <= p <= 255 for p in pp)

    def test_raw_encoding_types(self, tmp_path):
        """Raw mode writes floats for ac/am/pp."""
        reads = _run_multiclass_inference(tmp_path, self.CLASS_NAMES, raw=True)
        tagged = [r for r in reads if r.has_tag("aa")]
        read = tagged[0]
        assert isinstance(read.get_tag("ac"), float)
        assert isinstance(read.get_tag("am"), float)

    def test_pn_matches_pp_length(self, tmp_path):
        """pn class count matches pp probability count."""
        reads = _run_multiclass_inference(tmp_path, self.CLASS_NAMES)
        tagged = [r for r in reads if r.has_tag("aa")]
        for read in tagged:
            pn = read.get_tag("pn").split(",")
            pp = list(read.get_tag("pp"))
            assert len(pn) == len(pp) == len(self.CLASS_NAMES)

    def test_aa_is_valid_class_or_unc(self, tmp_path):
        """aa tag is one of the class names or 'unc'."""
        reads = _run_multiclass_inference(tmp_path, self.CLASS_NAMES)
        valid = set(self.CLASS_NAMES) | {"unc"}
        for read in reads:
            if read.has_tag("aa"):
                assert read.get_tag("aa") in valid

    def test_min_confidence_gates_to_unc(self, tmp_path):
        """With min_confidence=255, all reads should be 'unc'."""
        reads = _run_multiclass_inference(tmp_path, self.CLASS_NAMES, min_confidence=255)
        tagged = [r for r in reads if r.has_tag("aa")]
        assert len(tagged) > 0
        for read in tagged:
            assert read.get_tag("aa") == "unc"

    def test_min_margin_gates_to_unc(self, tmp_path):
        """With min_margin=255, all reads should be 'unc'."""
        reads = _run_multiclass_inference(tmp_path, self.CLASS_NAMES, min_margin=255)
        tagged = [r for r in reads if r.has_tag("aa")]
        assert len(tagged) > 0
        for read in tagged:
            assert read.get_tag("aa") == "unc"

    def test_ac_is_independent_of_threshold(self, tmp_path):
        """ac reports max_prob whether or not the read passed (#139).

        Previously a filtered read got 1-max_prob, so `ac` meant different
        things depending on the `aa` tag and could not be filtered on directly.
        """
        from leech.bundling import load_model_from_multiclass_bundle
        from leech.inference import run_inference

        # Use ONE bundle for both runs so same model weights → same predictions
        bundle_path = _create_multiclass_bundle(tmp_path, self.CLASS_NAMES)
        model, config = load_model_from_multiclass_bundle(bundle_path, device="cpu")

        def _run(subdir, min_confidence):
            d = tmp_path / subdir
            d.mkdir()
            out = d / "out.bam"
            run_inference(
                model_and_config=(model, config),
                pod5_path=TRNA_POD5,
                bam_path=TRNA_BAM,
                output_path=out,
                device="cpu",
                batch_size=64,
                reverse_signal=True,
                reference_fasta=TRNA_REF,
                raw=True,
                min_confidence=min_confidence,
            )
            with pysam.AlignmentFile(str(out), "rb") as bam:
                return {r.query_name: r for r in bam if r.has_tag("aa")}

        filtered_by_id = _run("filtered", min_confidence=255)
        called_by_id = _run("called", min_confidence=0)
        common = set(filtered_by_id) & set(called_by_id)
        assert len(common) > 0

        for rid in list(common)[:5]:
            filtered, called = filtered_by_id[rid], called_by_id[rid]
            assert filtered.get_tag("aa") == "unc"
            assert called.get_tag("aa") != "unc"
            # Same weights, same read -> same confidence regardless of threshold
            assert filtered.get_tag("ac") == pytest.approx(called.get_tag("ac"), abs=1e-5)
            # ...and it matches the winning class probability in pp
            assert filtered.get_tag("ac") == pytest.approx(max(filtered.get_tag("pp")), abs=1e-5)

    def test_margin_consistency(self, tmp_path):
        """Margin am = max_prob - 2nd_prob, verified against pp distribution."""
        reads = _run_multiclass_inference(tmp_path, self.CLASS_NAMES, raw=True)
        tagged = [r for r in reads if r.has_tag("aa")]
        for read in tagged[:5]:
            pp = sorted(read.get_tag("pp"), reverse=True)
            expected_margin = pp[0] - pp[1] if len(pp) > 1 else 1.0
            assert read.get_tag("am") == pytest.approx(expected_margin, abs=1e-5)

    def test_abstain_on_junction_indel_raises_for_a_binary_model(self, tmp_path):
        """The flag gates the multiclass 'aa' call; a binary/pairwise model's
        MP/ML tags have no equivalent for it to plug into (issue #282)."""
        from leech.bundling import load_model_from_bundle
        from leech.inference import run_inference

        bundle_path = _create_pairwise_bundle(tmp_path, ["Ala_Gly"])
        model, config = load_model_from_bundle(bundle_path, "Ala_Gly", device="cpu")

        with pytest.raises(RuntimeError, match="only supported for multiclass"):
            run_inference(
                model_and_config=(model, config),
                pod5_path=TRNA_POD5,
                bam_path=TRNA_BAM,
                output_path=tmp_path / "out.bam",
                device="cpu",
                batch_size=64,
                reverse_signal=True,
                reference_fasta=TRNA_REF,
                abstain_on_junction_indel=True,
            )


@pytest.mark.skipif(not TRNA_FIXTURES_AVAILABLE, reason="tRNA fixtures not available")
class TestRunBundleInferenceTagsIntegration:
    """Integration: run_bundle_inference (pairwise) on tRNA fixtures → verify output tags."""

    PAIR_NAMES = ["Ala_Gly", "Ala_Met", "Gly_Met"]

    def test_pairwise_bundle_writes_all_tags(self, tmp_path):
        """Pairwise bundle writes aa, ac, am, pn, pp on every predicted read."""
        from leech.inference import run_bundle_inference

        bundle_path = _create_pairwise_bundle(tmp_path, self.PAIR_NAMES)
        output_bam = tmp_path / "pw_out.bam"
        run_bundle_inference(
            bundle_path=bundle_path,
            pod5_path=TRNA_POD5,
            bam_path=TRNA_BAM,
            output_path=output_bam,
            device="cpu",
            batch_size=64,
            reverse_signal=True,
            reference_fasta=TRNA_REF,
            raw=False,
            min_confidence=0,
            min_margin=0,
        )

        with pysam.AlignmentFile(str(output_bam), "rb") as bam:
            tagged = [r for r in bam if r.has_tag("aa")]
        assert len(tagged) > 0
        for read in tagged:
            assert read.has_tag("ac")
            assert read.has_tag("am")
            assert read.has_tag("pn")
            assert read.has_tag("pp")
            pn = read.get_tag("pn").split(",")
            assert len(pn) == len(self.PAIR_NAMES)

    def test_pairwise_bundle_min_confidence_unc(self, tmp_path):
        """Pairwise bundle respects min_confidence threshold."""
        from leech.inference import run_bundle_inference

        bundle_path = _create_pairwise_bundle(tmp_path, self.PAIR_NAMES)
        output_bam = tmp_path / "pw_unc.bam"
        run_bundle_inference(
            bundle_path=bundle_path,
            pod5_path=TRNA_POD5,
            bam_path=TRNA_BAM,
            output_path=output_bam,
            device="cpu",
            batch_size=64,
            reverse_signal=True,
            reference_fasta=TRNA_REF,
            min_confidence=255,
        )

        with pysam.AlignmentFile(str(output_bam), "rb") as bam:
            tagged = [r for r in bam if r.has_tag("aa")]
        assert len(tagged) > 0
        assert all(r.get_tag("aa") == "unc" for r in tagged)


@pytest.mark.skipif(not TRNA_FIXTURES_AVAILABLE, reason="tRNA fixtures not available")
class TestBundleExtractionPathParity:
    """``run_bundle_inference``'s three extraction paths (Rust, parallel,
    serial) now share one accumulator, one ``GpuBatchRunner`` and one
    ``BundleScorer`` (issue #268) -- so whichever path extracted the chunks,
    the predictions must agree. Before this, only the serial path was
    exercised by any test here."""

    PAIR_NAMES = ["Ala_Gly", "Ala_Met", "Gly_Met"]

    def _predict(self, tmp_path, bundle_path, name, *, backend, num_workers=0):
        from leech.inference import run_bundle_inference

        out = tmp_path / f"{name}.bam"
        run_bundle_inference(
            bundle_path=bundle_path,
            pod5_path=TRNA_POD5,
            bam_path=TRNA_BAM,
            output_path=out,
            device="cpu",
            batch_size=8,
            reverse_signal=True,
            reference_fasta=TRNA_REF,
            num_workers=num_workers,
            backend=backend,
        )
        with pysam.AlignmentFile(str(out), "rb") as bam:
            return {
                r.query_name: (r.get_tag("aa"), r.get_tag("ac")) for r in bam if r.has_tag("aa")
            }

    def test_rust_path_writes_tags(self, tmp_path):
        """``run_bundle_inference`` on the Rust monolithic extraction path,
        the default for any run with leech_core installed and no explicit
        --backend -- previously untested here."""
        pytest.importorskip("leech_core")
        bundle_path = _create_pairwise_bundle(tmp_path, self.PAIR_NAMES)
        rust_predicted = self._predict(tmp_path, bundle_path, "rust", backend="rust")
        assert rust_predicted

    # Longer than pyproject.toml's global 120s: the subprocess.run(...,
    # timeout=120) below is this test's own hang guard for the exact #308
    # deadlock, and must be the one to fire (raising subprocess.TimeoutExpired
    # with a clean assertion message) rather than racing the global per-test
    # timeout, which would instead kill the whole pytest process via
    # os._exit() before the subprocess's own timeout could report cleanly.
    @pytest.mark.timeout(150)
    def test_parallel_path_alone_writes_tags(self, tmp_path):
        """``num_workers > 0`` (mp.Pool, always Python extraction) --
        previously untested here (all prior bundle tests ran serial only).

        Runs in a **fresh subprocess**, deliberately, not in-process --
        same fork-after-native-threads hazard `test_parallel_prep.py`'s
        ``TestPrepareTrainingDataParallel::test_python_backend_real_pool_matches_rust_chunk_set``
        documents for the Rust/rayon case (#275, #307), except the thread
        pool here is libtorch's: by the time this test class runs in the
        full suite, many earlier tests have already run real CPU inference,
        so forking `mp.Pool` in-process hangs (confirmed: it does not hang
        run alone or early in a session, only after prior torch CPU use --
        this actually hung PR #308's CI for ~55 minutes before being caught).
        A brand new interpreter has never touched torch, so it forks safely.
        """
        import subprocess
        import sys
        from pathlib import Path

        bundle_path = _create_pairwise_bundle(tmp_path, self.PAIR_NAMES)
        out = tmp_path / "parallel.bam"
        script = f"""
import pysam
from pathlib import Path
from leech.inference import run_bundle_inference

run_bundle_inference(
    bundle_path=Path({str(bundle_path)!r}),
    pod5_path=Path({str(TRNA_POD5)!r}),
    bam_path=Path({str(TRNA_BAM)!r}),
    output_path=Path({str(out)!r}),
    device="cpu",
    batch_size=8,
    reverse_signal=True,
    reference_fasta=Path({str(TRNA_REF)!r}),
    num_workers=2,
    backend="python",
)
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=Path(__file__).parent.parent,
        )
        assert result.returncode == 0, (
            f"subprocess failed (rc={result.returncode}):\n"
            f"stdout={result.stdout}\nstderr={result.stderr}"
        )
        with pysam.AlignmentFile(str(out), "rb") as bam:
            parallel = {r.query_name: r.get_tag("aa") for r in bam if r.has_tag("aa")}
        assert parallel

    def test_rust_path_matches_serial_python_path(self, tmp_path):
        """The Rust and Python extraction paths must agree, same as
        ``TestExtractionPathParity.test_rust_and_python_extraction_agree``
        does for single-model predict."""
        pytest.importorskip("leech_core")
        bundle_path = _create_pairwise_bundle(tmp_path, self.PAIR_NAMES)
        serial = self._predict(tmp_path, bundle_path, "py2", backend="python")
        rust = self._predict(tmp_path, bundle_path, "rs2", backend="rust")
        assert serial
        assert rust == serial

    @pytest.mark.timeout(150)
    def test_parallel_path_matches_serial_with_template_and_narrowing(self, tmp_path):
        """Issue #376: ``run_bundle_inference``'s own mp.Pool path (the
        bundle mirror of ``run_inference``'s bug) must apply a bundle's
        ``dwell_template_table`` inside the worker, before narrowing to the
        model's k-mer window -- the order training and the serial path
        (``chunks_for_read``) both use. Needs a stored feature window wider
        than ``kmer_len`` (``feature_start=-8``, ``feature_end=8`` vs
        ``kmer_len=11``) plus a nonzero ``dwell_offset=2``: at the default
        feature window (== the k-mer window, no narrowing needed) the buggy
        post-hoc append and the fixed in-worker append are keyed to the same
        origin and agree by coincidence.

        Runs in a fresh subprocess for the same reason
        ``test_parallel_path_alone_writes_tags`` does: forking ``mp.Pool``
        after prior in-process torch CPU use can hang.
        """
        import json
        import subprocess
        import sys

        table_path = _write_wide_dwell_template(tmp_path)
        bundle_path = _create_pairwise_bundle_with_template(
            tmp_path,
            self.PAIR_NAMES,
            table_path,
            feature_start=-8,
            feature_end=8,
            dwell_offset=2,
        )
        subprocess.run(
            [
                sys.executable,
                "-c",
                _BUNDLE_WORKER_PATH_TEMPLATE_DRIVER,
                str(bundle_path),
                str(TRNA_POD5),
                str(TRNA_BAM),
                str(TRNA_REF),
                str(tmp_path),
            ],
            check=True,
            timeout=900,
        )
        parallel = json.loads((tmp_path / "bw2.json").read_text())
        serial = json.loads((tmp_path / "bw0.json").read_text())
        assert serial
        assert parallel == serial


# ---------------------------------------------------------------------------
# BatchAccumulator: the one batching state machine (was written three times —
# multiprocessing workers and threaded Rust in single.py, and bundle.py)
# ---------------------------------------------------------------------------


class TestBatchAccumulator:
    """Unit tests for leech.inference.helpers.BatchAccumulator."""

    @staticmethod
    def _recording_accumulator(batch_size):
        from leech.inference.helpers import BatchAccumulator

        flushed = []

        def flush(sigs, seqs, feats, meta):
            flushed.append((sigs, seqs, feats, meta))

        return BatchAccumulator(batch_size, flush), flushed

    def test_flushes_exactly_at_batch_size(self):
        acc, flushed = self._recording_accumulator(3)
        for i in range(7):
            acc.add(f"s{i}", f"q{i}", f"f{i}", ("r", i))
        # 7 chunks, batch 3 -> two full flushes, one chunk still buffered
        assert [len(b[0]) for b in flushed] == [3, 3]
        assert len(acc) == 1
        acc.flush()
        assert [len(b[0]) for b in flushed] == [3, 3, 1]
        assert len(acc) == 0

    def test_buffers_stay_parallel(self):
        acc, flushed = self._recording_accumulator(2)
        acc.add("s0", "q0", None, ("r0", 0))
        acc.add("s1", "q1", "f1", ("r1", 1))
        sigs, seqs, feats, meta = flushed[0]
        assert sigs == ["s0", "s1"]
        assert seqs == ["q0", "q1"]
        assert feats == [None, "f1"]
        assert meta == [("r0", 0), ("r1", 1)]

    def test_flush_is_a_noop_when_empty(self):
        acc, flushed = self._recording_accumulator(4)
        acc.flush()
        acc.flush()
        assert flushed == []

    def test_flush_detaches_the_buffers(self):
        """The GPU thread keeps the flushed lists while extraction refills."""
        acc, flushed = self._recording_accumulator(2)
        acc.add("s0", "q0", "f0", ("r0", 0))
        acc.add("s1", "q1", "f1", ("r1", 1))
        held = flushed[0]
        acc.add("s2", "q2", "f2", ("r2", 2))
        # Appending after the flush must not mutate what the callback was given.
        assert held[0] == ["s0", "s1"]
        assert acc.signals == ["s2"]

    def test_add_flushes_when_batch_size_is_one(self):
        acc, flushed = self._recording_accumulator(1)
        acc.add("s0", "q0", "f0", ("r0", 0))
        assert [len(b[0]) for b in flushed] == [1]
        assert len(acc) == 0


# ---------------------------------------------------------------------------
# _stack_to_device: pinned staging buffers for the host->device batch copy
# ---------------------------------------------------------------------------


class TestStackToDevice:
    """The pinned staging path must return exactly what the pageable one did."""

    @staticmethod
    def _batch(n, shape, seed):
        import numpy as np

        rng = np.random.default_rng(seed)
        return [rng.standard_normal(shape, dtype=np.float32) for _ in range(n)]

    def test_cpu_matches_plain_stack(self):
        import numpy as np

        from leech.inference.helpers import _stack_to_device

        arrays = self._batch(5, (2, 7), 0)
        got = _stack_to_device(arrays, "cpu", "signal")
        assert torch.equal(got, torch.from_numpy(np.stack(arrays)))

    def test_cpu_preserves_dtype_and_shape(self):
        import numpy as np

        from leech.inference.helpers import _stack_to_device

        arrays = [np.arange(6, dtype=np.float32).reshape(2, 3) for _ in range(3)]
        got = _stack_to_device(arrays, "cpu", "features")
        assert got.shape == (3, 2, 3)
        assert got.dtype == torch.float32

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_cuda_matches_pageable_copy(self):
        import numpy as np

        from leech.inference.helpers import _stack_to_device

        arrays = self._batch(9, (2, 11), 1)
        got = _stack_to_device(arrays, "cuda", "signal")
        want = torch.from_numpy(np.stack(arrays)).to("cuda")
        assert got.is_cuda
        assert torch.equal(got, want)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_cuda_reuse_does_not_leak_stale_rows(self):
        """A reused staging buffer must never hand back the previous batch's rows.

        The buffer is grown, not reallocated, so a shorter batch reads a view
        over rows that still hold the longer batch's data.
        """
        import numpy as np

        from leech.inference.helpers import _stack_to_device

        big = self._batch(16, (2, 5), 2)
        _stack_to_device(big, "cuda", "signal")
        for n in (16, 4, 12, 1, 16):
            arrays = self._batch(n, (2, 5), 100 + n)
            got = _stack_to_device(arrays, "cuda", "signal").cpu()
            assert torch.equal(got, torch.from_numpy(np.stack(arrays)))

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_cuda_slots_do_not_alias(self):
        """signal/sequence/features must not share one staging buffer."""
        import numpy as np

        from leech.inference.helpers import _stack_to_device

        a = self._batch(4, (2, 5), 3)
        b = self._batch(4, (2, 5), 4)
        ta = _stack_to_device(a, "cuda", "signal")
        tb = _stack_to_device(b, "cuda", "sequence")
        assert torch.equal(ta.cpu(), torch.from_numpy(np.stack(a)))
        assert torch.equal(tb.cpu(), torch.from_numpy(np.stack(b)))


# ---------------------------------------------------------------------------
# _run_batch / _run_batch_multiclass: probabilities reach `pending` unchanged
# ---------------------------------------------------------------------------


class _FixedLogitsWrapper:
    """Model stand-in returning preset logits, ignoring its inputs."""

    requires_features = False

    def __init__(self, logits):
        self._logits = logits

    def forward_batch(self, batch, device):
        return self._logits


class TestRunBatchProbabilities:
    """`tolist()` on the whole batch must equal `float(p)` per element."""

    def test_multiclass_probs_are_exact_float_promotions(self):
        import numpy as np

        from leech.inference.helpers import _run_batch_multiclass

        logits = torch.tensor([[0.1, -2.0, 3.5], [-1.0, 0.25, 0.75]], dtype=torch.float32)
        n = logits.shape[0]
        signals = [np.zeros((1, 4), dtype=np.float32) for _ in range(n)]
        seqs = [np.zeros((4, 3), dtype=np.float32) for _ in range(n)]
        meta = [("readA", 0, 0, False), ("readB", 1, 1, True)]
        pending: dict = {}
        _run_batch_multiclass(
            signals, seqs, [None, None], meta, _FixedLogitsWrapper(logits), False, "cpu", pending
        )

        probs = torch.softmax(logits, dim=-1).numpy()
        for i, (read_id, base_idx, _junction_indel, _junction_mapped) in enumerate(meta):
            stored = pending[read_id][0]
            assert stored[0] == base_idx
            assert stored[1] == int(np.argmax(probs[i]))
            assert stored[2] == float(probs[i].max())
            # exactly what the per-element float() comprehension produced
            assert stored[3] == [float(p) for p in probs[i]]
            assert all(type(p) is float for p in stored[3])

    def test_binary_probs_are_exact_float_promotions(self):
        import numpy as np

        from leech.inference.helpers import _run_batch

        logits = torch.tensor([[0.3], [-1.7], [2.25]], dtype=torch.float32)
        n = logits.shape[0]
        signals = [np.zeros((1, 4), dtype=np.float32) for _ in range(n)]
        seqs = [np.zeros((4, 3), dtype=np.float32) for _ in range(n)]
        meta = [("readA", 0), ("readA", 5), ("readB", 2)]
        pending: dict = {}
        _run_batch(
            signals, seqs, [None] * n, meta, _FixedLogitsWrapper(logits), False, "cpu", pending
        )

        want = torch.sigmoid(logits).numpy().flatten()
        assert pending["readA"] == [(0, float(want[0])), (5, float(want[1]))]
        assert pending["readB"] == [(2, float(want[2]))]
        assert all(type(p) is float for _, p in pending["readA"])


# ---------------------------------------------------------------------------
# Extraction-path parity: every path through run_inference must agree
#
# `single.py` carries two complete extraction paths (multiprocessing workers
# and the threaded sequential path), and each backend feeds a different chunk
# producer into the same batching state machine. The paths are only allowed to
# differ in what produces chunks — never in what gets predicted.
# ---------------------------------------------------------------------------

_PREDICTION_TAGS = ("aa", "ac", "am", "pn", "pp", "MP", "ML")


def _dump_prediction_tags(bam_path):
    """Per-read prediction tags from an output BAM, as plain comparable Python."""
    rows = []
    with pysam.AlignmentFile(str(bam_path), "rb") as bam:
        for aln in bam:
            row = {"qname": aln.query_name}
            for tag in _PREDICTION_TAGS:
                if aln.has_tag(tag):
                    value = aln.get_tag(tag)
                    if isinstance(value, str):
                        row[tag] = value
                    elif hasattr(value, "__len__"):
                        row[tag] = list(value)
                    else:
                        row[tag] = value
            rows.append(row)
    return rows


# Driver comparing the multiprocessing path against the sequential one. It runs
# in its own interpreter, and runs `--workers 2` FIRST, because the sequential
# path leaves its ThreadPoolExecutors running (`shutdown(wait=False)`) and
# forking an `mp.Pool` after that deadlocks. That hazard predates this test,
# which is also why both runs live in one subprocess rather than two.
_WORKER_PATH_DRIVER = """
import json, sys
from pathlib import Path
import pysam
from leech.bundling import load_model_from_multiclass_bundle
from leech.inference import run_inference

bundle, pod5, bam, ref, workdir = sys.argv[1:6]
work = Path(workdir)


def dump(path):
    rows = []
    with pysam.AlignmentFile(str(path), "rb") as f:
        for aln in f:
            row = {"qname": aln.query_name}
            for tag in ("aa", "ac", "am", "pn", "pp", "MP", "ML"):
                if aln.has_tag(tag):
                    v = aln.get_tag(tag)
                    if isinstance(v, str):
                        row[tag] = v
                    elif hasattr(v, "__len__"):
                        row[tag] = list(v)
                    else:
                        row[tag] = v
            rows.append(row)
    return rows


for workers in (2, 0):
    model, config = load_model_from_multiclass_bundle(Path(bundle), device="cpu")
    out_bam = work / ("w%d.bam" % workers)
    run_inference(
        model_and_config=(model, config),
        pod5_path=Path(pod5),
        bam_path=Path(bam),
        output_path=out_bam,
        device="cpu",
        batch_size=8,
        reverse_signal=True,
        reference_fasta=Path(ref),
        num_workers=workers,
        chunk_size=4,
        backend="python",
        read_batch_size=7,
    )
    (work / ("w%d.json" % workers)).write_text(json.dumps(dump(out_bam), sort_keys=True))
"""


@pytest.mark.skipif(not TRNA_FIXTURES_AVAILABLE, reason="tRNA fixtures not available")
class TestExtractionPathParity:
    """Same input, same model, same predictions — whichever path extracted the chunks."""

    CLASS_NAMES = ["Ala", "Gly", "Met"]

    def _predict(self, tmp_path, bundle_path, name, *, backend, num_workers=0):
        from leech.bundling import load_model_from_multiclass_bundle
        from leech.inference import run_inference

        model, config = load_model_from_multiclass_bundle(bundle_path, device="cpu")
        out = tmp_path / f"{name}.bam"
        run_inference(
            model_and_config=(model, config),
            pod5_path=TRNA_POD5,
            bam_path=TRNA_BAM,
            output_path=out,
            device="cpu",
            batch_size=8,
            reverse_signal=True,
            reference_fasta=TRNA_REF,
            num_workers=num_workers,
            chunk_size=4,
            backend=backend,
            read_batch_size=7,
        )
        return _dump_prediction_tags(out)

    def test_rust_and_python_extraction_agree(self, tmp_path):
        """The two chunk producers on the sequential path predict identically.

        ``--backend rust`` consumes chunks straight from leech_core;
        ``--backend python`` builds them through ``_extract_one_read``. Both
        feed the same accumulator, so a divergence here is in the batching,
        not in the chunks.
        """
        pytest.importorskip("leech_core")
        bundle_path = _create_multiclass_bundle(tmp_path, self.CLASS_NAMES)
        py_rows = self._predict(tmp_path, bundle_path, "seq_py", backend="python")
        rs_rows = self._predict(tmp_path, bundle_path, "seq_rs", backend="rust")
        assert len(py_rows) > 0
        assert any("aa" in r for r in py_rows)
        assert py_rows == rs_rows

    def test_batch_boundaries_do_not_move_predictions(self, tmp_path):
        """The accumulator flushes at ``batch_size`` and drains the remainder.

        A batch of 3 therefore splits the chunk stream differently than one
        that swallows the whole file; the predictions must not notice.
        """
        from leech.bundling import load_model_from_multiclass_bundle
        from leech.inference import run_inference

        bundle_path = _create_multiclass_bundle(tmp_path, self.CLASS_NAMES)
        rows = []
        for batch_size in (3, 4096):
            model, config = load_model_from_multiclass_bundle(bundle_path, device="cpu")
            out = tmp_path / f"bs{batch_size}.bam"
            run_inference(
                model_and_config=(model, config),
                pod5_path=TRNA_POD5,
                bam_path=TRNA_BAM,
                output_path=out,
                device="cpu",
                batch_size=batch_size,
                reverse_signal=True,
                reference_fasta=TRNA_REF,
                backend="python",
            )
            rows.append(_dump_prediction_tags(out))
        assert any("aa" in r for r in rows[0])
        assert rows[0] == rows[1]

    def test_worker_path_matches_sequential_path(self, tmp_path):
        """``--workers N`` predicts exactly what the sequential path predicts.

        The two accumulate into batches differently — the worker path flushes
        at the end of every worker result set, the sequential path at the end
        of every mega-batch — and neither is allowed to move a prediction.

        Runs in a fresh interpreter (see ``_WORKER_PATH_DRIVER``).
        """
        import json
        import subprocess
        import sys

        bundle_path = _create_multiclass_bundle(tmp_path, self.CLASS_NAMES)
        subprocess.run(
            [
                sys.executable,
                "-c",
                _WORKER_PATH_DRIVER,
                str(bundle_path),
                str(TRNA_POD5),
                str(TRNA_BAM),
                str(TRNA_REF),
                str(tmp_path),
            ],
            check=True,
            timeout=900,
        )
        parallel = json.loads((tmp_path / "w2.json").read_text())
        sequential = json.loads((tmp_path / "w0.json").read_text())
        assert any("aa" in r for r in sequential)
        assert parallel == sequential

    def test_one_channel_model_with_refinement_matches_sequential(self, tmp_path):
        """Issue #456: a 1-channel model with a feature branch and refinement on.

        Chunks carry a ``signal_residual`` here (features are computed), and
        the worker path used to stack it regardless of ``signal_in_channels``,
        so ``validate_inference_shapes`` rejected every read and the run
        finished with 0 predictions and exit 0.
        """
        import json
        import subprocess
        import sys

        bundle_path = _create_multiclass_bundle(tmp_path, self.CLASS_NAMES, refine=True)
        subprocess.run(
            [
                sys.executable,
                "-c",
                _WORKER_PATH_DRIVER,
                str(bundle_path),
                str(TRNA_POD5),
                str(TRNA_BAM),
                str(TRNA_REF),
                str(tmp_path),
            ],
            check=True,
            timeout=900,
        )
        parallel = json.loads((tmp_path / "w2.json").read_text())
        sequential = json.loads((tmp_path / "w0.json").read_text())
        assert any("aa" in r for r in sequential)
        assert parallel == sequential


class TestPrepareSignalChannels:
    """``prepare_signal_channels`` stacks the residual because the model asks (#456)."""

    @staticmethod
    def _chunk(with_residual=True):
        import numpy as np

        chunk = {"signal": np.arange(10, dtype=np.float32)}
        if with_residual:
            chunk["signal_residual"] = np.ones(10, dtype=np.float32)
        return chunk

    def test_one_channel_model_ignores_a_residual_the_chunk_carries(self):
        from leech.inference.helpers import prepare_signal_channels

        assert prepare_signal_channels(self._chunk(), 10, 1).shape == (10,)

    def test_two_channel_model_stacks_the_residual(self):
        from leech.inference.helpers import prepare_signal_channels

        assert prepare_signal_channels(self._chunk(), 12, 2).shape == (2, 12)

    def test_two_channel_model_without_residual_raises_with_counts(self):
        from leech.inference.helpers import InferenceConfigError, prepare_signal_channels

        with pytest.raises(InferenceConfigError, match=r"signal_in_channels=2.*only 1 channel"):
            prepare_signal_channels(self._chunk(with_residual=False), 10, 2)

    def test_worker_re_raises_config_errors_instead_of_skipping_reads(self):
        """A mismatch must abort the worker, not become one warning per read."""
        import inspect

        from leech.inference import single

        src = inspect.getsource(single._inference_worker)
        assert "except InferenceConfigError:" in src


@pytest.mark.skipif(not TRNA_FIXTURES_AVAILABLE, reason="tRNA fixtures not available")
class TestSingleModelDwellTemplate:
    """Issue #370: ``run_inference`` (single-model predict) must apply a
    checkpoint's ``dwell_template_table`` the same way ``run_bundle_inference``
    always has. Before this, ``run_inference`` had no equivalent at all, so a
    template checkpoint (``num_features = base + n_aa``) failed
    ``validate_inference_shapes`` on the first chunk of a
    ``leech predict --model`` run -- only bundle predict, ``eval test`` and
    ``model calibrate`` applied the template.

    Train-free: the model is a randomly initialized ``ConvLSTMDwell`` built
    directly from a config dict (same pattern as ``_create_multiclass_bundle``
    above), with ``num_features`` sized for the base channels plus the
    template's amino acids.
    """

    CLASS_NAMES = ["Ala", "Gly", "Met"]
    TEMPLATE_AAS = ["Ala", "Gly"]
    # _ARCH_CONFIG's num_features (9) already accounts for refine_signal_map
    # being off (the 3 kmer-residual DEFAULT_FEATURE_CHANNELS entries drop
    # out) -- the template adds one channel per TEMPLATE_AAS entry on top.
    BASE_NUM_FEATURES = _ARCH_CONFIG["num_features"]

    @staticmethod
    def _write_template(tmp_path, *, motif_offset=2, name="dwell_template.tsv"):
        lines = [f"# motif_offset: {motif_offset}", "aa\tposition\tdwell_mean"]
        for aa, pos, val in [
            ("Ala", -2, 10.0),
            ("Ala", -1, 11.0),
            ("Gly", -2, 9.0),
            ("Gly", -1, 12.0),
        ]:
            lines.append(f"{aa}\t{pos}\t{val}")
        path = tmp_path / name
        path.write_text("\n".join(lines) + "\n")
        return path

    def _create_bundle_with_template(
        self,
        tmp_path,
        table_path,
        *,
        name="tmpl_bundle.pt",
        feature_start=None,
        feature_end=None,
        dwell_offset=0,
    ):
        """Same shape as ``_create_multiclass_bundle``, plus a wider feature
        branch and a ``dwell_template_table`` naming ``table_path``.

        ``feature_start``/``feature_end``/``dwell_offset`` are ``None``/``0``
        by default, giving the same config every existing caller of this
        method already relies on (a stored feature window equal to the
        k-mer window, no narrowing). Passing a wider window plus a nonzero
        offset is what issue #376's tests need: only then does the pool
        path's narrow-then-append order actually disagree with the correct
        append-then-narrow order.
        """
        from leech.models import get_model

        num_out = len(self.CLASS_NAMES)
        num_features = self.BASE_NUM_FEATURES + len(self.TEMPLATE_AAS)
        model = get_model(
            "ConvLSTMDwell", num_out=num_out, **{**_model_kwargs(), "num_features": num_features}
        )

        config = {
            "model_name": "ConvLSTMDwell",
            **_ARCH_CONFIG,
            "num_features": num_features,
            "num_out": num_out,
            "motif": "CCAGGC",
            "motif_offset": 2,
            "dwell_template_table": str(table_path),
            "dwell_offset": dwell_offset,
        }
        if feature_start is not None:
            config["feature_start"] = feature_start
        if feature_end is not None:
            config["feature_end"] = feature_end
        label_map = {aa: i for i, aa in enumerate(self.CLASS_NAMES)}
        bundle = {
            "metadata": {
                "format_version": 1,
                "bundle_version": "0.0.1-test",
                "architecture": "ConvLSTMDwell",
                "comparison_type": "multiclass",
                "num_classes": num_out,
                "label_map": label_map,
                "pairs": list(label_map.values()),
            },
            "config": config,
            "model": {"state_dict": model.state_dict()},
        }
        bundle_path = tmp_path / name
        torch.save(bundle, bundle_path)
        return bundle_path

    def _predict(self, tmp_path, bundle_path, out_name, *, backend="python"):
        from leech.bundling import load_model_from_multiclass_bundle
        from leech.inference import run_inference

        model, config = load_model_from_multiclass_bundle(bundle_path, device="cpu")
        out = tmp_path / out_name
        run_inference(
            model_and_config=(model, config),
            pod5_path=TRNA_POD5,
            bam_path=TRNA_BAM,
            output_path=out,
            device="cpu",
            batch_size=8,
            reverse_signal=True,
            reference_fasta=TRNA_REF,
            backend=backend,
        )
        return out

    def test_predict_applies_template_channels(self, tmp_path):
        """A template checkpoint completes predict and writes predictions --
        before the fix this raised ``InferenceConfigError`` (feature-count
        mismatch) on the first chunk."""
        table_path = self._write_template(tmp_path)
        bundle_path = self._create_bundle_with_template(tmp_path, table_path)

        out = self._predict(tmp_path, bundle_path, "out.bam", backend="python")

        rows = _dump_prediction_tags(out)
        assert rows
        assert any("aa" in r for r in rows)

    def test_rust_and_python_paths_agree_with_template(self, tmp_path):
        """Same shape as ``TestExtractionPathParity.test_rust_and_python_extraction_agree``,
        with a dwell-template model: whichever path extracted (and
        template-appended) the chunks, the predictions must agree."""
        pytest.importorskip("leech_core")
        table_path = self._write_template(tmp_path)
        bundle_path = self._create_bundle_with_template(tmp_path, table_path)

        py_out = self._predict(tmp_path, bundle_path, "py.bam", backend="python")
        rs_out = self._predict(tmp_path, bundle_path, "rs.bam", backend="rust")

        py_rows = _dump_prediction_tags(py_out)
        rs_rows = _dump_prediction_tags(rs_out)
        assert py_rows
        assert any("aa" in r for r in py_rows)
        assert py_rows == rs_rows

    def test_mismatched_template_frame_raises(self, tmp_path):
        """A table recorded at a different motif_offset than the run's must
        raise rather than silently misalign every lookup (issue #364)."""
        table_path = self._write_template(tmp_path, motif_offset=8)  # model's is 2
        bundle_path = self._create_bundle_with_template(tmp_path, table_path)

        with pytest.raises(ValueError, match="motif_offset"):
            self._predict(tmp_path, bundle_path, "out.bam", backend="python")

    def test_worker_path_matches_sequential_path_with_template(self, tmp_path):
        """Issue #376: ``--workers N`` (the ``mp.Pool`` path, ``_inference_worker``)
        must apply a checkpoint's dwell template inside the worker, before
        narrowing to the model's k-mer window -- the same order training and
        the sequential path use. Needs a stored feature window wider than
        ``kmer_len`` (``feature_start=-8``, ``feature_end=8`` vs
        ``kmer_len=11``) plus a nonzero ``dwell_offset=2``: at the default
        feature window (== the k-mer window, no narrowing needed) the buggy
        post-hoc append and the fixed in-worker append are keyed to the same
        origin and agree by coincidence, which is why
        ``TestExtractionPathParity::test_worker_path_matches_sequential_path``
        and #375's own template test never caught this.

        Runs in a fresh interpreter (see ``_WORKER_PATH_DRIVER``).
        """
        import json
        import subprocess
        import sys

        table_path = _write_wide_dwell_template(tmp_path)
        bundle_path = self._create_bundle_with_template(
            tmp_path,
            table_path,
            name="wide_tmpl_bundle.pt",
            feature_start=-8,
            feature_end=8,
            dwell_offset=2,
        )
        subprocess.run(
            [
                sys.executable,
                "-c",
                _WORKER_PATH_DRIVER,
                str(bundle_path),
                str(TRNA_POD5),
                str(TRNA_BAM),
                str(TRNA_REF),
                str(tmp_path),
            ],
            check=True,
            timeout=900,
        )
        parallel = json.loads((tmp_path / "w2.json").read_text())
        sequential = json.loads((tmp_path / "w0.json").read_text())
        assert any("aa" in r for r in sequential)
        assert parallel == sequential


@pytest.mark.skipif(not TRNA_FIXTURES_AVAILABLE, reason="tRNA fixtures not available")
class TestChunksForReadSharedBySingleAndBundle:
    """``chunks_for_read`` is the one function both ``run_inference``'s and
    ``run_bundle_inference``'s Python serial extraction paths call to turn a
    ``LeechRead`` + a focus position into model-ready arrays (issue #268).
    Before this they carried two copies, and only the bundle copy applied
    dwell templates while only the bundle copy also silently skipped
    ``prepare_signal_channels``'s ``signal_len`` padding/cropping on ``signal``
    itself (found while unifying, not by design).

    single.py predicts at every motif position a read has; bundle.py predicts
    only at the first. The two call sites can therefore only be compared on
    their first position, which is what this test does, on a real fixture
    read (not a synthetic chunk) so the whole build_leech_read -> motif
    search -> chunks_for_read chain is exercised end to end.
    """

    def test_single_and_bundle_style_calls_agree_on_a_real_read(self):
        import numpy as np

        from leech.configs import ChunkConfig
        from leech.features import extract_move_table
        from leech.inference.helpers import InferenceSpec, chunks_for_read
        from leech.io import get_reference_sequences
        from leech.io.motif_search import get_motif_searcher
        from leech.io.pod5_reader import POD5Reader
        from leech.preparation.reader import build_leech_read

        config = {
            "model_name": "ConvLSTMDwell",
            **_ARCH_CONFIG,
            "motif": "CCAGGC",
            "motif_offset": 2,
        }
        spec = InferenceSpec.from_config(config, model_type="ConvLSTMDwell")
        assert spec.requires_features, "test assumes a feature-branch model"

        reference_sequences = get_reference_sequences(TRNA_BAM, TRNA_REF)
        motif_searcher = get_motif_searcher(
            mode="fasta" if reference_sequences else "bam",
            reference_sequences=reference_sequences,
            skip_indels=spec.skip_motif_indels,
            anchor=spec.anchor,
            require_query_mapping=spec.require_query_mapping,
        )
        signal_config = SignalConfig(
            reverse_signal=True,
            anchor=spec.anchor,
            refine_signal_map=spec.refine_signal_map,
        )
        chunk_config = ChunkConfig(
            base_justify=spec.base_justify,
            feature_start=spec.feature_start,
            feature_end=spec.feature_end,
            signal_context=spec.signal_context,
            kmer_context=spec.kmer_context,
        )

        with (
            pysam.AlignmentFile(str(TRNA_BAM), "rb") as bam,
            POD5Reader(TRNA_POD5) as pod5_reader,
        ):
            aln = next(a for a in bam if a.query_name is not None and a.query_sequence is not None)
            raw_signal, pod5_metadata = pod5_reader.get_signal(aln.query_name)
            ref_seq = reference_sequences.get(aln.reference_name) if reference_sequences else None
            leech_read = build_leech_read(
                read_id=aln.query_name,
                sequence=aln.query_sequence,
                raw_signal=raw_signal,
                move_table=extract_move_table(aln),
                signal_config=signal_config,
                metadata={},
                reference_sequence=ref_seq,
                cigar_tuples=aln.cigartuples,
                cal_offset=pod5_metadata.get("calibration_offset"),
                cal_scale=pod5_metadata.get("calibration_scale"),
            )
            positions = [
                m.position + spec.motif_offset
                for m in motif_searcher.find_motif_positions(
                    leech_read.read_id, leech_read.sequence, aln, spec.motif
                )
            ]

        assert positions, "fixture read must have at least one motif match"

        common_kwargs = {
            "chunk_config": chunk_config,
            "signal_len": spec.signal_len,
            "seq_encoding": spec.seq_encoding,
            "signal_kmer_context": spec.signal_kmer_context,
            "requires_features": spec.requires_features,
            "kmer_len": spec.kmer_len,
            "dwell_offset": spec.dwell_offset,
            "wide_features": spec.wide_features,
        }

        # single.py's call shape: every motif position.
        single_style = chunks_for_read(leech_read, positions, **common_kwargs)
        # bundle.py's call shape: only the first (one chunk per read).
        bundle_style = chunks_for_read(leech_read, positions[:1], **common_kwargs)

        assert single_style[0][3] == positions[0]
        assert bundle_style[0][3] == positions[0]
        single_sig, single_seq, single_feat, _ = single_style[0]
        bundle_sig, bundle_seq, bundle_feat, _ = bundle_style[0]
        np.testing.assert_array_equal(single_sig, bundle_sig)
        np.testing.assert_array_equal(single_seq, bundle_seq)
        assert single_sig.shape == (spec.signal_len,)
        np.testing.assert_array_equal(single_feat, bundle_feat)
        assert single_feat.shape == (config["num_features"], spec.kmer_len)


class TestSequentialThenParallelInProcess:
    """Two `run_inference` calls in one process must not deadlock.

    The sequential path shut its `ThreadPoolExecutor`s down with `wait=False`,
    leaving worker threads alive past the return. The parallel path then forks
    an `mp.Pool`, and a fork inherits the memory of a process with running
    threads -- including any lock those threads hold -- but not the threads
    themselves, so nothing ever releases it. The second call hung forever, with
    no error and no timeout. The CLI never hit this (one predict per process);
    anyone scripting `leech.run_inference` twice did.
    """

    SCRIPT = """
from concurrent.futures import ThreadPoolExecutor

# Stand-in for the sequential path's teardown: threads still running at fork.
pool = ThreadPoolExecutor(max_workers=2)
list(pool.map(lambda i: i * 2, range(8)))
pool.shutdown(wait={wait})

import multiprocessing as mp
with mp.get_context("fork").Pool(processes=2) as p:
    assert p.map(abs, [-1, -2, -3]) == [1, 2, 3]
print("OK")
"""

    # Longer than pyproject.toml's global 120s -- same reasoning as
    # test_parallel_path_alone_writes_tags above: the subprocess.run(...,
    # timeout=120) inside this test is the intended hang guard ("the bug
    # under test IS a hang"), and needs room to fire before the global
    # per-test timeout would otherwise race it and kill the whole process.
    @pytest.mark.timeout(150)
    def test_a_fork_after_a_waited_shutdown_completes(self, tmp_path):
        """Runs in a subprocess with a hard timeout: the bug under test IS a hang."""
        import subprocess
        import sys

        script = tmp_path / "fork_after_threads.py"
        script.write_text(self.SCRIPT.format(wait=True))
        done = subprocess.run(
            [sys.executable, str(script)], capture_output=True, text=True, timeout=120
        )
        assert done.stdout.strip() == "OK", done.stderr

    def test_the_sequential_teardown_waits(self):
        """The guard: `wait=False` here is what reintroduces the hang."""
        from pathlib import Path

        from leech.inference import single as inference_single

        source = Path(inference_single.__file__).read_text()
        teardown = source[source.index("_extract_pool.shutdown") :]
        teardown = teardown[: teardown.index("_bam_write_executor.shutdown") + 60]
        assert "wait=False" not in teardown, (
            "an executor in the sequential teardown shuts down with wait=False; "
            "the mp.Pool fork in the parallel path will inherit its held locks"
        )


class TestPythonBackendScope:
    """Issue #263: ``--backend python`` must switch off *every* Rust call for
    the run (not only ``signal_refine``'s) and put the switch back afterwards."""

    @staticmethod
    def _fake_rust(monkeypatch):
        import numpy as np

        import leech.features as features_mod

        calls = []

        def fake_stats(sig, s2s):
            calls.append(1)
            n = len(s2s) - 1
            z = np.zeros(n, dtype=np.float32)
            return z, z, z, z, z, z

        monkeypatch.setattr(features_mod, "HAS_RUST", True)
        monkeypatch.setattr(features_mod, "_rs_compute_signal_stats", fake_stats)
        return calls

    def test_python_backend_disables_rust_feature_calls_and_restores(self, monkeypatch):
        import numpy as np

        from leech._rust_accel import python_backend
        from leech.features import compute_signal_features

        calls = self._fake_rust(monkeypatch)
        sig = np.arange(10, dtype=np.float32)
        s2s = np.array([0, 5, 10], dtype=np.int64)

        with python_backend():
            compute_signal_features(sig, s2s)
        assert calls == []

        compute_signal_features(sig, s2s)
        assert calls == [1], "Rust must be back on after the context exits"

    def test_python_backend_restores_on_exception(self, monkeypatch):
        import numpy as np

        from leech._rust_accel import python_backend
        from leech.features import compute_signal_features

        calls = self._fake_rust(monkeypatch)
        with pytest.raises(ZeroDivisionError):
            with python_backend():
                raise ZeroDivisionError
        compute_signal_features(np.arange(10, dtype=np.float32), np.array([0, 5, 10]))
        assert calls == [1]

    def test_run_inference_python_backend_is_scoped_to_the_call(self, monkeypatch):
        """The decorator on ``run_inference`` enters the scope only for
        ``backend='python'`` and leaves nothing behind when the call raises."""
        from pathlib import Path

        import leech._rust_accel as accel
        from leech.inference import run_inference

        seen = {}

        def probe(*a, **k):
            seen["during"] = accel.python_only_active()
            raise RuntimeError("stop")

        monkeypatch.setattr("leech.inference.single.load_model_auto", probe)
        with pytest.raises(RuntimeError, match="stop"):
            run_inference(model_path=Path("x"), backend="python")
        assert seen["during"] is True
        assert accel.python_only_active() is False


@pytest.mark.skipif(not TRNA_FIXTURES_AVAILABLE, reason="tRNA fixtures not available")
class TestWorkersRespectBackend:
    """Issue #263: ``--workers N`` used to branch into the Python ``mp.Pool``
    before ``--backend`` was looked at."""

    CLASS_NAMES = ["Ala", "Gly", "Met"]

    def _run(self, tmp_path, monkeypatch, *, backend):
        from leech.bundling import load_model_from_multiclass_bundle
        from leech.inference import run_inference, single

        def no_pool(*a, **k):
            raise AssertionError("mp.Pool used")

        monkeypatch.setattr(single.mp, "Pool", no_pool)
        bundle_path = _create_multiclass_bundle(tmp_path, self.CLASS_NAMES)
        model, config = load_model_from_multiclass_bundle(bundle_path, device="cpu")
        run_inference(
            model_and_config=(model, config),
            pod5_path=TRNA_POD5,
            bam_path=TRNA_BAM,
            output_path=tmp_path / "out.bam",
            device="cpu",
            batch_size=8,
            reverse_signal=True,
            reference_fasta=TRNA_REF,
            num_workers=2,
            backend=backend,
        )

    def test_workers_with_unavailable_rust_backend_raises(self, tmp_path, monkeypatch):
        import leech._rust_accel as accel

        monkeypatch.setattr(accel, "HAS_RUST", False)
        with pytest.raises(RuntimeError, match="--backend rust"):
            self._run(tmp_path, monkeypatch, backend="rust")

    def test_workers_with_rust_backend_runs_the_rust_path(self, tmp_path, monkeypatch):
        pytest.importorskip("leech_core")
        self._run(tmp_path, monkeypatch, backend="rust")
        assert (tmp_path / "out.bam").exists()


class TestBinaryMLRounding:
    """Issue #497: binary ML rounds like the multiclass writer (0.999 -> 255, not 254)."""

    def test_binary_ml_rounds(self, tmp_path):
        from leech.inference.helpers import _write_mega_batch_predictions

        aln = _make_bare_alignment()
        aln.query_name = "r1"
        with pysam.AlignmentFile(str(tmp_path / "o.bam"), "wb", header=_BAM_HEADER) as bam_out:
            _write_mega_batch_predictions(
                [aln],
                {"r1": [(10, 0.999), (20, 0.5)]},
                bam_out,
                False,
                None,
                None,
                False,
                0,
                0,
            )
        assert list(aln.get_tag("ML")) == [round(0.999 * 255), round(0.5 * 255)]
        assert aln.get_tag("ML")[0] == 255


class TestMultiSiteTagWriters:
    """Issue #141: a read with several motif sites keeps every call."""

    def test_multiclass_bam_keeps_every_site(self, tmp_path):
        from leech.inference.helpers import _write_mega_batch_predictions

        aln = _make_bare_alignment()
        aln.query_name = "r1"
        out = tmp_path / "o.bam"
        header = _BAM_HEADER
        with pysam.AlignmentFile(str(out), "wb", header=header) as bam_out:
            # Arrival order is arbitrary; site 30 first, 10 must win the scalar tags.
            pending = {
                "r1": [
                    (30, 1, 0.9, [0.05, 0.9, 0.05], None, 0, True),
                    (10, 0, 0.8, [0.8, 0.1, 0.1], None, 0, True),
                ]
            }
            n = _write_mega_batch_predictions(
                [aln],
                pending,
                bam_out,
                True,
                {0: "Ala", 1: "Gly", 2: "Ser"},
                "Ala,Gly,Ser",
                False,
                0,
                0,
            )
        assert n == 1
        assert aln.get_tag("aa") == "Ala"
        assert list(aln.get_tag("sp")) == [10, 30]
        assert aln.get_tag("sa") == "Ala,Gly"
        assert list(aln.get_tag("sc")) == [round(0.8 * 255), round(0.9 * 255)]

    def test_multiclass_bam_single_site_has_no_array_tags(self, tmp_path):
        from leech.inference.helpers import _write_mega_batch_predictions

        aln = _make_bare_alignment()
        aln.query_name = "r1"
        header = _BAM_HEADER
        with pysam.AlignmentFile(str(tmp_path / "o.bam"), "wb", header=header) as bam_out:
            _write_mega_batch_predictions(
                [aln],
                {"r1": [(10, 0, 0.8, [0.8, 0.1, 0.1])]},
                bam_out,
                True,
                {0: "Ala"},
                "Ala,Gly,Ser",
                False,
                0,
                0,
            )
        assert not aln.has_tag("sp")

    def test_site_gated_to_unc_independently(self, tmp_path):
        from leech.inference.helpers import _write_mega_batch_predictions

        aln = _make_bare_alignment()
        aln.query_name = "r1"
        header = _BAM_HEADER
        with pysam.AlignmentFile(str(tmp_path / "o.bam"), "wb", header=header) as bam_out:
            pending = {
                "r1": [
                    (10, 0, 0.9, [0.9, 0.05, 0.05]),
                    (20, 1, 0.4, [0.3, 0.4, 0.3]),
                ]
            }
            _write_mega_batch_predictions(
                [aln],
                pending,
                bam_out,
                True,
                {0: "Ala", 1: "Gly"},
                "Ala,Gly,Ser",
                False,
                round(0.5 * 255),
                0,
            )
        assert aln.get_tag("sa") == "Ala,unc"


@pytest.mark.skipif(not TRNA_FIXTURES_AVAILABLE, reason="tRNA fixtures not available")
class TestBundleMultiSite:
    """Issue #141: ``run_bundle_inference`` scored only the first motif site of
    each read (``max_positions_per_read=1`` / ``positions[:1]`` / a per-read
    dedupe). A repeating motif now yields one call per site."""

    PAIR_NAMES = ["Ala_Gly", "Ala_Met", "Gly_Met"]
    MOTIF = "CC"  # occurs many times in a tRNA

    def _predict(self, tmp_path, name, *, backend, positions_per_read=None):
        from leech.inference import run_bundle_inference

        (tmp_path / name).mkdir()
        bundle_path = _create_pairwise_bundle(
            tmp_path / name, self.PAIR_NAMES, motif=self.MOTIF, motif_offset=0
        )
        out = tmp_path / f"{name}.bam"
        run_bundle_inference(
            bundle_path=bundle_path,
            pod5_path=TRNA_POD5,
            bam_path=TRNA_BAM,
            output_path=out,
            device="cpu",
            batch_size=8,
            reverse_signal=True,
            reference_fasta=TRNA_REF,
            backend=backend,
            positions_per_read=positions_per_read,
        )
        with pysam.AlignmentFile(str(out), "rb") as bam:
            return {
                r.query_name: (
                    r.get_tag("aa"),
                    list(r.get_tag("sp")) if r.has_tag("sp") else None,
                    r.get_tag("sa") if r.has_tag("sa") else None,
                )
                for r in bam
                if r.has_tag("aa")
            }

    def test_every_site_is_reported(self, tmp_path):
        calls = self._predict(tmp_path, "all", backend="python")
        multi = {k: v for k, v in calls.items() if v[1] is not None}
        assert multi, "fixture reads should contain the repeating motif more than once"
        for _aa, sp, sa in multi.values():
            assert sp == sorted(sp) and len(set(sp)) == len(sp) > 1
            assert len(sa.split(",")) == len(sp)

    def test_positions_per_read_caps(self, tmp_path):
        one = self._predict(tmp_path, "one", backend="python", positions_per_read=1)
        assert one
        assert all(v[1] is None for v in one.values())
        two = self._predict(tmp_path, "two", backend="python", positions_per_read=2)
        assert all(v[1] is None or len(v[1]) == 2 for v in two.values())

    def test_rust_matches_python(self, tmp_path):
        pytest.importorskip("leech_core")
        py = self._predict(tmp_path, "py", backend="python")
        rs = self._predict(tmp_path, "rs", backend="rust")
        assert {k: v[1] for k, v in py.items()} == {k: v[1] for k, v in rs.items()}

"""
BAM file reading utilities with alignment filtering and move table extraction.

Provides efficient reading and filtering of BAM alignments with ONT-specific
tags (mv, ns, ts) required for nanopore signal analysis.
"""

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pysam

from leech.constants import CL_TAG_CHECK_READS, REQUIRED_BAM_TAGS
from leech.features import MoveTable

logger = logging.getLogger("leech.io.bam_reader")


@dataclass
class BamFilterStats:
    """Count of BAM records skipped at read time, by reason.

    Pass one to :func:`iter_bam_alignments` / :func:`iter_bam_batches` to learn
    how many records never reached the caller. Each record is counted under the
    first filter that rejects it, in the order the fields are listed.
    """

    unmapped: int = 0
    secondary: int = 0
    supplementary: int = 0
    below_min_mapq: int = 0
    missing_tags: int = 0
    missing_name_or_sequence: int = 0
    #: Split reads (dorado's ``pi`` parent-id tag; issue #514 D7). Their signal
    #: is a sub-range of the parent read's, so the read id is absent from the
    #: POD5 -- counted here rather than as "absent from POD5", a failure mode
    #: that means something else.
    split_reads: int = 0
    #: Reverse-strand alignments (issue #514 D6). BAM SEQ/CIGAR/MD are
    #: reference-forward while ``mv``/``ts``/``ns`` are in read order, so such a
    #: read processed as forward is registered against the wrong bases. Excluded
    #: until orientation is implemented.
    reverse_strand: int = 0

    @property
    def total_dropped(self) -> int:
        return (
            self.unmapped
            + self.secondary
            + self.supplementary
            + self.below_min_mapq
            + self.missing_tags
            + self.missing_name_or_sequence
            + self.split_reads
            + self.reverse_strand
        )

    def to_dict(self) -> dict[str, int]:
        """The counters by name, for ``prepare_config.json``."""
        return {
            "unmapped": self.unmapped,
            "secondary": self.secondary,
            "supplementary": self.supplementary,
            "below_min_mapq": self.below_min_mapq,
            "missing_tags": self.missing_tags,
            "missing_name_or_sequence": self.missing_name_or_sequence,
            "split_reads": self.split_reads,
            "reverse_strand": self.reverse_strand,
        }

    def summary(self) -> str:
        return (
            f"{self.total_dropped} BAM records dropped at read time "
            f"(unmapped={self.unmapped}, secondary={self.secondary}, "
            f"supplementary={self.supplementary}, below min-mapq={self.below_min_mapq}, "
            f"missing mv/ns tags={self.missing_tags}, "
            f"missing name/sequence={self.missing_name_or_sequence}, "
            f"split reads={self.split_reads}, "
            f"reverse-strand alignments={self.reverse_strand})"
        )


def raise_if_strand_excluded_everything(stats: BamFilterStats, n_reads: int) -> None:
    """Raise when no read remained and the reader excluded reverse-strand/split
    records -- so an all-reverse BAM reads as that, not as a motif problem."""
    if n_reads == 0 and (stats.reverse_strand or stats.split_reads):
        raise RuntimeError(
            "No reads remain after strand/split exclusion: "
            f"{stats.reverse_strand} reverse-strand alignment(s) and "
            f"{stats.split_reads} split read(s) were excluded "
            '(strand_policy: "forward" excludes reverse-strand alignments; '
            "--strand both orients them, under --anchor reference). "
            f"{stats.summary()}."
        )


def _read_cl_tag(aln: pysam.AlignedSegment) -> int | None:
    """Read the charging-level tag, preferring uppercase ``CL``.

    The aa-tRNA-seq pipeline renamed the classifier's charging score to
    lowercase ``cl`` so it would not collide with dorado's modified-base
    ``MM``/``ML`` tags (issue #254); older BAMs may still carry uppercase
    ``CL``. Accepts either spelling and either a scalar (``C``/``i``) or a
    one-element ``B`` array; returns ``None`` when neither tag is present or
    the value cannot be read as an int.
    """
    for tag_name in ("CL", "cl"):
        try:
            cl_tag: Any = aln.get_tag(tag_name)
        except KeyError:
            continue
        try:
            return int(cl_tag[0]) if hasattr(cl_tag, "__getitem__") else int(cl_tag)
        except (TypeError, ValueError, IndexError):
            continue
    return None


def count_bam_reads(bam_path: Path) -> int:
    """Count mapped reads from BAM index (O(1), no iteration)."""
    with pysam.AlignmentFile(str(bam_path), "rb") as bam:
        return bam.mapped


def iter_bam_batches(
    bam_path: Path,
    batch_size: int = 200_000,
    min_mapq: int = 0,
    require_tags: list[str] | None = None,
    stats: BamFilterStats | None = None,
    include_reverse: bool = False,
) -> Iterator[list[pysam.AlignedSegment]]:
    """
    Yield lists of pysam.AlignedSegment in mega-batches.

    Used for streaming inference to bound memory usage. Each batch contains
    up to ``batch_size`` alignments in file order.

    Args:
        bam_path: Path to BAM file
        batch_size: Maximum alignments per batch
        min_mapq: Minimum mapping quality
        require_tags: List of required BAM tags (default: ["mv", "ns"])
        stats: Optional counter updated in place with records dropped by filtering
        include_reverse: Let reverse-strand alignments through (a model trained
            with ``strand_policy: "both"``); the caller orients them.

    Yields:
        Lists of filtered BAM alignments, each up to batch_size long
    """
    batch: list[pysam.AlignedSegment] = []
    for aln in iter_bam_alignments(
        bam_path,
        min_mapq=min_mapq,
        require_tags=require_tags,
        stats=stats,
        include_reverse=include_reverse,
    ):
        batch.append(aln)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def iter_bam_alignments(
    bam_path: Path,
    min_mapq: int = 0,
    require_tags: list[str] | None = None,
    include_unmapped: bool = False,
    include_secondary: bool = False,
    include_supplementary: bool = False,
    include_reverse: bool = False,
    include_split: bool = False,
    stats: BamFilterStats | None = None,
) -> Iterator[pysam.AlignedSegment]:
    """
    Iterate over BAM alignments with filtering.

    Args:
        bam_path: Path to BAM file
        min_mapq: Minimum mapping quality
        require_tags: List of required BAM tags (default: ["mv", "ns"])
        include_unmapped: Include unmapped reads
        include_secondary: Include secondary alignments
        include_supplementary: Include supplementary alignments
        include_reverse: Include reverse-strand alignments. Off by default
            (``strand_policy: "forward"``): they are processed as forward
            everywhere downstream, which registers them against the wrong bases
            (issue #514 D6).
        include_split: Include split reads (``pi`` tag). Off by default (D7).
        stats: Optional counter updated in place with records dropped by filtering

    Yields:
        Filtered BAM alignments

    Example:
        >>> for aln in iter_bam_alignments(Path("alignments.bam"), min_mapq=10):
        ...     print(f"{aln.query_name}: {aln.mapping_quality}")
    """
    if require_tags is None:
        require_tags = REQUIRED_BAM_TAGS

    if stats is None:
        stats = BamFilterStats()

    with pysam.AlignmentFile(str(bam_path), "rb") as bam:
        for aln in bam:
            # Filter by alignment flags
            if not include_unmapped and aln.is_unmapped:
                stats.unmapped += 1
                continue
            if not include_secondary and aln.is_secondary:
                stats.secondary += 1
                continue
            if not include_supplementary and aln.is_supplementary:
                stats.supplementary += 1
                continue

            # Filter by mapping quality
            if aln.mapping_quality < min_mapq:
                stats.below_min_mapq += 1
                continue

            # Check required tags
            if not all(aln.has_tag(tag) for tag in require_tags):
                stats.missing_tags += 1
                continue

            # Check for required fields
            if aln.query_name is None or aln.query_sequence is None:
                stats.missing_name_or_sequence += 1
                continue

            if not include_split and aln.has_tag("pi"):
                stats.split_reads += 1
                continue
            if not include_reverse and aln.is_reverse:
                stats.reverse_strand += 1
                continue

            yield aln


class ReadInfo:
    """
    Lightweight container for BAM read information.

    Used for passing read metadata to workers without heavy alignment objects.
    """

    read_id: str
    sequence: str

    def __init__(self, aln: pysam.AlignedSegment):
        """
        Extract read info from alignment.

        Args:
            aln: BAM alignment
        """
        # These should not be None for properly aligned reads
        assert aln.query_name is not None, "Read ID is None"
        assert aln.query_sequence is not None, "Sequence is None"

        self.read_id = aln.query_name
        self.sequence = aln.query_sequence
        self.mapping_quality = aln.mapping_quality
        self.reference_name = aln.reference_name
        self.reference_start = aln.reference_start
        self.reference_end = aln.reference_end
        self.is_reverse = aln.is_reverse
        self.cigar_tuples = aln.cigartuples
        #: True once :func:`leech.io.orientation.orient_read_info` has turned a
        #: reverse-strand record into read order (issue #514 S8). SEQ, the CIGAR
        #: and the reference are then read-order; ``is_reverse`` stays the
        #: alignment's fact.
        self.oriented = False

        # Reference sequence: reconstructed on first read, not here. See the
        # `reference_sequence` property -- `get_reference_sequence()` walks the
        # MD tag and the CIGAR and is most of the cost of building a ReadInfo
        # (74% of it on 6.8 kb reads), while only reference-anchored runs read
        # the result.
        self._aln: pysam.AlignedSegment | None = aln
        self._reference_sequence: str | None = None

        # Extract move table data
        # mv_tag is an array: [stride, move1, move2, ...]
        mv_tag: Any = aln.get_tag("mv")
        # Type narrowing: we know mv_tag is array-like
        assert hasattr(mv_tag, "__getitem__"), "mv tag must be indexable"
        self.stride = int(mv_tag[0])
        self.moves = mv_tag[1:]
        self.num_samples = int(aln.get_tag("ns"))
        self.trim_offset = int(aln.get_tag("ts")) if aln.has_tag("ts") else 0

        # Optional charging level tag: uppercase CL, or lowercase cl (#254)
        self.cl_value: int | None = _read_cl_tag(aln)

    @property
    def reference_sequence(self) -> str | None:
        """Reference sequence over the aligned region, or None if unavailable.

        Reconstructed from the alignment on first access and cached. The
        alignment reference is dropped at the same moment, for two reasons: a
        ``pysam.AlignedSegment`` is several KB per read (1.3-1.7x a ReadInfo,
        measured) and this class exists to be the *lightweight* stand-in, and
        it is not picklable, while ReadInfo is sent to multiprocessing workers
        by both prepare and inference.

        Which is also why :meth:`__getstate__` forces the value out before
        pickling. Returning None to a worker instead would not raise anywhere:
        ``build_leech_read`` would quietly fall back to the basecalled
        sequence, and an ``anchor="reference"`` run would cut every chunk in
        the wrong coordinate frame.
        """
        aln = self._aln
        if aln is None:
            return self._reference_sequence
        # One attempt, cached either way; drop the alignment before anything
        # can raise so a failure cannot leave it pinned.
        self._aln = None
        try:
            self._reference_sequence = aln.get_reference_sequence()
        except Exception as e:
            logger.debug("Could not get reference sequence for %s: %s", self.read_id, e)
            self._reference_sequence = None
        return self._reference_sequence

    def set_resolved_reference(self, sequence: str) -> None:
        """Replace the MD-derived reference with the resolver's verdict (#514 S4).

        ``reference_sequence`` is what every prepare path cuts chunks from, so
        the FASTA-or-MD decision is made once, up front, and stored here.
        """
        self._aln = None
        self._reference_sequence = sequence

    def materialize_reference_sequence(self) -> None:
        """Resolve :attr:`reference_sequence` now and release the alignment.

        For callers that hold many ReadInfos at once and have no alignment list
        of their own keeping those objects alive anyway.
        """
        _ = self.reference_sequence

    def __getstate__(self) -> dict:
        """Pickle support: resolve the reference sequence, drop the alignment."""
        _ = self.reference_sequence  # also clears self._aln
        return self.__dict__

    def to_move_table(self) -> MoveTable:
        """
        Reconstruct MoveTable from stored data.

        Returns:
            MoveTable object
        """
        import numpy as np

        return MoveTable(
            stride=self.stride,
            moves=np.array(self.moves, dtype=np.int8),
            read_id=self.read_id,
            num_samples=self.num_samples,
            trim_offset=self.trim_offset,
        )

    def to_mock_alignment(self) -> "MockAlignment":
        """
        Create a lightweight mock alignment for reference-based motif search.

        Returns a picklable object with the same attributes that
        ``ReferenceMotifSearcher`` reads from ``pysam.AlignedSegment``.

        Raises ``ValueError`` for an oriented reverse-strand read: that searcher
        works in reference-forward coordinates, and handing it a read-order
        CIGAR would place the motif on the wrong strand without an error
        (``--strand both`` refuses ``--motif-reference fasta`` up front for the
        same reason; this is the per-read backstop).

        Returns:
            MockAlignment instance
        """
        if getattr(self, "oriented", False):
            raise ValueError(
                f"read {self.read_id}: FASTA-mode motif search cannot serve an oriented "
                "reverse-strand read (use --motif-reference bam with --strand both)"
            )
        return MockAlignment(self)


class MockAlignment:
    """Lightweight, picklable stand-in for ``pysam.AlignedSegment``.

    Only exposes the attributes used by ``ReferenceMotifSearcher``.
    """

    __slots__ = (
        "reference_name",
        "reference_start",
        "reference_end",
        "cigartuples",
        "is_reverse",
    )

    def __init__(self, read_info: "ReadInfo"):
        self.reference_name = read_info.reference_name
        self.reference_start = read_info.reference_start
        self.reference_end = read_info.reference_end
        self.cigartuples = read_info.cigar_tuples
        self.is_reverse = read_info.is_reverse


def iter_read_info_batches(
    bam_path: Path,
    batch_size: int = 5000,
    min_mapq: int = 0,
    require_tags: list[str] | None = None,
    stats: BamFilterStats | None = None,
    include_reverse: bool = False,
) -> Iterator[list[ReadInfo]]:
    """
    Yield batches of ReadInfo objects from a BAM file.

    Streaming alternative to collecting the whole BAM into a list up front,
    allowing overlapping BAM reading with downstream processing.

    This keeps :attr:`ReadInfo.reference_sequence` lazy: a batch is bounded,
    so pinning its alignments until each read is either used or pickled costs
    a few MB, and a run that never asks for the reference sequence
    (``anchor="basecall"``) never pays to rebuild it.

    Also watches the first :data:`~leech.constants.CL_TAG_CHECK_READS` reads
    for a charging-level tag (``CL``/``cl``) and warns once, at most, if none
    of them carry one -- see :func:`_read_cl_tag` and issue #254. A BAM
    missing the tag entirely still prepares cleanly (every chunk gets the
    ``-1`` "missing" sentinel), so nothing else would ever say so.

    Args:
        bam_path: Path to BAM file
        batch_size: Number of reads per batch
        min_mapq: Minimum mapping quality
        require_tags: List of required BAM tags (default: ["mv", "ns"])
        stats: Optional counter updated in place with records dropped by
            filtering -- including the reverse-strand and split reads
            excluded under ``strand_policy: "forward"``.
        include_reverse: Let reverse-strand alignments through
            (``strand_policy: "both"``). They arrive reference-forward; the
            prepare workers orient them (:mod:`leech.io.orientation`).

    Yields:
        Lists of ReadInfo objects, each up to batch_size long
    """
    if require_tags is None:
        require_tags = REQUIRED_BAM_TAGS

    batch: list[ReadInfo] = []
    cl_reads_checked = 0
    cl_tag_found = False
    cl_warned = False
    for aln in iter_bam_alignments(
        bam_path,
        min_mapq=min_mapq,
        require_tags=require_tags,
        stats=stats,
        include_reverse=include_reverse,
    ):
        try:
            read_info = ReadInfo(aln)
        except Exception as e:
            logger.warning(f"Skipping read {aln.query_name}: {e}")
            continue

        if not cl_warned and not cl_tag_found:
            cl_reads_checked += 1
            if read_info.cl_value is not None:
                cl_tag_found = True
            elif cl_reads_checked >= CL_TAG_CHECK_READS:
                logger.warning(
                    f"No 'CL' or 'cl' tag found on the first {cl_reads_checked} reads "
                    f"of {bam_path}; charging-level (cl_value) will be the -1 "
                    f"'missing' sentinel for every chunk from this BAM unless a "
                    f"later read carries the tag."
                )
                cl_warned = True

        batch.append(read_info)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch

    if not cl_warned and not cl_tag_found and cl_reads_checked > 0:
        logger.warning(
            f"No 'CL' or 'cl' tag found on any of the {cl_reads_checked} reads read "
            f"from {bam_path}; charging-level (cl_value) will be the -1 'missing' "
            f"sentinel for every chunk from this BAM."
        )


def measure_samples_per_base(bam_path: Path, max_reads: int = 1000) -> dict | None:
    """Samples/base of the first ``max_reads`` reads carrying ``ns``, from the BAM header-free tags.

    ``ns`` (samples in the trimmed read) over the basecalled length is the read's
    mean translocation rate. Returns ``{n, min, p5, median, p95}`` or ``None``
    when no read carries both. A *measurement*, recorded with the corpus so a
    rate bound can be checked against what the data actually did (issue #514, S7).
    """
    import numpy as np

    rates: list[float] = []
    try:
        with pysam.AlignmentFile(str(bam_path), "rb", check_sq=False) as bam:
            for aln in bam.fetch(until_eof=True):
                if aln.is_secondary or aln.is_supplementary:
                    continue
                if not aln.has_tag("ns") or not aln.query_length:
                    continue
                rates.append(float(aln.get_tag("ns")) / aln.query_length)
                if len(rates) >= max_reads:
                    break
    except (OSError, ValueError):
        return None  # unreadable here: unmeasured, and the real reader says why
    if not rates:
        return None
    arr = np.asarray(rates)
    return {
        "n": len(rates),
        "min": float(arr.min()),
        "p5": float(np.percentile(arr, 5)),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
    }

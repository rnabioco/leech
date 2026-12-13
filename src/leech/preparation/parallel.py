"""
Parallel data preparation.

Extracts training chunks from a BAM + POD5 pair by streaming the BAM in
batches and processing several batches at once. Two interchangeable backends:

- **Rust** (``leech_core`` installed and the config is supported): each batch
  is one call into a pipeline that does POD5 I/O, normalization, anchoring,
  refinement, feature computation, and chunk extraction. Batches are dispatched
  across a ``ThreadPoolExecutor``; within a batch, per-read work runs on rayon.
- **Python** (fallback): each batch goes to a worker process from an
  ``mp.Pool``.

**Both backends run batches concurrently.** The Rust one is threads rather than
processes only because it releases the GIL for the whole call, so it does not
need separate address spaces to get real parallelism.

If you are changing this module, the trap to know about: the Rust call *looks*
self-parallelizing, because per-read work inside it is rayon-parallel and the
docstrings used to say so. It is not. Roughly all of the wall clock on a large
POD5 is phase 1 — resolving read IDs and faulting signal in through an mmap on
a network filesystem — which is one sequential stream of page faults per call.
Driving those calls from a serial ``for`` loop leaves exactly one read
outstanding at a time and gives up an order of magnitude against the process
pool, which was issue #176. Concurrency across batches is the whole ballgame;
do not collapse ``_iter_rust_batches`` back into a loop.
"""

import logging
import multiprocessing as mp
import sys
import time
from collections import Counter, deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn

from leech._rust_accel import (
    HAS_RUST,
    RUST_NORM_METHOD,
    _rs_extract_training_chunks,
    make_kmer_levels,
    rust_supports_norm_method,
    rust_supports_softclip_recovery,
)
from leech.chunking import (
    extract_training_chunks,
    extraction_sequence,
    find_focus_bases,
    resolve_feature_window,
)
from leech.configs import PrepareConfig
from leech.io import ReadInfo, get_motif_searcher, iter_read_info_batches
from leech.io.bam_reader import (
    BamFilterStats,
    count_bam_reads,
    raise_if_strand_excluded_everything,
)
from leech.io.focus_positions import ReadCoords
from leech.io.motif_search import MotifMatch, MotifSearcher
from leech.io.orientation import orient_read_info, stamp_orientation
from leech.io.pod5_reader import read_pod5_signals_batch_cached
from leech.preparation.reader import build_leech_read

logger = logging.getLogger("leech.preparation.parallel")

#: Above this fraction of individual read failures, a run raises instead of
#: finishing with a warning per failure (issue #265). A handful of indels or
#: missing signal near the motif is normal and stays well under this; a run
#: crossing it means something systematic broke (bad config, a corrupted
#: POD5, a dtype mismatch reached on every read) rather than ordinary
#: per-read dropout -- e.g. issue #185's real backend divergence moved ~1% of
#: reads and was treated as a serious bug. 50% is deliberately generous so a
#: legitimately strict motif/config never trips it by accident, while a run
#: this broken cannot masquerade as "0 chunks extracted" plus N warnings in
#: an sbatch log.
#:
#: The fraction is taken over the reads actually ATTEMPTED -- reads the POD5
#: has no signal for are excluded from both the numerator and the denominator
#: (issue #325), since a POD5 pre-filtered to a subset of the BAM is a
#: supported pairing and routinely accounts for most of the BAM.
MAX_FAILED_READ_FRACTION = 0.5


class BatchOutcome(NamedTuple):
    """Per-batch result yielded by either dispatcher (issue #265).

    ``n_failed_reads`` counts reads dropped by an exception while being
    processed, plus -- Rust only -- reads that were found in the POD5 and
    submitted to the Rust pipeline, but for which the call returned zero
    chunks; that is the closest signal observable from Python without a
    per-read outcome from ``leech_core`` (issue #267/#258). It never counts
    reads excluded for an expected reason, of which there are two:

    - **no motif match** -- the read was processed cleanly and simply has no
      focus base.
    - **absent from the POD5** (``n_reads_missing_from_pod5``, issue #325) --
      the BAM covers the full reference set while the POD5 was deliberately
      pre-filtered to a subset of those reads, which is what ``escpod
      bam-filter`` and this project's own pipeline Filter stage produce. That
      mismatch is by design and routinely exceeds 50% of the BAM, so counting
      it as failure trips ``MAX_FAILED_READ_FRACTION`` and aborts a run whose
      every present read extracted correctly.

    The second bucket is deliberately *not* a weakening of #265: a read that
    was found in the POD5 and still produced nothing stays a failure, and only
    a batch whose submitted reads were **all** missing escapes the Rust
    zero-yield heuristic (see :func:`_iter_rust_batches`).

    ``batch_failed`` is True only when the whole per-batch call raised (a
    Rust panic, a bad config, ...) rather than any individual read.
    """

    n_reads: int
    chunks: list[dict[str, np.ndarray | str | int | None]]
    n_failed_reads: int = 0
    batch_failed: bool = False
    n_reads_missing_from_pod5: int = 0
    #: Reads that yielded no chunk, by cause (issue #395): ``no_motif``,
    #: ``indel``, ``unmapped_junction``, ``length``, ``no_chunks``. Empty when
    #: the dispatcher did not collect it.
    attrition: dict[str, int] = {}


def _process_read_chunk_worker(
    args: tuple[list[ReadInfo], PrepareConfig],
) -> list[dict[str, np.ndarray | str | int | None]]:
    """
    Worker function to process a chunk of reads in parallel.

    Args:
        args: Tuple of (read_infos, config)

    Returns:
        List of extracted chunks from all reads in this chunk

    See :func:`_process_read_chunk_worker_with_failures` for the variant that
    also reports how many reads failed -- used by the parallel dispatcher
    (issue #265). This one keeps the plain ``list[dict]`` return that
    existing callers (``tests/test_backend_parity.py`` chief among them) rely
    on for a direct, chunks-only comparison against the Rust backend.
    """
    chunks, _n_failed, _n_missing = _process_read_chunk_worker_with_failures(args)
    return chunks


def _process_read_chunk_worker_with_failures(
    args: tuple[list[ReadInfo], PrepareConfig],
) -> tuple[list[dict[str, np.ndarray | str | int | None]], int, int]:
    """``_process_read_chunk_worker``, plus a count of reads that raised.

    Builds its own motif searcher from ``config`` on every call -- correct,
    but back to per-call cost. This is the direct-call entry point tests and
    benchmarks use outside a pool; the ``mp.Pool`` worker path
    (:func:`_process_pooled_batch`) shares the same core loop
    (:func:`_process_read_infos`) but reuses a searcher built once per worker
    process by :func:`_init_worker` instead (issue #275).

    Args:
        args: Tuple of (read_infos, config)

    Returns:
        ``(chunks, n_failed_reads, n_reads_missing_from_pod5)``.
        ``n_failed_reads`` counts reads whose processing raised and was
        skipped; it does not count reads that processed cleanly but had no
        motif match, or reads dropped by ``focus_map`` filtering, or reads
        this POD5 has no signal for -- the last of those is its own,
        expected-exclusion bucket (issue #325).
    """
    read_infos, config = args

    if config.motif.motif is not None:
        motif_searcher = get_motif_searcher(
            mode=config.motif.motif_reference,
            reference_sequences=config.motif.reference_sequences,
            skip_indels=config.motif.skip_motif_indels,
            require_query_mapping=config.motif.require_query_mapping,
            anchor=config.signal.anchor,
        )
    else:
        motif_searcher = None

    return _process_read_infos(read_infos, config, motif_searcher)


def _resolve_batch_references(
    read_infos: list[ReadInfo],
    config: PrepareConfig,
    attrition: Counter | None,
) -> list[ReadInfo]:
    """Resolve every read's reference once; drop (and count) reads that have none.

    Only under ``anchor="reference"``. Order is MD first, FASTA second, compared
    when both exist (:func:`leech.io.reference.resolve_reference`). A read with
    neither is skipped under ``no_reference``; one whose MD disagrees with the
    FASTA under ``reference_mismatch`` -- previously both silently fell back to
    basecall anchoring while FASTA-mode motif search still returned
    reference-relative positions (issue #514 S4). How each resolved is counted as
    ``reference_source:<source>`` so a run can state where its references came from.
    """
    if config.signal.anchor != "reference":
        return read_infos
    from leech.io.reference import SOURCE_MISMATCH, SOURCE_NONE, fasta_slice, resolve_reference

    sequences = config.motif.reference_sequences
    fasta_path = config.reference_fasta
    counts = attrition if attrition is not None else Counter()
    kept: list[ReadInfo] = []
    for ri in read_infos:
        fasta_seq = None
        if sequences and ri.reference_name in sequences:
            fasta_seq = sequences[ri.reference_name][ri.reference_start : ri.reference_end]
        elif fasta_path is not None:
            fasta_seq = fasta_slice(
                fasta_path, ri.reference_name, ri.reference_start, ri.reference_end
            )
        seq, source = resolve_reference(ri.reference_sequence, fasta_seq)
        counts[f"reference_source:{source}"] += 1
        if seq is None:
            counts["reference_mismatch" if source == SOURCE_MISMATCH else "no_reference"] += 1
            assert source in (SOURCE_NONE, SOURCE_MISMATCH)
            continue
        ri.set_resolved_reference(seq)
        kept.append(ri)
    return kept


def _ready_batch(
    read_infos: list[ReadInfo],
    config: PrepareConfig,
    attrition: Counter | None,
) -> list[ReadInfo]:
    """Resolve references, then orient reverse-strand reads (issue #514 S8).

    The one per-batch entry both backends go through before anything reads a
    sequence. The order is load-bearing: the MD-derived and FASTA references
    are compared reference-forward, so orientation comes second. Orientation
    returns copies, never mutating the caller's ReadInfos.
    """
    read_infos = _resolve_batch_references(read_infos, config, attrition)
    return [orient_read_info(ri) for ri in read_infos]


def _include_reverse(config: PrepareConfig) -> bool:
    """Whether the reader lets reverse-strand alignments through (``--strand both``).

    ``getattr``: the dispatch tests drive the iterators with a bare stand-in config.
    """
    return getattr(config, "strand", "forward") == "both"


def _note_attrition(
    attrition: Counter,
    read_info: ReadInfo,
    config: PrepareConfig,
    motif_searcher: MotifSearcher | None,
    *,
    positions_known_empty: bool,
) -> str:
    """Record why a read that reached extraction contributed no chunk (#395).

    Called only for reads that produced nothing, so the hot path is untouched.
    ``no_motif`` / ``indel`` / ``unmapped_junction`` / ``length`` come from the
    searcher's own gate (:meth:`MotifSearcher.rejection_cause`); ``no_chunks``
    is a read that had focus bases and still yielded nothing (signal bounds).
    Returns the cause recorded.
    """
    if motif_searcher is None or config.motif.motif is None:
        attrition["no_chunks"] += 1
        return "no_chunks"
    if not positions_known_empty and _find_motif_positions(read_info, motif_searcher, config):
        attrition["no_chunks"] += 1
        return "no_chunks"
    alignment = None
    if config.motif.motif_reference == "fasta" and config.motif.reference_sequences is not None:
        alignment = read_info.to_mock_alignment()
    cause = motif_searcher.rejection_cause(
        read_info.read_id,
        _extraction_sequence(read_info, config),
        alignment,  # ty: ignore[invalid-argument-type]  # Optional narrowed by earlier validation
        config.motif.motif,
    )
    attrition[cause] += 1
    return cause


#: ``attrition`` key counting reads whose signal-map refinement was requested
#: and did not happen, so their chunks were cut on the move-table map (issue
#: #514 S10). Not a loss cause -- the read still yields chunks -- and counted
#: only over reads with at least one focus base, which is the set the Rust
#: backend submits (and so the set both backends can count identically).
REFINE_FAILED = "refine_failed"
#: The denominator: reads with a focus base that reached refinement at all.
REFINE_ATTEMPTED = "refine_attempted"


def _process_read_infos(
    read_infos: list[ReadInfo],
    config: PrepareConfig,
    motif_searcher: MotifSearcher | None,
    attrition: Counter | None = None,
) -> tuple[list[dict[str, np.ndarray | str | int | None]], int, int]:
    """Core per-batch extraction loop, given an already-resolved motif searcher.

    Shared by :func:`_process_read_chunk_worker_with_failures` (builds its own
    searcher) and :func:`_process_pooled_batch` (reuses one built once per
    worker process). Splitting this out is what lets the pool path stop
    rebuilding the searcher on every batch (issue #275).

    Returns:
        ``(chunks, n_failed_reads, n_reads_missing_from_pod5)`` -- see
        :func:`_process_read_chunk_worker_with_failures`.
    """
    all_chunks: list[dict[str, np.ndarray | str | int | None]] = []
    n_failed = 0
    n_missing_from_pod5 = 0

    read_infos = _ready_batch(read_infos, config, attrition)

    # Focus-map early-skip: drop reads not in the map BEFORE the POD5
    # signal fetch and move-table parse. Without this, an 800k-read BAM
    # pays full POD5 I/O even when the focus map only targets 100k reads —
    # the saved work per worker is enormous.
    if config.labeling.focus_map is not None:
        read_infos = [ri for ri in read_infos if ri.read_id in config.labeling.focus_map]
        if not read_infos:
            return all_chunks, n_failed, n_missing_from_pod5

    # Batch-read all POD5 signals via the process-local reader cache.
    read_info_by_id = {ri.read_id: ri for ri in read_infos}
    pod5_cache = read_pod5_signals_batch_cached(config.pod5_path, list(read_info_by_id.keys()))

    for read_info in read_infos:
        try:
            cached = pod5_cache.get(read_info.read_id)
            if cached is None:
                # A read_id the BAM has and this POD5 does not. Counted, but
                # in its own bucket rather than as a failure (issue #325):
                # pairing a full-scope BAM with a POD5 pre-filtered to a
                # subset of its reads is the documented shape of this
                # project's pipeline Filter stage, and counting the
                # difference as failure aborts the whole run through
                # MAX_FAILED_READ_FRACTION as soon as the filter is at all
                # selective. A genuinely wrong POD5 (#166) still surfaces:
                # it yields zero chunks, which `handle_prepare` raises on,
                # and the stats say how many reads were absent.
                #
                # Per-read logging is `debug`, not `warning`, for the same
                # reason -- on a pre-filtered POD5 this fires for most of the
                # BAM, and the run-level count in the "Read yield" line is
                # the figure worth reading.
                logger.debug(f"Worker: no POD5 signal for read {read_info.read_id}")
                n_missing_from_pod5 += 1
                continue
            raw_signal, pod5_metadata = cached

            # Build metadata
            metadata = {
                **pod5_metadata,
                "mapping_quality": read_info.mapping_quality,
                "reference_name": read_info.reference_name,
                "reference_start": read_info.reference_start,
                "reference_end": read_info.reference_end,
                "is_reverse": read_info.is_reverse,
                "cl_value": getattr(read_info, "cl_value", None),
            }

            # For reference-based motif search, add mock alignment
            if (
                config.motif.motif_reference == "fasta"
                and config.motif.reference_sequences is not None
            ):
                metadata["alignment"] = read_info.to_mock_alignment()

            # Build LeechRead via shared helper
            leech_read = build_leech_read(
                read_id=read_info.read_id,
                sequence=read_info.sequence,
                raw_signal=raw_signal,
                move_table=read_info.to_move_table(),
                signal_config=config.signal,
                metadata=metadata,
                reference_sequence=read_info.reference_sequence,
                cigar_tuples=read_info.cigar_tuples,
                cal_offset=pod5_metadata.get("calibration_offset"),
                cal_scale=pod5_metadata.get("calibration_scale"),
            )

            # Extract training chunks
            read_chunks = extract_training_chunks(
                leech_read,
                motif_config=config.motif,
                chunk_config=config.chunk,
                labeling=config.labeling,
                motif_searcher=motif_searcher,
            )
            stamp_orientation(read_chunks, read_info, config.signal.anchor)

            all_chunks.extend(read_chunks)
            had_focus = bool(read_chunks)
            if not read_chunks and attrition is not None:
                had_focus = (
                    _note_attrition(
                        attrition, read_info, config, motif_searcher, positions_known_empty=False
                    )
                    == "no_chunks"
                )
            if had_focus and attrition is not None and _refinement_requested(config):
                attrition[REFINE_ATTEMPTED] += 1
                if leech_read.metadata.get("refine_failed"):
                    attrition[REFINE_FAILED] += 1

        except Exception as e:
            logger.warning(f"Worker failed to process read {read_info.read_id}: {e}")
            n_failed += 1
            continue

    return all_chunks, n_failed, n_missing_from_pod5


# ---------------------------------------------------------------------------
# mp.Pool worker state
#
# Set once per worker process by `_init_worker`, not once per batch. Before
# this, `_worker_arg_stream` yielded `(seq, read_batch, config)` for every
# task, and `config` -- the reference_sequences dict (up to 100k entries) and,
# with refinement on, the 262,144-entry 9-mer table -- was pickled onto the
# task queue and unpickled in the worker once per BATCH (chunk_size=100 by
# default), not once per worker. `get_motif_searcher` was rebuilt from it on
# every batch too. Both moved into `_init_worker`, which every pool worker
# runs exactly once at process start (issue #275).
# ---------------------------------------------------------------------------
_worker_config: PrepareConfig | None = None
_worker_motif_searcher: MotifSearcher | None = None
_worker_init_error: BaseException | None = None


def _init_worker(config: PrepareConfig) -> None:
    """``mp.Pool`` initializer: resolve ``config`` and the motif searcher once.

    Runs once per worker process, before that worker pulls its first task.

    Deliberately never lets an exception escape this function. An exception
    raised from an ``mp.Pool`` initializer does not propagate to the parent:
    CPython kills that worker and silently spawns a replacement, which runs
    the same initializer, raises the same way, and is killed again --
    forever. Meanwhile ``pool.imap_unordered()`` in the parent blocks on a
    result that will never arrive, with no exception and no output. A bad
    motif/reference config (the realistic failure here -- `get_motif_searcher`
    raising on a malformed pattern) used to surface as an immediate
    `ValueError` from the direct per-batch call; after moving searcher
    construction into the initializer it would otherwise hang the whole
    `data prepare --backend python` run instead. Any failure here is stored
    and re-raised from :func:`_process_pooled_batch`, an ordinary task whose
    exceptions *do* propagate through ``imap_unordered`` correctly.
    """
    global _worker_config, _worker_motif_searcher, _worker_init_error
    _worker_config = config
    try:
        if config.motif.motif is not None:
            _worker_motif_searcher = get_motif_searcher(
                mode=config.motif.motif_reference,
                reference_sequences=config.motif.reference_sequences,
                skip_indels=config.motif.skip_motif_indels,
                require_query_mapping=config.motif.require_query_mapping,
                anchor=config.signal.anchor,
            )
        else:
            _worker_motif_searcher = None
    except BaseException as e:  # noqa: BLE001 - see docstring; must not raise here
        _worker_init_error = e
        _worker_motif_searcher = None


def _process_pooled_batch(
    args: tuple[int, list[ReadInfo]],
) -> tuple[int, list[dict[str, np.ndarray | str | int | None]], int, int, dict[str, int]]:
    """``mp.Pool`` task entry point: read config/searcher from worker globals.

    Tasks carry ``(seq, read_batch)`` only -- everything else was resolved
    once by :func:`_init_worker` when this worker process started. ``seq`` is
    needed because ``imap_unordered`` returns results out of order, and the
    caller uses it to attribute a result back to the batch it came from.
    Module-level (not a closure or lambda) because it has to be picklable for
    ``mp.Pool``.

    Raises whatever :func:`_init_worker` caught, if anything -- a normal task
    exception propagates through ``imap_unordered`` to the caller correctly,
    unlike an exception from the initializer itself (see its docstring).
    """
    if _worker_init_error is not None:
        raise RuntimeError(
            f"mp.Pool worker failed to initialize: {_worker_init_error}"
        ) from _worker_init_error
    seq, read_infos = args
    attrition: Counter = Counter()
    chunks, n_failed, n_missing = _process_read_infos(
        read_infos,
        _worker_config,  # ty: ignore[invalid-argument-type]  # Optional narrowed by earlier validation
        _worker_motif_searcher,
        attrition,
    )
    return seq, chunks, n_failed, n_missing, dict(attrition)


# ---------------------------------------------------------------------------
# Rust-accelerated batch preparation
# ---------------------------------------------------------------------------


def _extraction_sequence(read_info: ReadInfo, config: PrepareConfig) -> str:
    """The sequence Rust will cut chunks from, and index focus bases into.

    A thin adapter around :func:`leech.chunking.extraction_sequence`, which
    inference goes through too -- the rule itself lives in one place.
    """
    return extraction_sequence(
        anchor=config.signal.anchor,
        basecall=read_info.sequence,
        reference_sequence=read_info.reference_sequence,
        cigar_tuples=read_info.cigar_tuples,
    )


def _find_motif_positions(
    read_info: ReadInfo,
    motif_searcher: MotifSearcher | None,
    config: PrepareConfig,
) -> list[MotifMatch]:
    """Find focus bases (position + junction disruption) for a single read.

    A thin adapter around :func:`leech.chunking.find_focus_bases`, which is
    also what the Python backend goes through — the rule itself lives in one
    place. Do not reimplement it here.
    """
    alignment = None
    if config.motif.motif_reference == "fasta" and config.motif.reference_sequences is not None:
        alignment = read_info.to_mock_alignment()

    return find_focus_bases(
        read_id=read_info.read_id,
        sequence=_extraction_sequence(read_info, config),
        alignment=alignment,  # ty: ignore[invalid-argument-type]  # Optional/union narrowed by earlier validation, not visible to ty
        motif_config=config.motif,
        motif_searcher=motif_searcher,
        kmer_context=config.chunk.kmer_context,
        coords=ReadCoords(
            read_info.reference_name,
            read_info.reference_start,
            read_info.reference_end,
            bool(read_info.is_reverse),
        ),
    )


def _resolve_kmer_levels(config: PrepareConfig):
    """Build the ``KmerLevels`` handle for ``config``, or ``None``.

    One place for "does this config want signal refinement, and if so build
    the handle" -- the gate (``refine_signal_map`` and a ``signal_refiner``)
    and the :func:`~leech._rust_accel.make_kmer_levels` call used to be
    duplicated across every caller that needed one. Reused by
    ``prepare_training_data_parallel`` (build once, per run -- the hot path),
    ``_prepare_batch_rust``'s own per-batch fallback for a direct caller that
    didn't build one, and ``tests/bench_prepare_backends.py``.
    """
    if config.signal.refine_signal_map and config.signal.signal_refiner is not None:
        return make_kmer_levels(config.signal.signal_refiner.kmer_to_level)
    return None


def _prepare_batch_rust(
    read_infos: list[ReadInfo],
    config: PrepareConfig,
    motif_searcher: MotifSearcher | None,
    kmer_levels=None,
) -> list[dict[str, np.ndarray | str | int | None]]:
    """
    Process ONE batch of reads using the Rust pipeline.

    Collects BAM metadata, finds motif positions in Python, then delegates
    signal processing + chunk extraction to Rust. Attaches Python-side
    labels/metadata to the returned chunks.

    This handles a single batch and does not parallelize across batches. Rust
    releases the GIL for the whole call, so callers get real parallelism from
    plain threads — call it from ``_iter_rust_batches``, which does exactly
    that, rather than in a loop of your own.

    Inside the call, per-read work is rayon-parallel, but the POD5 I/O that
    dominates it is a single sequential stream of reads. Do not read
    "rayon-parallel" as "this call already saturates the machine".

    See :func:`_prepare_batch_rust_with_failures` for the variant that also
    reports failure counts -- used by the parallel dispatcher (issue #265).
    This one keeps the plain ``list[dict]`` return that existing callers
    (``tests/test_backend_parity.py`` chief among them) rely on for a direct,
    chunks-only comparison against the Python backend.
    """
    chunks, _n_failed, _n_submitted, _n_missing = _prepare_batch_rust_with_failures(
        read_infos, config, motif_searcher, kmer_levels
    )
    return chunks


def _prepare_batch_rust_with_failures(
    read_infos: list[ReadInfo],
    config: PrepareConfig,
    motif_searcher: MotifSearcher | None,
    kmer_levels=None,
    attrition: Counter | None = None,
) -> tuple[list[dict[str, np.ndarray | str | int | None]], int, int, int]:
    """``_prepare_batch_rust``, plus failure/submission counts (issue #265).

    Args:
        kmer_levels: Pre-built ``leech_core.KmerLevels`` handle (see
            :func:`leech._rust_accel.make_kmer_levels`), or ``None``. Callers
            on the hot path (``_iter_rust_batches``) build this ONCE per run
            and pass it in, so the 262,144-entry 9-mer table is converted from
            a Python dict exactly once rather than on every batch (issue
            #259). When ``None`` and refinement is configured, it is built
            here instead -- correct but back to the per-batch cost, which is
            fine for a direct/manual caller (e.g. a benchmark script) but not
            for the concurrent batch dispatch this function is normally driven
            from.

    Returns:
        ``(chunks, n_failed_reads, n_reads_submitted, n_missing_from_pod5)``.
        ``n_reads_submitted`` is the number of reads that had a motif match
        and were handed to the Rust call. ``n_missing_from_pod5`` is how many
        of those the POD5 turned out to hold no signal for -- Rust reports it
        per call (issue #325) because from Python the two are otherwise
        indistinguishable: both a pre-filtered POD5 and a genuinely broken
        pipeline show up as "reads went in, no chunks came out". A read with
        no motif match is not a failure and is not counted in any of these
        figures.
    """
    # Collect per-read BAM metadata arrays for the Rust call
    read_ids: list[str] = []
    sequences: list[str] = []
    mv_strides: list[int] = []
    mv_arrays: list[np.ndarray] = []
    num_samples_list: list[int] = []
    trim_offsets: list[int] = []
    motif_positions: list[list[int]] = []
    cigar_tuples: list[list[tuple[int, int]]] | None = None
    reference_sequences: list[str | None] | None = None

    if config.signal.anchor == "reference":
        cigar_tuples = []
        reference_sequences = []
    read_infos = _ready_batch(read_infos, config, attrition)

    # Per-read metadata for label attachment after Rust extraction
    read_meta: dict[str, dict] = {}
    n_failed = 0

    for ri in read_infos:
        try:
            mt = ri.to_move_table()
            positions = _find_motif_positions(ri, motif_searcher, config)
        except Exception as e:
            # One read's move table or motif search failing must not take
            # the whole batch down with it -- before this, an exception here
            # propagated out of the function and every other read in the
            # batch was lost too, caught only by _iter_rust_batches' outer
            # "batch failed outright" handling.
            logger.warning(f"Rust dispatch: failed to prepare read {ri.read_id}: {e}")
            n_failed += 1
            continue
        if not positions:
            if attrition is not None:
                _note_attrition(attrition, ri, config, motif_searcher, positions_known_empty=True)
            continue

        read_ids.append(ri.read_id)
        sequences.append(ri.sequence)
        mv_strides.append(mt.stride)
        # `.view(np.uint8)` reinterprets the int8 buffer as uint8 with no
        # copy (moves are always 0/1, so the bit pattern is identical) --
        # replaces `.tolist()`, which paid ~10M PyLong round-trips per
        # 1,000-read batch to build `Vec<Vec<u8>>` on the Rust side (issue
        # #259). The Rust entry point now borrows this array's buffer
        # directly (`PyReadonlyArray1<u8>`).
        mv_arrays.append(mt.moves.view(np.uint8))
        num_samples_list.append(mt.num_samples)
        trim_offsets.append(mt.trim_offset)
        # Rust's `motif_positions` parameter is plain ints -- the junction
        # measurement rides alongside as `read_meta[...]["junction"]`, keyed
        # by the same position, and is stamped onto each returned chunk
        # after the call (below) by its `base_idx`, which Rust always sets
        # to the position that produced it.
        motif_positions.append([m.position for m in positions])

        if cigar_tuples is not None:
            cigar_tuples.append(ri.cigar_tuples or [])
        if reference_sequences is not None:
            reference_sequences.append(ri.reference_sequence)

        read_meta[ri.read_id] = {
            "read_info": ri,
            "reference_name": ri.reference_name or "",
            "cl_value": getattr(ri, "cl_value", None),
            "junction": {m.position: (m.junction_indel, m.junction_mapped) for m in positions},
        }

    n_submitted = len(read_ids)
    if not read_ids:
        return [], n_failed, n_submitted, 0

    # Resolve signal context. Base-defined mode (issue #278) resolves its own
    # per-chunk sample window inside Rust from `signal_context_bases_left/
    # right`; `signal_context_left/right` become unused placeholders there
    # (still passed through since the pyo3 signature requires them), and
    # `signal_len` is the fixed emitted width `handle_prepare` already
    # resolved (explicit --signal-len, or the (L+R+1)*36 default).
    from leech.constants import DEFAULT_SIGNAL_CONTEXT

    bases_ctx = config.chunk.signal_context_bases
    if bases_ctx is not None:
        sig_ctx = (0, 0)
        signal_len = config.chunk.signal_len
        assert signal_len is not None, (
            "PrepareConfig.chunk.signal_len must be resolved when signal_context_bases is set"
        )
    else:
        sig_ctx = config.chunk.signal_context or DEFAULT_SIGNAL_CONTEXT
        signal_len = sig_ctx[0] + sig_ctx[1]

    # Resolve kmer table for signal refinement.
    #
    # Read every setting off the refiner object, which is what the Python
    # backend actually runs — not off SignalConfig, whose refine_* fields are
    # provenance for the sidecar and can only agree with the refiner by
    # convention. The attribute is `center_idx`; `kmer_center_idx` does not
    # exist on SigMapRefiner, so the old getattr default silently pinned the
    # Rust path to -1 (escapepod's "use kmer_len / 2") no matter what was
    # configured. inference/helpers.py had this right.
    kmer_len = 9
    kmer_center_idx = -1
    half_bandwidth = config.signal.refine_half_bandwidth
    scale_iters = config.signal.refine_scale_iters
    if config.signal.refine_signal_map and config.signal.signal_refiner is not None:
        refiner = config.signal.signal_refiner
        kmer_len = refiner.kmer_len
        kmer_center_idx = refiner.center_idx
        half_bandwidth = refiner.half_bandwidth
        scale_iters = refiner.scale_iters
        if kmer_levels is None:
            # Caller didn't build the handle once up front (see the
            # `kmer_levels` docstring above) -- fall back to building it here.
            # Correct, just back to per-batch cost.
            kmer_levels = _resolve_kmer_levels(config)
    else:
        # Refinement isn't configured for this run -- ignore any handle the
        # caller passed (should never happen; caller derives it from the same
        # `config`), matching the old `kmer_table_dict` semantics exactly.
        kmer_levels = None

    # Call Rust: POD5 I/O + normalize + anchor + refine + features + chunk extraction
    rust_result = _rs_extract_training_chunks(  # ty: ignore[not-callable]  # extension function is bound when the Rust backend is selected
        pod5_path=str(config.pod5_path),
        read_ids=read_ids,
        sequences=sequences,
        mv_strides=mv_strides,
        mv_arrays=mv_arrays,
        num_samples_list=num_samples_list,
        trim_offsets=trim_offsets,
        signal_context_left=sig_ctx[0],
        signal_context_right=sig_ctx[1],
        kmer_context=config.chunk.kmer_context,
        motif_positions=motif_positions,
        signal_len=signal_len,
        compute_features=config.signal.compute_features,
        reverse_signal=config.signal.reverse_signal,
        feature_start=config.chunk.feature_start,
        feature_end=config.chunk.feature_end,
        anchor=config.signal.anchor,
        cigar_tuples=cigar_tuples,
        reference_sequences=reference_sequences,
        refine_signal_map=config.signal.refine_signal_map,
        kmer_table=kmer_levels,
        kmer_len=kmer_len,
        kmer_center_idx=kmer_center_idx,
        refine_half_bandwidth=half_bandwidth,
        refine_scale_iters=scale_iters,
        signal_in_channels=2
        if (config.signal.refine_signal_map and kmer_levels is not None)
        else 1,
        base_justify=config.chunk.base_justify,
        signal_context_bases_left=bases_ctx[0] if bases_ctx is not None else None,
        signal_context_bases_right=bases_ctx[1] if bases_ctx is not None else None,
        feature_channels=config.signal.feature_channels,
    )

    # `leech_core` returns `(chunks, n_missing_from_pod5)` since #325. An
    # extension predating that returns a bare list, which would unpack as a
    # cryptic ValueError about the number of chunks -- and `leech_core` is a
    # separate distribution that can legitimately sit at another revision
    # (see `_rust_accel.rust_version_mismatch`), so say which half is stale.
    if not isinstance(rust_result, tuple):
        raise RuntimeError(
            "leech_core.extract_training_chunks returned a bare chunk list; this "
            "extension predates the (chunks, n_missing_from_pod5) return added "
            "in rnabioco/leech#325. Rebuild it with `bash rust/build.sh`."
        )
    if len(rust_result) != 4:
        raise RuntimeError(
            "leech_core.extract_training_chunks returned a "
            f"{len(rust_result)}-tuple; this extension predates the "
            "(chunks, n_missing_from_pod5, n_refine_attempted, n_refine_failed) "
            "return added in rnabioco/leech#514 S10. Rebuild it with `bash rust/build.sh`."
        )
    rust_chunks, n_missing_from_pod5, n_refine_attempted, n_refine_failed = rust_result
    if attrition is not None:
        attrition[REFINE_ATTEMPTED] += int(n_refine_attempted)
        attrition[REFINE_FAILED] += int(n_refine_failed)

    # Attach Python-side labels/metadata.
    # The window Rust actually used, resolved by the same rule Python's
    # `get_chunk` applies -- `feature_start=0` is a real window, not a missing
    # one, and `or -kmer_context` silently rewrote it (issue #189). The value
    # lands in the chunk file and is what `dataset.py` slices the k-mer window
    # out of the feature array with, so getting it wrong misaligns training
    # input without changing any shape.
    feat_start, feat_end, _ = resolve_feature_window(
        config.chunk.feature_start, config.chunk.feature_end, config.chunk.kmer_context
    )

    all_chunks: list[dict] = []
    for chunk_dict in rust_chunks:
        rid = chunk_dict["read_id"]
        meta = read_meta.get(rid, {})

        # Add labeling
        chunk_dict["label"] = config.labeling.label
        chunk_dict["label_int"] = config.labeling.label_int
        chunk_dict["source_group"] = ""
        chunk_dict["reference_name"] = meta.get("reference_name", "")
        chunk_dict["cl_value"] = meta.get("cl_value")
        chunk_dict["feature_start"] = feat_start
        chunk_dict["feature_end"] = feat_end
        # Junction disruption at this chunk's motif span (issue #282), looked
        # up by the same position Rust used as `base_idx` for this chunk --
        # `escapepod_signal::chunk` always sets it to the focus position it
        # was given, so this is a plain dict lookup, not a re-measurement.
        junction_indel, junction_mapped = meta.get("junction", {}).get(
            int(chunk_dict["base_idx"]), (0, False)
        )
        chunk_dict["junction_indel"] = junction_indel
        chunk_dict["junction_mapped"] = junction_mapped
        if "read_info" in meta:
            stamp_orientation([chunk_dict], meta["read_info"], config.signal.anchor)

        all_chunks.append(chunk_dict)

    return all_chunks, n_failed, n_submitted, n_missing_from_pod5


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------


def rust_prepare_unsupported_reason(config: PrepareConfig) -> str | None:
    """Why the Rust prepare pipeline cannot serve ``config``, or ``None``.

    Kept as a pure function (no I/O, no ``HAS_RUST`` check) so the capability
    rules can be tested without running a preparation pass. The caller ANDs the
    result with actual Rust availability.

    The Rust path is bypassed when:

    - ``labeling.focus_map`` is set. ``_prepare_batch_rust`` skips
      ``extract_training_chunks`` entirely and stamps the file-level
      ``label_int`` on every chunk, and it hands Rust a single POD5 path
      string, which fails on a directory source with os error 19. Focus mode
      needs per-read labels and typically a directory of POD5s.
    - ``signal.norm_method`` is anything but median-MAD.
      ``rust/src/inference_pipeline/processing.rs`` normalizes
      unconditionally and its ``PipelineConfig`` has no normalization field,
      so another method would be silently ignored.
    - ``chunk.recover_softclip_signal`` is set. Recovery reads from the full
      pre-crop signal, which the Rust ``ProcessedRead`` discards when it crops
      to the aligned region, so the flag would silently degrade to zero-padding.
    - ``chunk.mask_seq_side`` is set. The focus-relative sequence masking in
      ``LeechRead.get_chunk`` (``_mask_focus_side``) is Python-only -- the
      Rust chunk pipeline builds ``sequence``/``sequence_with_kmer_context``
      entirely inside the upstream ``escapepod_signal::chunk`` crate, so
      honoring this here would mean either reimplementing that geometry in
      leech's own Rust code (the thing ``defer-to-upstream-escapepod-crate``
      exists to prevent) or silently shipping an unmasked, tRNA-identity-
      leaking corpus.
    """
    if config.labeling.focus_map is not None:
        return "focus_map is set (no per-read label or multi-POD5 support in Rust yet)"
    if not rust_supports_norm_method(config.signal.norm_method):
        return (
            f"signal normalization {config.signal.norm_method!r} is not implemented "
            f"in the Rust pipeline, which always applies {RUST_NORM_METHOD!r}"
        )
    if not rust_supports_softclip_recovery(config.chunk.recover_softclip_signal):
        return (
            "recover_softclip_signal is not implemented in the Rust pipeline "
            "(it discards the pre-crop signal the recovery reads from)"
        )
    if config.chunk.mask_seq_side is not None:
        return (
            f"mask_seq_side={config.chunk.mask_seq_side!r} is set (sequence "
            "masking is not implemented in the Rust pipeline)"
        )
    return None


# ---------------------------------------------------------------------------
# Batch dispatch
#
# Both backends expose the same shape: an iterator of ``BatchOutcome``, one
# item per BAM batch, with several batches in flight at once. Neither is a
# serial loop, and neither should be turned back into one — see the module
# docstring for why the Rust path in particular looks like it could be.
# ---------------------------------------------------------------------------


def _iter_rust_batches(
    bam_path: Path,
    config: PrepareConfig,
    motif_searcher: MotifSearcher | None,
    chunk_size: int,
    min_mapq: int,
    num_workers: int,
    kmer_levels=None,
    bam_stats: BamFilterStats | None = None,
) -> Iterator[BatchOutcome]:
    """Yield a :class:`BatchOutcome` per batch, ``num_workers`` in flight.

    Threads, not processes: ``_prepare_batch_rust_with_failures`` releases the
    GIL for the entire Rust call — POD5 I/O included — so ``num_workers`` OS
    threads give ``num_workers`` genuinely concurrent readers, the same
    concurrency the multiprocessing fallback gets from its pool, without
    paying to pickle chunks back across a process boundary.

    Concurrency is the point, not a bonus. Most of the wall clock is spent in
    uninterruptible sleep waiting on page faults against an mmapped POD5 on a
    network filesystem, and the only lever on fault latency is having more of
    them outstanding at once.

    Batches are drained in submission order, so chunks come out in BAM order.
    At most ``2 * num_workers`` batches are queued, bounding resident signal to
    roughly ``2 * num_workers * chunk_size`` reads' worth.

    A batch whose call raises outright (a Rust panic, a config error) is
    reported as ``batch_failed=True`` rather than silently swallowed to an
    empty result -- the caller decides whether that is fatal (issue #265).
    A batch that returned no chunks despite reads being *found in the POD5*
    is reported as those reads failing, for the same reason; a batch whose
    reads were simply absent from a pre-filtered POD5 is not (issue #325).

    ``kmer_levels``: pre-built ``leech_core.KmerLevels`` handle (or ``None``),
    built ONCE by the caller and shared read-only across every concurrently
    dispatched batch -- see :func:`_prepare_batch_rust`.
    """
    batches = iter_read_info_batches(
        bam_path,
        batch_size=chunk_size,
        min_mapq=min_mapq,
        stats=bam_stats,
        include_reverse=_include_reverse(config),
    )
    max_in_flight = max(1, num_workers)
    window = 2 * max_in_flight

    with ThreadPoolExecutor(max_workers=max_in_flight, thread_name_prefix="leech-rust") as pool:
        pending: deque[tuple[int, Counter, Future]] = deque()
        exhausted = False

        while True:
            while not exhausted and len(pending) < window:
                try:
                    read_batch = next(batches)
                except StopIteration:
                    exhausted = True
                    break
                batch_attrition: Counter = Counter()
                pending.append(
                    (
                        len(read_batch),
                        batch_attrition,
                        pool.submit(
                            _prepare_batch_rust_with_failures,
                            read_batch,
                            config,
                            motif_searcher,
                            kmer_levels,
                            batch_attrition,
                        ),
                    )
                )

            if not pending:
                return

            n_reads, batch_attrition, future = pending.popleft()
            try:
                chunks, n_failed, n_submitted, n_missing = future.result()
            except Exception as e:
                logger.warning(f"Rust batch failed, skipping: {e}")
                yield BatchOutcome(n_reads, [], n_failed_reads=n_reads, batch_failed=True)
                continue

            # Reads that were FOUND in the POD5 and handed to the pipeline.
            # `n_submitted` alone conflates two batches that look identical
            # from here (issue #325): one where the pipeline misbehaved, and
            # one whose reads simply are not in a POD5 pre-filtered to a
            # subset of the BAM. Only the first is a failure, and on a
            # selective filter the second is *every* batch.
            n_attempted = n_submitted - n_missing
            if n_attempted > 0 and not chunks:
                # Real work went in (reads with a motif match, present in the
                # POD5) and nothing came back, with no exception raised. That
                # is the closest signal a Python driver has to "Rust dropped
                # every read in this batch" without a per-read outcome from
                # leech_core (issue #267/#258) -- treat every attempted read
                # as failed rather than letting it read as a clean "no motif"
                # batch. Reads absent from the POD5 are excluded from the
                # count, not merely from the trigger: they were never
                # attempted.
                n_failed = max(n_failed, n_attempted)
            yield BatchOutcome(
                n_reads,
                chunks,
                n_failed_reads=n_failed,
                n_reads_missing_from_pod5=n_missing,
                attrition=dict(batch_attrition),
            )


def _iter_python_batches(
    bam_path: Path,
    config: PrepareConfig,
    chunk_size: int,
    min_mapq: int,
    num_workers: int,
    bam_stats: BamFilterStats | None = None,
) -> Iterator[BatchOutcome]:
    """Yield a :class:`BatchOutcome` per batch from a pool of worker processes.

    Each worker keeps its own cached POD5 dataset reader (see
    ``leech.io.pod5_reader``), so the pool is also ``num_workers`` concurrent
    readers. Results arrive as they complete, not in BAM order.

    ``config`` and the motif searcher are resolved once per worker process by
    ``_init_worker`` rather than once per batch -- tasks carry ``(seq,
    read_batch)`` only (issue #275). See the ``_worker_config`` block above.

    Unlike the Rust path, a whole-batch failure here (e.g. the process-local
    POD5 fetch raising for a bad path, issue #166) is not caught: ``mp.Pool``
    re-raises a worker exception in the parent when the result is fetched,
    which already propagates out of this generator and fails the run loudly.
    ``batch_failed`` is therefore always False on this path -- there is
    nothing left to mark it on by the time control would reach here.
    """
    batch_sizes: dict[int, int] = {}

    def _worker_arg_stream():
        for seq, read_batch in enumerate(
            iter_read_info_batches(
                bam_path,
                batch_size=chunk_size,
                min_mapq=min_mapq,
                stats=bam_stats,
                include_reverse=_include_reverse(config),
            )
        ):
            batch_sizes[seq] = len(read_batch)
            yield (seq, read_batch)

    with mp.Pool(processes=num_workers, initializer=_init_worker, initargs=(config,)) as pool:
        for seq, chunk_results, n_failed, n_missing, attrition in pool.imap_unordered(
            _process_pooled_batch, _worker_arg_stream()
        ):
            yield BatchOutcome(
                batch_sizes.pop(seq, 0),
                chunk_results,
                n_failed_reads=n_failed,
                n_reads_missing_from_pod5=n_missing,
                attrition=attrition,
            )


#: Attrition causes (issue #514 S4) for a read whose reference could not be
#: resolved under ``anchor="reference"``: it is skipped, never re-anchored.
REFERENCE_CAUSES = ("no_reference", "reference_mismatch")

#: Causes a read can be lost to between the BAM and the corpus (issue #395).
ATTRITION_CAUSES = (
    "no_reference",
    "reference_mismatch",
    "no_motif",
    "indel",
    "unmapped_junction",
    "length",
    "no_chunks",
    "missing_from_pod5",
    "failed",
)


def _attrition_summary(
    label: str | None,
    total_reads: int,
    reads_with_chunks: int,
    missing_from_pod5: int,
    failed: int,
    causes: Counter,
) -> dict:
    """Per-class read attrition by cause, as logged and written to ``prepare_config.json``.

    ``prepare`` runs one label at a time, so the class is the run's ``--label``
    (``""`` when unset). The ``indel`` and ``unmapped_junction`` rows are the
    ones ``--skip-motif-indels`` / ``require_query_mapping`` act on, and they
    fall unevenly on classes -- which is why this is reported per class.
    """
    counts = {c: int(causes.get(c, 0)) for c in ATTRITION_CAUSES}
    counts["missing_from_pod5"] = missing_from_pod5
    counts["failed"] = failed
    cls = label or ""
    summary = {cls: {"reads": total_reads, "reads_with_chunks": reads_with_chunks, "lost": counts}}
    lost = ", ".join(f"{k}={v}" for k, v in counts.items())
    logger.info(
        f"Read attrition [class={cls or '<unlabelled>'}]: {reads_with_chunks}/{total_reads} "
        f"reads kept; lost: {lost}"
    )
    gated = counts["indel"] + counts["unmapped_junction"]
    if gated:
        logger.warning(
            f"{gated} read(s) of class {cls or '<unlabelled>'} were dropped by the junction "
            f"gate (indel={counts['indel']}, unmapped_junction={counts['unmapped_junction']}). "
            f"This is class-selective: compare against the other classes' attrition before "
            f"training, since it shifts the class prior and selects easier reads."
        )
    return summary


def _refinement_requested(config) -> bool:
    """Whether this run asked for the map to go through the refinement DP.

    The same condition both backends act on: a level table (the refiner), the
    flag, and ``scale_iters >= 0`` (``-1`` means "table for residual channels,
    no DP" on both sides). ``getattr``: dispatch tests use a bare stand-in config.
    """
    signal = getattr(config, "signal", None)
    refiner = getattr(signal, "signal_refiner", None)
    return bool(
        getattr(signal, "refine_signal_map", False)
        and refiner is not None
        and getattr(refiner, "scale_iters", -1) >= 0
    )


def _refinement_summary(config, causes: Counter) -> dict:
    """Refinement outcome over the reads that had a focus base (issue #514 S10).

    ``reads_with_focus`` counts reads with at least one focus base that reached
    refinement -- the reads the Rust backend submits, and the same set on the
    Python backend, so both count identically. Written to
    ``prepare_config.json`` as ``refinement``.
    """
    requested = _refinement_requested(config)
    n_failed = int(causes.get(REFINE_FAILED, 0)) if requested else 0
    reads_with_focus = int(causes.get(REFINE_ATTEMPTED, 0)) if requested else 0
    return {
        "requested": requested,
        "reads_with_focus": reads_with_focus,
        "reads_refine_failed": n_failed,
        "refine_failed_fraction": (n_failed / reads_with_focus) if reads_with_focus else 0.0,
    }


def _check_refinement(refinement: dict, backend: str) -> None:
    """Warn on any refine failure; raise above ``MAX_FAILED_READ_FRACTION``.

    A read whose refinement fails keeps its move-table boundaries, so its chunks
    sit in a different base-to-signal frame from every refined read's -- the
    frame the model, its level-derived channels and the contract
    (``refine_revision``) all assume. A few such reads are ordinary (a DP band
    that cannot be built on a very short or degenerate read); most of a run
    failing is a systematic problem (a table for the wrong chemistry, a wrong
    centre index) and the corpus is refused for the same reason a mostly-failed
    prepare is (issue #265).
    """
    n_failed = refinement["reads_refine_failed"]
    if not refinement["requested"] or n_failed == 0:
        return
    total = refinement["reads_with_focus"]
    fraction = refinement["refine_failed_fraction"]
    if fraction > MAX_FAILED_READ_FRACTION:
        raise RuntimeError(
            f"prepare failed [{backend}]: signal-map refinement failed for {n_failed}/{total} "
            f"reads with a focus base ({100.0 * fraction:.1f}%), above the "
            f"{100.0 * MAX_FAILED_READ_FRACTION:.0f}% threshold "
            f"(leech.preparation.parallel.MAX_FAILED_READ_FRACTION). Their chunks would be "
            f"cut on the unrefined move-table map. Check that --kmer-table and "
            f"--kmer-center-idx match the chemistry, or pass --no-refine-signal-map."
        )
    logger.warning(
        f"Signal-map refinement failed for {n_failed}/{total} reads with a focus base "
        f"({100.0 * fraction:.2f}%) [{backend}]; their chunks use the unrefined move-table "
        f"map. Recorded as 'refinement' in prepare_config.json."
    )


def _count_reads_with_chunks(batch_chunks: list[dict]) -> int:
    """How many distinct reads in one batch produced at least one chunk.

    Distinct read ids rather than ``len(batch_chunks)``: all-bases mode emits
    many chunks per read, and the figure this feeds is a read yield. Counted
    per batch, so a read split across two batches by a supplementary alignment
    counts once per batch — close enough for a yield, and the alternative is
    holding every read id of the run in memory.
    """
    return len({c["read_id"] for c in batch_chunks})


class _ThroughputMonitor:
    """Reports achieved reads/s so a backend regression is visible immediately.

    Issue #176 cost a 12-hour cluster allocation to a backend that was ~10-80x
    slower than the one it replaced, because nothing in the log reported a rate
    to compare against.
    """

    def __init__(self, backend: str) -> None:
        self.backend = backend
        self.start = time.monotonic()

    def elapsed(self) -> float:
        return max(time.monotonic() - self.start, 1e-9)

    def reads_per_second(self, total_reads: int) -> float:
        return total_reads / self.elapsed()

    def log_progress(self, batches: int, total_reads: int, total_chunks: int) -> None:
        logger.info(
            f"Progress [{self.backend}]: {batches} batches, {total_reads} reads | "
            f"{total_chunks} chunks extracted | "
            f"{self.reads_per_second(total_reads):.0f} reads/s"
        )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def _select_prepare_backend(config: PrepareConfig, backend_choice: str) -> bool:
    """Resolve ``--backend`` against availability and config support.

    One place decides, so the log line and the dispatch cannot disagree.
    ``"rust"`` is a demand and raises rather than silently falling back --
    a forced run that quietly took the other path measures nothing.
    """
    if backend_choice not in {"auto", "rust", "python"}:
        raise ValueError(f"unknown backend {backend_choice!r}; expected auto, rust, or python")

    rust_available = HAS_RUST and _rs_extract_training_chunks is not None
    reason = rust_prepare_unsupported_reason(config)

    if backend_choice == "python":
        if rust_available:
            logger.info("Using Python workers: --backend python")
        return False

    if backend_choice == "rust":
        if not rust_available:
            raise RuntimeError(
                "--backend rust: leech_core is not importable. Build it with rust/build.sh, "
                "or use --backend auto."
            )
        if reason is not None:
            raise RuntimeError(
                f"--backend rust: the Rust pipeline cannot serve this config: {reason}"
            )
        return True

    if reason is not None and rust_available:
        logger.warning(f"Using Python workers instead of the Rust pipeline: {reason}")
    return rust_available and reason is None


def prepare_training_data_parallel(
    bam_path: Path,
    config: PrepareConfig,
    num_workers: int = 8,
    chunk_size: int = 100,
    min_mapq: int = 0,
    chunk_sink: Callable[[list[dict]], None] | None = None,
    backend_choice: str = "auto",
) -> tuple[list[dict[str, np.ndarray | str | int | None]], dict[str, Any]]:
    """
    Prepare training data from BAM and POD5 files using multiprocessing.

    Streams BAM reads in mega-batches so processing overlaps with BAM
    iteration rather than waiting for the entire BAM to be read first.

    ``num_workers`` sets the number of batches in flight on either backend:
    threads for Rust, worker processes for the Python fallback. It is not
    advisory on either path.

    Logs achieved reads/s as it goes, so a backend that is slower than the one
    it replaced shows up in the first progress line rather than at the end of
    the allocation.

    Args:
        bam_path: Path to BAM file with alignments
        config: Preparation configuration
        num_workers: Number of parallel workers
        chunk_size: Number of reads to process per worker batch
        min_mapq: Minimum mapping quality
        chunk_sink: Optional callback handed each batch's chunks as it
            completes. When given, chunks are NOT accumulated and the returned
            list is empty — the sink owns them. This is how ``data prepare``
            writes a corpus without ever holding it (#211); see
            :class:`~leech.chunking.ChunkSpool`. The statistics are the same
            either way.
        backend_choice: ``"auto"`` picks Rust when it is available and can
            serve the config; ``"rust"`` raises if it cannot; ``"python"``
            forces the worker pool. Forcing is a measurement tool -- the two
            backends produce identical chunks, so the only thing that differs
            is throughput.

    Returns:
        Tuple of (chunks, statistics). ``chunks`` is empty when ``chunk_sink``
        is given.
    """
    use_rust = _select_prepare_backend(config, backend_choice)
    backend = "Rust (rayon)" if use_rust else "Python (multiprocessing)"
    # Name the dispatch, not just the backend. `leech_core` is a separate
    # package from `leech`, so a freshly built extension can sit alongside a
    # stale `leech` — new Rust, old serial driver — and the only symptom is
    # being slow. A build that does not print "batches in flight" is that
    # pairing (#176).
    dispatch = "threads" if use_rust else "processes"
    logger.info(
        f"Starting parallel data preparation with {num_workers} workers "
        f"[{backend}, {num_workers} batches in flight via {dispatch}]"
    )

    # Estimate total reads from BAM index for progress bar (O(1), may be None)
    try:
        estimated_reads = count_bam_reads(bam_path)
        estimated_batches = max(1, estimated_reads // chunk_size)
        logger.info(f"BAM index reports ~{estimated_reads} mapped reads")
    except Exception:
        estimated_reads = None
        estimated_batches = None

    all_chunks: list[dict[str, np.ndarray | str | int | None]] = []
    total_reads = 0
    total_chunks = 0
    reads_with_chunks = 0
    batches_completed = 0
    total_failed_reads = 0
    total_missing_from_pod5 = 0
    failed_batches = 0
    total_attrition: Counter = Counter()
    # Records the BAM reader dropped before any read reached a worker, by
    # reason -- including reverse-strand alignments and split reads, which are
    # excluded under `strand_policy: "forward"` (issue #514 S3).
    bam_stats = BamFilterStats()

    use_progress_bar = sys.stdout.isatty()
    monitor = _ThroughputMonitor(backend)

    if use_rust:
        # Rust path. Batches are dispatched CONCURRENTLY (see _iter_rust_batches);
        # the Rust call releases the GIL for POD5 I/O and for per-read work.
        logger.info("Streaming BAM reads with Rust-accelerated chunk extraction...")

        # Setup motif searcher (Python-side, needed for position finding)
        if config.motif.motif is not None:
            motif_searcher = get_motif_searcher(
                mode=config.motif.motif_reference,
                reference_sequences=config.motif.reference_sequences,
                skip_indels=config.motif.skip_motif_indels,
                require_query_mapping=config.motif.require_query_mapping,
                anchor=config.signal.anchor,
            )
        else:
            motif_searcher = None

        # Build the k-mer refinement table's Rust handle ONCE for the whole
        # run, rather than letting every concurrently dispatched batch convert
        # the same 262,144-entry dict itself (issue #259). `None` when
        # refinement isn't configured -- `_prepare_batch_rust` handles that.
        kmer_levels = _resolve_kmer_levels(config)

        results = _iter_rust_batches(
            bam_path,
            config,
            motif_searcher,
            chunk_size=chunk_size,
            min_mapq=min_mapq,
            num_workers=num_workers,
            kmer_levels=kmer_levels,
            bam_stats=bam_stats,
        )
    else:
        # Python multiprocessing fallback: one worker process per batch, each
        # holding its own cached POD5 dataset reader.
        logger.info("Streaming BAM reads and processing in parallel...")
        results = _iter_python_batches(
            bam_path,
            config,
            chunk_size=chunk_size,
            min_mapq=min_mapq,
            num_workers=num_workers,
            bam_stats=bam_stats,
        )

    if use_progress_bar:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TextColumn("[cyan]{task.fields[chunks_extracted]} chunks extracted"),
            TextColumn("[magenta]{task.fields[rate]}"),
        ) as progress:
            task = progress.add_task(
                f"Processing reads [{backend}]",
                total=estimated_batches,
                chunks_extracted=0,
                rate="",
            )

            for outcome in results:
                total_reads += outcome.n_reads
                batches_completed += 1
                reads_with_chunks += _count_reads_with_chunks(outcome.chunks)
                total_chunks += len(outcome.chunks)
                total_failed_reads += outcome.n_failed_reads
                total_missing_from_pod5 += outcome.n_reads_missing_from_pod5
                total_attrition.update(outcome.attrition)
                failed_batches += int(outcome.batch_failed)
                if chunk_sink is None:
                    all_chunks.extend(outcome.chunks)
                else:
                    chunk_sink(outcome.chunks)
                del outcome
                progress.update(
                    task,
                    completed=batches_completed,
                    chunks_extracted=total_chunks,
                    rate=f"{monitor.reads_per_second(total_reads):.0f} reads/s",
                )

            # Fix total if estimate was off
            progress.update(task, total=batches_completed, completed=batches_completed)
    else:
        log_interval = max(1, (estimated_batches or 50) // 20)
        for outcome in results:
            total_reads += outcome.n_reads
            batches_completed += 1
            reads_with_chunks += _count_reads_with_chunks(outcome.chunks)
            total_chunks += len(outcome.chunks)
            total_failed_reads += outcome.n_failed_reads
            total_missing_from_pod5 += outcome.n_reads_missing_from_pod5
            total_attrition.update(outcome.attrition)
            failed_batches += int(outcome.batch_failed)
            if chunk_sink is None:
                all_chunks.extend(outcome.chunks)
            else:
                chunk_sink(outcome.chunks)
            del outcome
            if batches_completed % log_interval == 0:
                monitor.log_progress(batches_completed, total_reads, total_chunks)

    if bam_stats.total_dropped:
        logger.info(f"{bam_stats.summary()}.")
    raise_if_strand_excluded_everything(bam_stats, total_reads)
    if total_reads == 0:
        return [], {
            "bam_filter": bam_stats.to_dict(),
            "total_reads": 0,
            "reads_with_motif": 0,
            "reads_without_motif": 0,
            "reads_missing_from_pod5": 0,
            "total_chunks": 0,
            "failed_reads": 0,
            "failed_batches": 0,
            "attrition": {},
        }

    # `reads_with_motif` counts READS that yielded at least one chunk, the same
    # thing it counts in the sequential orchestrator. It used to be
    # `len(all_chunks)`, which is chunks, and which therefore reported a yield
    # of 100% no matter how many reads the backend had dropped.
    #
    # `reads_without_motif` excludes failed reads (issue #265) -- it used to
    # be `total_reads - reads_with_chunks`, which silently folded every read
    # from an outright-failed batch or a per-read exception into "no motif
    # found", so a systematic failure (a Rust panic on every call, a bad
    # config) looked identical in the log to a healthy run with a strict
    # motif. `failed_reads`/`failed_batches` are their own bucket now, and so
    # are reads this POD5 simply does not carry (issue #325).
    # Reads whose reference could not be resolved are their own bucket too (#514
    # S4): neither "no motif" nor failures, and never re-anchored.
    reads_unresolved = sum(total_attrition.get(c, 0) for c in REFERENCE_CAUSES)
    reference_source = {
        k.split(":", 1)[1]: v
        for k, v in total_attrition.items()
        if k.startswith("reference_source:")
    }
    # (`getattr`: dispatch tests drive this with a bare stand-in config.)
    anchor = getattr(getattr(config, "signal", None), "anchor", None)
    if anchor == "reference" and total_reads > 0 and reads_unresolved >= total_reads:
        from leech.io.reference import REFERENCE_FIXES

        raise RuntimeError(
            f"anchor=reference but none of the {total_reads} reads resolved a reference "
            f"({total_attrition.get('no_reference', 0)} had no MD tag and no FASTA covering "
            f"them, {total_attrition.get('reference_mismatch', 0)} disagreed with the FASTA). "
            f"To fix: {REFERENCE_FIXES}; or use --anchor basecall."
        )
    reads_without_motif = max(
        0,
        total_reads
        - reads_with_chunks
        - total_failed_reads
        - total_missing_from_pod5
        - reads_unresolved,
    )
    refinement = _refinement_summary(config, total_attrition)
    stats = {
        "bam_filter": bam_stats.to_dict(),
        "reference_source": reference_source,
        "refinement": refinement,
        "reads_unresolved_reference": reads_unresolved,
        "total_reads": total_reads,
        "reads_with_motif": reads_with_chunks,
        "reads_without_motif": reads_without_motif,
        "reads_missing_from_pod5": total_missing_from_pod5,
        "total_chunks": total_chunks,
        "failed_reads": total_failed_reads,
        "failed_batches": failed_batches,
        "attrition": _attrition_summary(
            getattr(getattr(config, "labeling", None), "label", None),
            total_reads,
            reads_with_chunks,
            total_missing_from_pod5,
            total_failed_reads,
            total_attrition,
        ),
    }

    logger.info(
        f"Parallel processing complete [{backend}]: extracted {total_chunks} chunks "
        f"from {total_reads} reads in {monitor.elapsed():.1f}s "
        f"({monitor.reads_per_second(total_reads):.0f} reads/s)"
    )
    # Read yield, always, on both backends. The backends must agree on this
    # number; when they did not, the Rust one silently dropped ~1% of reads and
    # it took a performance comparison to notice (issue #185). A figure in the
    # log is what makes the next such divergence a one-line diff.
    #
    # Failed reads/batches are broken out from "no motif" explicitly (issue
    # #265): folding them together is exactly what let a total-failure run
    # (a Rust panic on every batch) read as a clean "no motif found" result.
    # Reads absent from the POD5 are their own bucket for the mirror-image
    # reason (issue #325): they are expected against a pre-filtered POD5, so
    # they must not read as failures -- but a run that extracted from a
    # fraction of its BAM should say so in one line rather than leave it to
    # be inferred from a yield percentage.
    logger.info(
        f"Read yield [{backend}]: {reads_with_chunks}/{total_reads} reads produced chunks "
        f"({100.0 * reads_with_chunks / total_reads:.2f}%); "
        f"{reads_without_motif} had no motif match; "
        + (
            f"{reads_unresolved} had no resolvable reference (skipped, not re-anchored; "
            f"sources: {reference_source}); "
            if reads_unresolved or reference_source
            else ""
        )
        + f"{total_missing_from_pod5} were absent from the POD5 "
        f"({100.0 * total_missing_from_pod5 / total_reads:.2f}%); "
        f"{total_failed_reads} failed during processing"
        + (f" across {failed_batches} failed batch(es)" if failed_batches else "")
        + (
            f"; refinement failed for {refinement['reads_refine_failed']}/"
            f"{refinement['reads_with_focus']} reads with a focus base "
            f"(cut on the move-table map)"
            if refinement["requested"]
            else ""
        )
    )

    if failed_batches > 0:
        raise RuntimeError(
            f"prepare failed [{backend}]: {failed_batches} of {batches_completed} "
            f"batch(es) failed outright rather than rejecting individual reads. "
            f"This usually means a systematic problem -- a Rust panic or error on "
            f"every call, a bad config, a dtype mismatch -- not a few reads with "
            f"indels or missing signal. Check the warnings above for the "
            f"underlying error(s). {total_reads} reads seen, {total_failed_reads} "
            f"reads counted as failed."
        )

    # Measured against the reads that were actually ATTEMPTED, not every read
    # in the BAM (issue #325). A POD5 pre-filtered to a subset of the BAM's
    # reads is a supported pairing, and those reads were never processed --
    # leaving them in the denominator would let a genuinely broken run hide
    # behind them: 100 reads present and 60 of them failing shows as 6% of a
    # 1000-read BAM and never trips. Zero attempted reads is not a failure
    # this check can speak to; `handle_prepare` raises on the resulting zero
    # chunks, and the stats say how many reads the POD5 was missing.
    reads_attempted = total_reads - total_missing_from_pod5
    failed_fraction = total_failed_reads / reads_attempted if reads_attempted > 0 else 0.0
    if failed_fraction > MAX_FAILED_READ_FRACTION:
        raise RuntimeError(
            f"prepare failed [{backend}]: {total_failed_reads}/{reads_attempted} reads "
            f"({100.0 * failed_fraction:.1f}%) failed during processing, above the "
            f"{100.0 * MAX_FAILED_READ_FRACTION:.0f}% threshold "
            f"(leech.preparation.parallel.MAX_FAILED_READ_FRACTION). This usually "
            f"means a systematic problem -- a bad config, a corrupted POD5, a "
            f"dtype error hit on nearly every read -- not ordinary per-read "
            f"dropout. Check the warnings above for the underlying error(s). "
            f"({total_reads} reads seen, {total_missing_from_pod5} of them absent "
            f"from the POD5 and therefore never attempted.)"
        )

    _check_refinement(refinement, backend)

    return all_chunks, stats

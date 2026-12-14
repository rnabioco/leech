"""
Handler for the 'prepare' command.

This module contains the business logic for preparing training data from
POD5 and BAM files, including parallel processing, splitting, and result display.
"""

import csv
import logging
from pathlib import Path
from typing import Any

from rich.table import Table

from leech.cli_config import make_console
from leech.constants import DEFAULT_SEED

logger = logging.getLogger("leech.commands.prepare")
console = make_console()


def _load_focus_tsv(path: Path) -> dict[str, tuple[int, int]]:
    """Load a focus TSV into ``{read_id: (label_int, anchor_sample)}``.

    Required columns (tab-separated, one header row): ``read_id`` (UUID
    string matching POD5/BAM read IDs), ``label_int`` (0-based class
    index), ``anchor_sample`` (signal-sample offset to center the chunk
    on; typically an adapter-region midpoint).
    """
    mapping: dict[str, tuple[int, int]] = {}
    with path.open("r", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        required = {"read_id", "label_int", "anchor_sample"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"focus TSV {path} missing columns: {sorted(missing)}; expected {sorted(required)}"
            )
        for row in reader:
            read_id = row["read_id"].strip()
            if not read_id:
                continue
            mapping[read_id] = (int(row["label_int"]), int(row["anchor_sample"]))
    return mapping


def _check_spill_space(spill_dir: Path, estimated_bytes: int | None = None) -> None:
    """Log the spill directory and its free space; refuse if it cannot hold the corpus.

    The spill needs the corpus once, and the final .npz needs it again in the
    output directory. The corpus size is rarely knowable before extraction, so
    without an estimate this only warns that it cannot check.
    """
    import shutil

    free = shutil.disk_usage(spill_dir).free
    logger.info(
        f"Chunks are spooled to temporary files in {spill_dir} ({free / 2**30:.1f} GiB free) "
        f"while they are extracted; the .npz is then written to the output directory, "
        f"so that needs room for the corpus as well"
    )
    if estimated_bytes is None:
        logger.warning(
            f"Corpus size is not known up front; cannot check that {spill_dir} has room for it"
        )
    elif free < estimated_bytes:
        raise RuntimeError(
            f"Spill directory {spill_dir} has {free / 2**30:.1f} GiB free but the corpus is "
            f"estimated at {estimated_bytes / 2**30:.1f} GiB; pass --spill-dir to a larger volume"
        )


def handle_prepare(
    pod5: Path,
    bam: Path,
    output_dir: Path,
    motif: str | None = None,
    motif_offset: int = 0,
    motif_reference: str = "fasta",
    reference_fasta: Path | None = None,
    skip_motif_indels: bool = False,
    require_query_mapping: bool = True,
    label: str | None = None,
    min_mapq: int = 0,
    train_split: float = 0.7,
    val_split: float = 0.15,
    seed: int | None = DEFAULT_SEED,
    no_split: bool = False,
    compress: bool = True,
    workers: int = 8,
    chunk_size: int = 100,
    backend: str = "auto",
    base_justify: str = "center",
    feature_start: int | None = None,
    feature_end: int | None = None,
    reverse_signal: bool = True,
    chemistry: str | None = None,
    strand: str | None = None,
    focus_positions: Path | None = None,
    max_chunks_per_read: int | None = None,
    min_samples_per_base: float | None = None,
    max_samples_per_base: float | None = None,
    anchor: str = "reference",
    signal_norm: str = "median_mad",
    pa_mean: float | None = None,
    pa_stdev: float | None = None,
    refine_signal_map: bool = True,
    kmer_table: Path | None = None,
    scale_iters: int = 2,
    kmer_center_idx: int | None = None,
    signal_context: tuple[int, int] | None = None,
    signal_context_bases: tuple[int, int] | None = None,
    signal_len: int | None = None,
    focus_tsv: Path | None = None,
    recover_softclip_signal: bool = False,
    mask_seq_side: str | None = None,
    feature_channels: list[str] | None = None,
    spill_dir: Path | None = None,
    label_quality_table: Path | None = None,
    label_divergence_position: int | None = None,
    allow_window_past_divergence: bool = False,
) -> dict[str, Any]:
    """
    Handle the prepare command logic.

    Args:
        pod5: Path to POD5 file with raw signal
        bam: Path to BAM file with alignments and mv tags
        output_dir: Output directory for training chunks
        spill_dir: Directory for the ChunkSpool's temporary files (default:
            ``output_dir``). Created if missing; the final .npz still lands in
            ``output_dir``. Node-local ``$TMPDIR`` is a good choice when the
            node has room for the corpus.
        label_quality_table: TSV/CSV/Parquet of ``read_id``, ``label_quality``.
            Each chunk gets its read's score (None when absent). A number, not
            a keep flag: ``model train --min-label-quality`` gates it (#398).
        motif: Sequence motif to extract (e.g., "CCAGGC")
        motif_offset: Offset within motif for focus base
        motif_reference: Where to search for motif ("fasta" or "bam")
        reference_fasta: External reference FASTA file
        skip_motif_indels: Skip reads with indels in motif region
        require_query_mapping: Require the reference motif to map cleanly to
            query coords. False keeps reads whose motif basecalled badly
            (anchor='reference' only); the chunk position is unchanged.
        label: Label identifier for this sample
        min_mapq: Minimum mapping quality
        train_split: Fraction of data for training
        val_split: Fraction of data for validation
        seed: Random seed for reproducibility
        no_split: Extract chunks without splitting
        workers: Number of batches in flight during extraction (every value,
            including 1, goes through the same parallel dispatcher -- see
            ``prepare_training_data_parallel``)
        chunk_size: Number of reads to process per worker batch
        mask_seq_side: "left", "right", or None (default). Blanks ('N')
            sequence-branch bases strictly to that side of the focus base in
            both `sequence` and `sequence_with_kmer_context`, baked into the
            corpus (leech#256). Forces the Python extraction path -- see
            `rust_prepare_unsupported_reason`.
        feature_channels: Comma-list of feature-channel names selecting and
            ordering the corpus's feature rows (issue #358). ``None``
            (default) means :data:`~leech.constants.DEFAULT_FEATURE_CHANNELS`
            -- the historical twelve, verbatim, so an unset flag reproduces
            every corpus prepared before this existed byte-identically. The
            single-token list ``["all"]`` expands to
            :data:`~leech.constants.ALL_FEATURE_CHANNELS` (the twelve plus
            ``level_skew``/``level_kurtosis``), so a corpus can be prepared
            with every known channel once and `model train --feature-channels`
            can pick a subset per run without re-preparing. Whichever way it
            resolves, the *expanded* list is what's recorded --
            ``prepare_config.json`` never stores the literal word "all".
            Recorded in ``prepare_config.json``; `model train` carries it into
            the checkpoint's ``config.json`` and `leech predict` extracts
            exactly that list. Unknown names are refused here, before any
            read is touched.
        label_divergence_position: 0-based position, counted from the first
            base of ``motif``, where the label-defining sequence starts (issue
            #402). Requires ``motif``; refused with ``focus_tsv``. The window
            this run would store is checked against it before any read is
            touched, and a window in which any present input can carry the
            identity of a base at or past that point raises ``ValueError`` --
            see :mod:`leech.leakage` for the reach table. ``None`` (default)
            declares nothing and checks nothing.
        allow_window_past_divergence: Proceed anyway; the corpus is recorded
            with ``label_divergence.status == "override"``.
        focus_positions: BED of sites (contig, 0-based start/end, optional
            strand) a chunk may be centred on; filters the motif's focus
            bases, or defines them without a motif. Needs ``anchor="reference"``.
        max_chunks_per_read: Cap on chunks per read, drawn deterministically
            from the seed and read id. ``None`` resolves from the chemistry
            (15 for ``dna-r10``, no cap otherwise); ``0`` means no cap.
        strand: ``"forward"`` (exclude reverse-strand alignments) or ``"both"``
            (orient them; needs ``anchor="reference"`` and refuses FASTA-mode
            motif search). ``None`` resolves from the chemistry: ``both`` for
            dna-r10, ``forward`` otherwise (issue #514 D6/S8).

    Returns:
        Dictionary with extraction statistics
    """

    resolved_feature_channels = _resolve_feature_channels(feature_channels)

    if signal_context_bases is not None and signal_context is not None:
        raise ValueError("--signal-context and --signal-context-bases are mutually exclusive")

    kmer_table, kmer_center_idx = _resolve_chemistry(
        chemistry, reverse_signal, refine_signal_map, kmer_table, kmer_center_idx
    )
    strand = _resolve_strand(strand, chemistry, anchor, motif_reference, motif, focus_tsv)
    max_chunks_per_read, focus_sites = _resolve_focus_selection(
        motif, focus_positions, anchor, max_chunks_per_read, chemistry
    )
    rate_floor, rate_ceiling = _resolve_rate_bounds(
        chemistry,
        min_samples_per_base,
        max_samples_per_base,
        label_divergence_position,
        signal_context_bases,
    )
    chemistry_verification, basecaller_provenance = _verify_data_provenance(chemistry, pod5, bam)
    resolved_signal_len = _resolve_signal_window(
        signal_context_bases, signal_len, rate_ceiling, chemistry
    )
    label_divergence_block = _check_label_divergence(
        label_divergence_position=label_divergence_position,
        allow_window_past_divergence=allow_window_past_divergence,
        refine_signal_map=refine_signal_map,
        kmer_table=kmer_table,
        kmer_center_idx=kmer_center_idx,
        motif=motif,
        motif_offset=motif_offset,
        focus_tsv=focus_tsv,
        feature_start=feature_start,
        feature_end=feature_end,
        base_justify=base_justify,
        signal_context=signal_context,
        signal_context_bases=signal_context_bases,
        rate_floor=rate_floor,
        feature_channels=resolved_feature_channels,
        mask_seq_side=mask_seq_side,
    )
    samples_per_base_block = _measure_samples_per_base(
        bam, rate_floor, rate_ceiling, label_divergence_position, signal_context_bases
    )

    logger.info(f"Preparing data from {pod5} and {bam}")
    logger.info(f"Motif reference mode: {motif_reference}")
    logger.info(f"Anchor mode: {anchor}, Signal norm: {signal_norm}")

    signal_refiner, kmer_table = _build_signal_refiner(
        refine_signal_map, kmer_table, scale_iters, kmer_center_idx
    )
    # `workers` sets the number of batches in flight on the parallel
    # dispatcher, at every value including 1 (issue #275) -- clamp a
    # nonpositive value rather than handing mp.Pool/ThreadPoolExecutor a
    # `processes`/`max_workers` of 0, which raises.
    workers = max(1, workers)
    logger.info(f"{workers} batch(es) in flight, {chunk_size} reads per batch")
    if recover_softclip_signal:
        logger.info(
            "--recover-softclip-signal is not implemented in the Rust extraction "
            "path, so preparation will use the Python multiprocessing workers. "
            "Chunks are correct either way; this only costs throughput."
        )
    if mask_seq_side is not None:
        logger.info(
            f"Masking sequence-branch bases {mask_seq_side} of the focus base "
            "(--mask-seq-left-of-focus/--mask-seq-right-of-focus); this is not "
            "implemented in the Rust extraction path, so preparation will use "
            "the Python multiprocessing workers."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    focus_map = _load_focus_map(focus_tsv)
    reference_sequences = _load_reference_sequences(
        bam, reference_fasta, focus_map, motif_reference, motif
    )

    config = _build_prepare_config(
        pod5=pod5,
        reverse_signal=reverse_signal,
        anchor=anchor,
        signal_norm=signal_norm,
        pa_mean=pa_mean,
        pa_stdev=pa_stdev,
        refine_signal_map=refine_signal_map,
        scale_iters=scale_iters,
        signal_refiner=signal_refiner,
        kmer_table=kmer_table,
        feature_channels=resolved_feature_channels,
        motif=motif,
        motif_offset=motif_offset,
        motif_reference=motif_reference,
        reference_sequences=reference_sequences,
        skip_motif_indels=skip_motif_indels,
        require_query_mapping=require_query_mapping,
        focus_sites=focus_sites,
        max_chunks_per_read=max_chunks_per_read,
        seed=seed,
        base_justify=base_justify,
        feature_start=feature_start,
        feature_end=feature_end,
        signal_context=signal_context,
        recover_softclip_signal=recover_softclip_signal,
        signal_context_bases=signal_context_bases,
        resolved_signal_len=resolved_signal_len,
        mask_seq_side=mask_seq_side,
        label=label,
        focus_map=focus_map,
        reference_fasta=reference_fasta,
        label_divergence_block=label_divergence_block,
        samples_per_base_block=samples_per_base_block,
        chemistry=chemistry,
        chemistry_verification=chemistry_verification,
        basecaller_provenance=basecaller_provenance,
        strand=strand,
    )

    prepare_config_path = _write_prepare_config(config, output_dir)

    result = _extract_and_write(
        config=config,
        bam=bam,
        output_dir=output_dir,
        prepare_config_path=prepare_config_path,
        spill_dir=spill_dir,
        label_quality_table=label_quality_table,
        compress=compress,
        workers=workers,
        chunk_size=chunk_size,
        min_mapq=min_mapq,
        backend=backend,
        seed=seed,
        no_split=no_split,
        train_split=train_split,
        val_split=val_split,
    )

    # Zero chunks fails the run rather than warning and returning (issue
    # #265). The branch in `_extract_and_write` already raises earlier with
    # richer stats attached, so this check is not reachable as the code stands
    # today. It is kept as a general safety net rather than removed:
    # `handle_prepare` should never silently exit 0 on a run that produced
    # nothing, and a future code path that forgets its own zero-chunk guard
    # would otherwise reach `_display_prepare_results` below and divide by
    # zero on the split percentages.
    if result.get("n_chunks", 0) == 0:
        raise RuntimeError(
            f"0 chunks extracted. Common causes: indels at motif site, "
            f"insufficient context, or MAPQ filtering (--min-mapq={min_mapq})."
        )

    # Display results
    _display_prepare_results(result, no_split)

    return result


def _resolve_feature_channels(feature_channels: list[str] | None) -> list[str]:
    """Expand/validate ``--feature-channels`` (issue #358), before any read is touched."""
    from leech.constants import (
        ALL_FEATURE_CHANNELS,
        DEFAULT_FEATURE_CHANNELS,
        validate_feature_channels,
    )

    # "all" is only special as the sole token (issue #358 follow-up: channel
    # ablation) -- a list that merely contains it alongside real names falls
    # through unchanged and is refused below by validate_feature_channels,
    # same as any other unknown name, rather than silently swallowing them.
    if feature_channels and len(feature_channels) == 1 and feature_channels[0].lower() == "all":
        resolved_feature_channels = list(ALL_FEATURE_CHANNELS)
    elif feature_channels:
        resolved_feature_channels = list(feature_channels)
    else:
        resolved_feature_channels = list(DEFAULT_FEATURE_CHANNELS)
    # Refused here, before any read is touched or any worker is spawned
    # (issue #358) -- a typo surfacing minutes into a parallel prepare run,
    # inside a worker, is a much worse failure than a `ValueError` up front.
    validate_feature_channels(resolved_feature_channels)
    logger.info(f"Feature channels ({len(resolved_feature_channels)}): {resolved_feature_channels}")
    return resolved_feature_channels


def _resolve_chemistry(
    chemistry: str | None,
    reverse_signal: bool,
    refine_signal_map: bool,
    kmer_table: Path | None,
    kmer_center_idx: int | None,
) -> tuple[Path | None, int | None]:
    """Chemistry guard (issue #148) plus the k-mer centre index (issue #514 D4/S11)."""
    # Contradictions and a missing level table fail here; the implicit
    # direct-RNA defaults warn.
    from leech.chemistry import enforce_chemistry

    kmer_table = enforce_chemistry(chemistry, reverse_signal, refine_signal_map, kmer_table)
    if refine_signal_map:
        # The center index (issue #514 D4/S11): explicit wins; dna-r10/custom
        # take the table's dominant base; rna004 keeps the midpoint. Resolved
        # here, before the label-divergence guard reads its lookahead.
        from leech.chemistry import resolve_chemistry_center_idx

        kmer_center_idx = resolve_chemistry_center_idx(chemistry, kmer_table, kmer_center_idx)
    return kmer_table, kmer_center_idx


def _resolve_strand(
    strand: str | None,
    chemistry: str | None,
    anchor: str,
    motif_reference: str,
    motif: str | None,
    focus_tsv: Path | None,
) -> str:
    """Strand policy (issue #514 D6/S8), checked before any read is read."""
    from leech.io.orientation import resolve_strand_policy, validate_strand_policy

    strand = resolve_strand_policy(strand, chemistry, anchor=anchor)
    validate_strand_policy(
        strand,
        anchor=anchor,
        motif_reference=motif_reference,
        motif=None if focus_tsv is not None else motif,
    )
    logger.info(f"Strand policy: {strand}")
    return strand


def _resolve_focus_selection(
    motif: str | None,
    focus_positions: Path | None,
    anchor: str,
    max_chunks_per_read: int | None,
    chemistry: str | None,
) -> tuple[int | None, Any]:
    """Genome-scale focus selection (issue #514 S9): motif, BED sites, per-read cap."""
    from leech.io.focus_positions import FocusPositions, default_max_chunks_per_read
    from leech.io.motif_search import validate_motif

    if motif is not None:
        validate_motif(motif)  # before any read, not mid-run in a worker
    if focus_positions is not None and anchor != "reference":
        raise ValueError(
            "--focus-positions names genomic sites, so it needs --anchor reference "
            f"(got --anchor {anchor})."
        )
    if max_chunks_per_read is None:
        max_chunks_per_read = default_max_chunks_per_read(chemistry)
    elif max_chunks_per_read < 0:
        raise ValueError(f"--max-chunks-per-read must be >= 0, got {max_chunks_per_read}")
    if max_chunks_per_read == 0:
        max_chunks_per_read = None
    focus_sites = None
    if focus_positions is not None:
        focus_sites = FocusPositions.from_bed(focus_positions)
        logger.info(f"Focus positions: {focus_sites.n_sites} sites from {focus_positions}")
    logger.info(
        "Max chunks per read: " + (str(max_chunks_per_read) if max_chunks_per_read else "no cap")
    )
    return max_chunks_per_read, focus_sites


def _resolve_rate_bounds(
    chemistry: str | None,
    min_samples_per_base: float | None,
    max_samples_per_base: float | None,
    label_divergence_position: int | None,
    signal_context_bases: tuple[int, int] | None,
) -> tuple[float | None, float | None]:
    """Translocation-rate bounds (issue #514 S7): per chemistry, never inherited across them.

    DNA has none measured, so a path that needs one is explicit.
    """
    from leech.chemistry import samples_per_base_bounds

    chem_bounds = samples_per_base_bounds(chemistry)
    rate_floor = (
        min_samples_per_base
        if min_samples_per_base is not None
        else (chem_bounds[0] if chem_bounds else None)
    )
    rate_ceiling = (
        max_samples_per_base
        if max_samples_per_base is not None
        else (chem_bounds[1] if chem_bounds else None)
    )
    if (
        label_divergence_position is not None
        and signal_context_bases is None
        and rate_floor is None
    ):
        raise ValueError(
            f"--label-divergence-position with a sample-defined window needs a translocation "
            f"rate floor, and none is measured for chemistry {chemistry!r} (the RNA004 floor "
            "of 24 samples/base would clear a DNA window that reaches the divergence at "
            "~11 samples/base). Pass --min-samples-per-base, or use --signal-context-bases, "
            "which is exact."
        )
    return rate_floor, rate_ceiling


def _verify_data_provenance(chemistry: str | None, pod5: Path, bam: Path) -> tuple[dict, dict]:
    """Check the chemistry against the data (issue #514 S5) and read the basecaller (#399)."""
    # POD5 run info and the BAM header's basecaller model. A contradiction
    # raises, and so does DNA data with no --chemistry; missing metadata is
    # recorded as unverified.
    from leech.chemistry import verify_chemistry_against_data

    chemistry_verification = verify_chemistry_against_data(chemistry, pod5, bam)

    # Which basecaller produced the move tables (issue #399): recorded so the
    # model config can carry it and `predict` can warn on a different one.
    from leech.io.run_info import read_basecaller_provenance

    basecaller_provenance = read_basecaller_provenance(bam)
    if not basecaller_provenance["models"]:
        logger.warning(
            "The BAM header names no basecaller model; prepare_config.json will record none."
        )
    return chemistry_verification, basecaller_provenance


def _resolve_signal_window(
    signal_context_bases: tuple[int, int] | None,
    signal_len: int | None,
    rate_ceiling: float | None,
    chemistry: str | None,
) -> int | None:
    """Resolve the fixed ``signal_len`` of a base-defined window (None for sample windows)."""
    from leech.chunking import default_signal_len_for_bases_context

    resolved_signal_len: int | None = None
    if signal_context_bases is not None:
        left_bases, right_bases = signal_context_bases
        if left_bases < 0 or right_bases < 0:
            # Caught at the CLI layer too (click.UsageError, same message) --
            # this guard is for callers that build PrepareConfig/call
            # handle_prepare directly (Snakemake rules, tests, notebooks) and
            # so bypass that check. A negative L or R indexes past either end
            # of a read's base-to-signal map: an IndexError in
            # `LeechRead.get_chunk`, but a hard Rust *panic* in
            # `resolve_signal_context_bases` (training.rs) that -- per
            # issue #265's zero-tolerance policy -- aborts the whole batch
            # and discards every chunk `ChunkSpool` has already spooled to
            # disk. Failing here, before any read is touched, is cheap;
            # failing mid-run is not.
            raise ValueError(
                f"signal_context_bases (L, R) must both be >= 0, got {signal_context_bases}"
            )
        if signal_len is None and rate_ceiling is None:
            raise ValueError(
                f"--signal-context-bases needs --signal-len for chemistry {chemistry!r}: the "
                "default sizes the window at a slow-read rate, and none is measured for this "
                "chemistry. Pass --signal-len (or --max-samples-per-base)."
            )
        resolved_signal_len = (
            signal_len
            if signal_len is not None
            else default_signal_len_for_bases_context(left_bases, right_bases, rate_ceiling)  # ty: ignore[invalid-argument-type]  # Optional/union narrowed by earlier validation, not visible to ty
        )
        logger.info(
            f"Base-defined signal window: [-{left_bases}, +{right_bases}] bases "
            f"relative to the focus base, padded/centre-cropped to a fixed "
            f"signal_len={resolved_signal_len}"
            + (
                " (auto: (L+R+1) * DEFAULT_MAX_SAMPLES_PER_BASE)"
                if signal_len is None
                else " (explicit --signal-len)"
            )
        )
    return resolved_signal_len


def _check_label_divergence(
    *,
    label_divergence_position: int | None,
    allow_window_past_divergence: bool,
    refine_signal_map: bool,
    kmer_table: Path | None,
    kmer_center_idx: int | None,
    motif: str | None,
    motif_offset: int,
    focus_tsv: Path | None,
    feature_start: int | None,
    feature_end: int | None,
    base_justify: str,
    signal_context: tuple[int, int] | None,
    signal_context_bases: tuple[int, int] | None,
    rate_floor: float | None,
    feature_channels: list[str],
    mask_seq_side: str | None,
) -> dict | None:
    """Label-divergence guard (issue #402).

    Must run before the reference is loaded or any read is opened, so callers
    that bypass click (Snakemake rules, notebooks) get the same refusal.
    """
    from leech.constants import DEFAULT_SIGNAL_CONTEXT

    label_divergence_block: dict | None = None
    if label_divergence_position is not None:
        from leech import leakage

        lookahead: int | None = None
        if refine_signal_map:
            from leech.data import get_kmer_table

            lookahead = leakage.refiner_lookahead(
                leakage.table_kmer_len(kmer_table if kmer_table is not None else get_kmer_table()),
                kmer_center_idx,
            )
        label_divergence_block = leakage.evaluate(
            label_divergence_position,
            motif=motif,
            motif_offset=motif_offset,
            allow_override=allow_window_past_divergence,
            focus_tsv=focus_tsv,
            feature_start=feature_start,
            feature_end=feature_end,
            base_justify=base_justify,
            signal_context=tuple(signal_context) if signal_context else DEFAULT_SIGNAL_CONTEXT,
            signal_context_bases=signal_context_bases,
            **({"rate_floor": rate_floor} if rate_floor is not None else {}),  # ty: ignore[invalid-argument-type]  # Optional/union narrowed by earlier validation, not visible to ty
            lookahead=lookahead,
            feature_channels=feature_channels,
            mask_seq_side=mask_seq_side,
        )
        logger.info(
            f"Label divergence at motif position {label_divergence_position} "
            f"(focus-relative +{label_divergence_block['focus_offset']}): "
            f"status {label_divergence_block['status']}, reach {label_divergence_block['reach']}"
        )
    elif allow_window_past_divergence:
        raise ValueError(
            "--allow-window-past-divergence has no effect without --label-divergence-position"
        )
    return label_divergence_block


def _measure_samples_per_base(
    bam: Path,
    rate_floor: float | None,
    rate_ceiling: float | None,
    label_divergence_position: int | None,
    signal_context_bases: tuple[int, int] | None,
) -> dict:
    """Measure what the data actually did and refuse a floor it contradicts."""
    from leech.io.bam_reader import measure_samples_per_base

    measured_rate = measure_samples_per_base(bam)
    samples_per_base_block = {
        "measured": measured_rate,
        "floor": rate_floor,
        "ceiling": rate_ceiling,
    }
    if measured_rate is None:
        logger.info("Samples/base not measured: no read carries an `ns` tag.")
    else:
        logger.info(
            "Samples/base over the first %d reads: median %.1f, p5 %.1f, p95 %.1f",
            measured_rate["n"],
            measured_rate["median"],
            measured_rate["p5"],
            measured_rate["p95"],
        )
        if (
            label_divergence_position is not None
            and signal_context_bases is None
            and rate_floor is not None
            and measured_rate["p5"] < rate_floor
        ):
            raise ValueError(
                f"The label-divergence guard assumed no read faster than {rate_floor:g} "
                f"samples/base for a sample-defined window, but this data runs at a median "
                f"{measured_rate['median']:.1f} (5th percentile {measured_rate['p5']:.1f}): "
                "the window reaches further than the guard cleared. Use --signal-context-bases "
                "(exact), or pass a --min-samples-per-base the data respects."
            )
    return samples_per_base_block


def _build_signal_refiner(
    refine_signal_map: bool,
    kmer_table: Path | None,
    scale_iters: int,
    kmer_center_idx: int | None,
) -> tuple[Any, Path | None]:
    """Build the signal refiner if requested; returns ``(refiner, resolved kmer_table)``."""
    signal_refiner = None
    if refine_signal_map:
        from leech.signal_refine import SigMapRefiner

        if kmer_table is None:
            from leech.data import get_kmer_table

            kmer_table = get_kmer_table()
        signal_refiner = SigMapRefiner.from_table(
            kmer_table, scale_iters=scale_iters, center_idx=kmer_center_idx
        )
        logger.info(
            f"Signal map refinement enabled with kmer table: {kmer_table} "
            f"(scale_iters={scale_iters}, half_bandwidth={signal_refiner.half_bandwidth}, "
            f"kmer_len={signal_refiner.kmer_len}, center_idx={signal_refiner.center_idx})"
        )
    return signal_refiner, kmer_table


def _load_focus_map(focus_tsv: Path | None) -> dict[str, tuple[int, int]] | None:
    """Parse the focus TSV (per-read labels + externally-anchored chunks).

    Columns: ``read_id``, ``label_int``, ``anchor_sample``. Tab-separated, one
    header row. When set, this short-circuits motif search entirely, so the
    reference sequences are not loaded.
    """
    focus_map: dict[str, tuple[int, int]] | None = None
    if focus_tsv is not None:
        focus_map = _load_focus_tsv(focus_tsv)
        logger.info(f"Focus-mode: {len(focus_map)} per-read entries loaded from {focus_tsv}")
    return focus_map


def _load_reference_sequences(
    bam: Path,
    reference_fasta: Path | None,
    focus_map: dict[str, tuple[int, int]] | None,
    motif_reference: str,
    motif: str | None,
) -> Any:
    """Load reference sequences if using reference-based motif search.

    Focus mode bypasses motif search, so this is skipped to avoid requiring a
    reference FASTA that isn't needed anyway. Without a motif nothing searches
    the reference, and with --reference-fasta given per-read references
    resolve from MD or one indexed slice at a time -- so a genome is never held
    in memory for an all-bases or --focus-positions run (#514 S9).
    Header-embedded references still load.
    """
    from leech.io import get_reference_sequences

    reference_sequences = None
    if (
        focus_map is None
        and motif_reference == "fasta"
        and (motif is not None or reference_fasta is None)
    ):
        logger.info("Loading reference sequences for reference-based motif search")
        reference_sequences = get_reference_sequences(bam, reference_fasta)
    return reference_sequences


def _build_prepare_config(
    *,
    pod5: Path,
    reverse_signal: bool,
    anchor: str,
    signal_norm: str,
    pa_mean: float | None,
    pa_stdev: float | None,
    refine_signal_map: bool,
    scale_iters: int,
    signal_refiner: Any,
    kmer_table: Path | None,
    feature_channels: list[str],
    motif: str | None,
    motif_offset: int,
    motif_reference: str,
    reference_sequences: Any,
    skip_motif_indels: bool,
    require_query_mapping: bool,
    focus_sites: Any,
    max_chunks_per_read: int | None,
    seed: int | None,
    base_justify: str,
    feature_start: int | None,
    feature_end: int | None,
    signal_context: tuple[int, int] | None,
    recover_softclip_signal: bool,
    signal_context_bases: tuple[int, int] | None,
    resolved_signal_len: int | None,
    mask_seq_side: str | None,
    label: str | None,
    focus_map: dict[str, tuple[int, int]] | None,
    reference_fasta: Path | None,
    label_divergence_block: dict | None,
    samples_per_base_block: dict,
    chemistry: str | None,
    chemistry_verification: dict,
    basecaller_provenance: dict,
    strand: str,
) -> Any:
    """Construct the ``PrepareConfig`` from the resolved handler arguments."""
    from leech.configs import ChunkConfig, LabelConfig, MotifConfig, PrepareConfig, SignalConfig
    from leech.constants import DEFAULT_SIGNAL_CONTEXT

    return PrepareConfig(
        pod5_path=pod5,
        signal=SignalConfig(
            reverse_signal=reverse_signal,
            anchor=anchor,
            norm_method=signal_norm,
            pa_mean=pa_mean,
            pa_stdev=pa_stdev,
            refine_signal_map=refine_signal_map,
            # Mirror the refiner that will actually run rather than letting
            # these keep their dataclass defaults. They are recorded in
            # prepare_config.json, copied into the model config by `model
            # train`, and used by `predict` to rebuild an equivalent refiner —
            # so a default here is a corpus that misreports its own geometry.
            refine_scale_iters=scale_iters,
            refine_half_bandwidth=(
                signal_refiner.half_bandwidth if signal_refiner is not None else 5
            ),
            refine_kmer_center_idx=(
                signal_refiner.center_idx if signal_refiner is not None else -1
            ),
            signal_refiner=signal_refiner,
            kmer_table_path=kmer_table if refine_signal_map else None,
            feature_channels=feature_channels,
        ),
        motif=MotifConfig(
            motif=motif,
            motif_offset=motif_offset,
            motif_reference=motif_reference,
            reference_sequences=reference_sequences,
            skip_motif_indels=skip_motif_indels,
            require_query_mapping=require_query_mapping,
            focus_positions=focus_sites,
            max_chunks_per_read=max_chunks_per_read,
            focus_seed=seed if seed is not None else DEFAULT_SEED,  # ty: ignore[invalid-argument-type]  # Optional/union narrowed by earlier validation, not visible to ty
        ),
        chunk=ChunkConfig(
            base_justify=base_justify,
            feature_start=feature_start,
            feature_end=feature_end,
            signal_context=tuple(signal_context) if signal_context else DEFAULT_SIGNAL_CONTEXT,
            recover_softclip_signal=recover_softclip_signal,
            signal_context_bases=(
                tuple(signal_context_bases) if signal_context_bases is not None else None
            ),
            signal_len=resolved_signal_len,
            mask_seq_side=mask_seq_side,
        ),
        labeling=LabelConfig(
            label=label,
            label_int=None,  # Will be assigned during merge-and-split
            focus_map=focus_map,
        ),
        reference_fasta=reference_fasta,
        label_divergence=label_divergence_block,
        samples_per_base=samples_per_base_block,
        chemistry=chemistry,
        chemistry_verification=chemistry_verification,
        basecaller=basecaller_provenance,
        strand=strand,
    )


def _write_prepare_config(config: Any, output_dir: Path) -> Path:
    """Write the preparation-config sidecar for downstream provenance."""
    import json as _json

    prepare_config_path = output_dir / "prepare_config.json"
    with open(prepare_config_path, "w") as f:
        _json.dump(config.to_dict(), f, indent=2)
    logger.info(f"Saved preparation config to {prepare_config_path}")

    # Echo the window extraction will actually use, not the one requested.
    # `--feature-start`/`--feature-end` are optional and resolve to the k-mer
    # window when unset, so "asked for 21 bases, got 11" is otherwise invisible
    # until someone diffs two corpora field by field (issue #189).
    _fs, _fe, _fw = config.chunk.resolved_feature_window()
    logger.info(
        f"Feature window: [{_fs:+d}, {_fe:+d}] relative to the focus base, "
        f"{_fw} bases wide (kmer_context={config.chunk.kmer_context})"
    )
    return prepare_config_path


def _extract_and_write(
    *,
    config: Any,
    bam: Path,
    output_dir: Path,
    prepare_config_path: Path,
    spill_dir: Path | None,
    label_quality_table: Path | None,
    compress: bool,
    workers: int,
    chunk_size: int,
    min_mapq: int,
    backend: str,
    seed: int | None,
    no_split: bool,
    train_split: float,
    val_split: float,
) -> dict[str, Any]:
    """Extract chunks into a spool, finish the sidecar, and write the corpus files."""
    import json as _json

    import numpy as np

    from leech.chunking import ChunkSpool
    from leech.preparation import prepare_training_data_parallel, write_splits
    from leech.seeding import setup_random_seed

    # Extract chunks. Every worker count, including 1, goes through the same
    # parallel dispatcher (issue #275) -- `prepare_training_data_parallel`
    # already supports `num_workers=1` on both backends, so `--backend rust`
    # is no longer restricted to `--workers > 1`. Batches go straight into a
    # spool, which holds the corpus on disk rather than as a list of chunk
    # dicts — the corpus plus its stacked copy is what made `prepare` peak at
    # several times the size of the file it writes (#211).
    logger.info("Extracting chunks...")
    spool_dir = Path(spill_dir) if spill_dir is not None else output_dir
    spool_dir.mkdir(parents=True, exist_ok=True)
    _check_spill_space(spool_dir)
    quality_lookup = None
    quality_counts = [0, 0]  # scored, total
    if label_quality_table is not None:
        from leech.label_quality import apply_label_quality, load_quality_table

        quality_lookup = load_quality_table(label_quality_table)
        logger.info(f"Loaded {len(quality_lookup)} label_quality scores from {label_quality_table}")

    def _sink(batch):
        if quality_lookup is not None:
            quality_counts[0] += apply_label_quality(batch, quality_lookup)
            quality_counts[1] += len(batch)
        spool.append(batch)

    with ChunkSpool(spool_dir, compressed=compress) as spool:
        _chunks, stats = prepare_training_data_parallel(
            bam_path=bam,
            config=config,
            num_workers=workers,
            chunk_size=chunk_size,
            min_mapq=min_mapq,
            chunk_sink=_sink,
            backend_choice=backend,
        )
        n_chunks = stats["total_chunks"]
        if quality_lookup is not None and quality_counts[1]:
            coverage = quality_counts[0] / quality_counts[1]
            logger.info(
                f"label_quality coverage: {quality_counts[0]} of {quality_counts[1]} chunks "
                f"({100 * coverage:.1f}%) scored"
            )
            if coverage < 1.0:
                logger.warning(
                    "label_quality is partially scored; 'model train --min-label-quality' "
                    "will refuse this corpus. Score every read or none."
                )

        # Per-class read attrition (issue #395) is only known once extraction
        # has run, so it is appended to the sidecar written before it.
        with open(prepare_config_path) as f:
            _cfg_json = _json.load(f)
        _cfg_json["attrition"] = stats.get("attrition", {})
        _cfg_json["bam_filter"] = stats.get("bam_filter", {})
        # Where each read's reference came from (md / fasta / md+fasta), issue #514 S4.
        _cfg_json["reference_source"] = stats.get("reference_source", {})
        # Reads whose refinement was requested and did not happen, so their
        # chunks were cut on the move-table map (issue #514 S10).
        _cfg_json["refinement"] = stats.get("refinement", {})
        with open(prepare_config_path, "w") as f:
            _json.dump(_cfg_json, f, indent=2)

        if n_chunks == 0:
            reads_processed = stats.get("total_reads", 0)
            console.print(
                f"[bold red]Error: 0 chunks extracted from {reads_processed} "
                f"reads.[/bold red]\n"
                f"[yellow]Stats: {stats}[/yellow]"
            )
            # Issue #265: this used to warn and return a zero-chunk result
            # with exit code 0, indistinguishable in an sbatch log from a
            # systematic failure (bad config, every read rejected) that
            # just happens to also produce 0 chunks. Raise instead --
            # `prepare_training_data_parallel` already raises on its own
            # for an outright-failed batch or too high a failed-read
            # fraction, so reaching here with 0 chunks and no exception
            # means every read was either processed cleanly and legitimately
            # had no motif match (indels at the motif site, insufficient
            # context, or MAPQ filtering via --min-mapq={min_mapq}), or was
            # absent from the POD5. The latter is an expected exclusion
            # rather than a failure (issue #325) and so no longer trips
            # MAX_FAILED_READ_FRACTION -- which means a wholly mismatched
            # BAM/POD5 pair (#166) now lands here instead, and the message
            # has to name it or that mistake reads as a motif problem.
            raise RuntimeError(
                f"0 chunks extracted from {reads_processed} reads "
                f"({stats.get('reads_missing_from_pod5', 0)} of them absent from "
                f"the POD5). Common causes: a BAM/POD5 pair that do not share "
                f"reads, indels at motif site, insufficient context, or "
                f"MAPQ filtering (--min-mapq={min_mapq}). Stats: {stats}"
            )

        # Charging-level (CL) tag coverage: a corpus whose BAM carried
        # neither `CL` nor `cl` (issue #254) still "prepares" cleanly -- every
        # chunk gets the -1 "missing" sentinel written by
        # `chunking.serialization.iter_chunk_columns` -- so this is the one
        # place left that can say how much of the corpus actually got a
        # value, in time to notice before a `--cl-regression` run trains on
        # a headless target.
        cl_col = spool.cl_values()
        n_with_cl = int(np.count_nonzero(cl_col >= 0)) if cl_col is not None else 0
        cl_fraction = n_with_cl / n_chunks
        logger.info(
            f"Charging-level (CL/cl) tag: {n_with_cl}/{n_chunks} chunks "
            f"({cl_fraction:.1%}) carry a value; the rest use the -1 'missing' sentinel."
        )

        resolved_seed = setup_random_seed(seed, output_dir)

        if no_split:
            all_file = output_dir / "all.npz"
            spool.write_npz(all_file)
            logger.info(f"Saved all chunks to {all_file}")
            result = {
                "n_chunks": n_chunks,
                "n_train": 0,
                "n_val": 0,
                "n_test": 0,
                "cl_fraction": cl_fraction,
            }
        else:
            written = write_splits(spool, output_dir, train_split, val_split, resolved_seed)
            result = {
                "n_chunks": n_chunks,
                "n_train": len(written.get("train", ())),
                "n_val": len(written.get("val", ())),
                "n_test": len(written.get("test", ())),
                "cl_fraction": cl_fraction,
            }

    return result


def _display_prepare_results(result: dict[str, Any], no_split: bool) -> None:
    """Display results of the prepare command."""
    console.print(f"[green]Extracted {result['n_chunks']} training chunks[/green]")

    cl_fraction = result.get("cl_fraction")
    if cl_fraction is not None:
        # 0% is the signature of issue #254: a BAM whose CL tag was renamed
        # or dropped still "prepares" cleanly, with every chunk's cl_value
        # silently defaulted to the -1 sentinel.
        style = "yellow" if cl_fraction == 0 else "cyan"
        console.print(
            f"[{style}]Charging-level (CL/cl) tag coverage: {cl_fraction:.1%} of chunks[/{style}]"
        )

    if no_split:
        console.print(
            "[yellow]Skipped splitting (--no-split). All chunks saved to all.npz[/yellow]"
        )
    else:
        table = Table(
            title="Data Split (Read-Level)", show_header=True, header_style="bold magenta"
        )
        table.add_column("Split", style="cyan")
        table.add_column("Count", justify="right", style="green")
        table.add_column("Percentage", justify="right", style="yellow")

        n_total = result["n_chunks"]
        table.add_row("Train", str(result["n_train"]), f"{result['n_train'] / n_total * 100:.1f}%")
        table.add_row("Validation", str(result["n_val"]), f"{result['n_val'] / n_total * 100:.1f}%")
        table.add_row("Test", str(result["n_test"]), f"{result['n_test'] / n_total * 100:.1f}%")
        table.add_row("Total", str(n_total), "100.0%", style="bold")

        console.print(table)

    console.print("[bold green]Data preparation complete![/bold green]")

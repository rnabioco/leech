"""Rust monolithic extraction path: availability check, kwargs and BAM metadata builders."""

import logging
from pathlib import Path

import numpy as np

from leech._rust_accel import (
    RUST_NORM_METHOD,
    make_kmer_levels,
    rust_supports_norm_method,
    rust_supports_softclip_recovery,
)
from leech.chunking import (
    extraction_sequence,
)
from leech.io.orientation import orient_alignment
from leech.io.reference import resolve_alignment_reference

# =============================================================================
# Rust monolithic extraction path — shared between run_inference (single.py)
# and run_bundle_inference (bundle.py).
#
# The functions below let both call sites use the same logic for (a) deciding
# whether the rust hot path is available, (b) capping rayon threads to the
# SLURM allocation, (c) building the kwargs dict for leech_core, and (d)
# collecting pysam alignment metadata into the parallel-list format rust
# expects. Before this refactor the logic was duplicated across both files.
# =============================================================================

logger = logging.getLogger("leech.inference")


def check_rust_extraction_available(
    backend: str,
    norm_method: str = RUST_NORM_METHOD,
    recover_softclip_signal: bool = False,
    signal_context_bases: tuple[int, int] | None = None,
    mask_seq_side: str | None = None,
) -> tuple[bool, object, object, object]:
    """Decide whether the rust monolithic extraction hot path is usable.

    Args:
        backend: CLI-provided backend selector ("auto", "rust", or "python").
        norm_method: Signal normalization method for this run. The Rust
            pipeline only implements ``median_mad`` (see
            ``rust_supports_norm_method``), so anything else falls back to
            Python rather than being silently normalized the wrong way.
        recover_softclip_signal: Whether ref-anchored chunks should recover
            real soft-clipped samples at alignment edges. The Rust pipeline
            discards the pre-crop signal that recovery reads from (see
            ``rust_supports_softclip_recovery``), so this also forces Python.
        signal_context_bases: The model's base-defined signal window
            (``(L, R)``), or ``None`` for a sample-context model. Both Rust
            pipelines implement this (``training.rs`` since issue #278,
            ``inference.rs`` since issue #341), via the shared
            ``resolve_signal_context_bases`` -- see
            :data:`leech._rust_accel.RUST_SUPPORTS_SIGNAL_CONTEXT_BASES`.
        mask_seq_side: The model's ``mask_seq_side`` (from its config), or
            None. Focus-relative sequence masking (``_mask_focus_side``) is
            Python-only -- see ``rust_prepare_unsupported_reason`` for why --
            so a non-None value also forces Python, or a live prediction
            would feed the model real tRNA-identity bases it never saw
            during training instead of the blanked ones it was trained on.

    Returns:
        (use_rust, extract_inference_chunks, preload_pod5_signals,
        extract_chunks_from_preloaded) — the three function handles are None
        when rust is unavailable.

    Raises:
        RuntimeError: if ``backend == "rust"`` but ``leech_core`` is not
        importable, or if it cannot honor the requested options.
    """
    from leech._rust_accel import (
        HAS_RUST,
        _rs_extract_chunks_from_preloaded,
        _rs_extract_inference_chunks,
        _rs_preload_pod5_signals,
        rust_supports_signal_context_bases,
    )

    rust_available = HAS_RUST and _rs_extract_inference_chunks is not None
    if backend == "rust" and not rust_available:
        raise RuntimeError(
            "--backend rust requested but leech_core is not installed. "
            "Build with: cd rust && uv run maturin develop --release"
        )
    norm_ok = rust_supports_norm_method(norm_method)
    softclip_ok = rust_supports_softclip_recovery(recover_softclip_signal)
    bases_ok = rust_supports_signal_context_bases(signal_context_bases)
    mask_ok = mask_seq_side is None
    if backend == "rust" and not norm_ok:
        raise RuntimeError(
            f"--backend rust requested but the Rust pipeline only implements "
            f"'{RUST_NORM_METHOD}' normalization, not '{norm_method}'. "
            f"Use --backend python or --signal-norm {RUST_NORM_METHOD}."
        )
    if backend == "rust" and not softclip_ok:
        raise RuntimeError(
            "--backend rust requested but the Rust pipeline does not implement "
            "recover_softclip_signal, which this model's config enables. "
            "Use --backend python."
        )
    if backend == "rust" and not bases_ok:
        raise RuntimeError(
            "--backend rust requested but this model was trained with "
            "--signal-context-bases and the Rust inference pipeline does not "
            "implement a base-defined signal window. Use --backend python."
        )
    if backend == "rust" and not mask_ok:
        raise RuntimeError(
            f"--backend rust requested but mask_seq_side={mask_seq_side!r}, "
            "which this model's config enables, is not implemented in the "
            "Rust extraction path. Use --backend python."
        )
    use_rust = (
        rust_available and backend != "python" and norm_ok and softclip_ok and bases_ok and mask_ok
    )
    if rust_available and backend != "python" and not norm_ok:
        logger.warning(
            f"Signal normalization '{norm_method}' is not implemented in the Rust "
            f"extraction path (which always applies '{RUST_NORM_METHOD}'); falling "
            f"back to the Python path so chunks match how the model was trained."
        )
    if rust_available and backend != "python" and norm_ok and not softclip_ok:
        logger.warning(
            "recover_softclip_signal is not implemented in the Rust extraction "
            "path (it discards the pre-crop signal the recovery reads from); "
            "falling back to the Python path so chunks match how the model was "
            "trained."
        )
    if rust_available and backend != "python" and norm_ok and softclip_ok and not bases_ok:
        logger.warning(
            "This model was trained with --signal-context-bases, which the Rust "
            "inference pipeline does not implement; falling back to the Python "
            "path so chunks match how the model was trained."
        )
    if (
        rust_available
        and backend != "python"
        and norm_ok
        and softclip_ok
        and bases_ok
        and not mask_ok
    ):
        logger.warning(
            f"mask_seq_side={mask_seq_side!r} is not implemented in the Rust "
            "extraction path; falling back to the Python path so chunks match "
            "how the model was trained."
        )
    return (
        use_rust,
        _rs_extract_inference_chunks,
        _rs_preload_pod5_signals,
        _rs_extract_chunks_from_preloaded,
    )


def cap_rayon_threads_for_slurm(max_cap: int | None = None) -> int:
    """Clamp ``RAYON_NUM_THREADS`` to the SLURM allocation.

    Without this, rayon defaults to all visible system CPUs (e.g. 63 on a
    64-core shared node) and oversubscribes whenever multiple jobs share a
    node. Idempotent — respects any existing ``RAYON_NUM_THREADS`` value.

    Args:
        max_cap: Optional upper bound, applied ONLY when ``SLURM_CPUS_PER_TASK``
            is not set. On a SLURM allocation we always honor the allocation.
            On a dev machine ``os.cpu_count()`` can be 64+ and we don't want
            rayon to claim them all — the cap kicks in there.

    Returns:
        The number of CPUs the caller should reason about (after any cap).
    """
    import os

    slurm_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 0))
    if slurm_cpus > 0:
        avail = slurm_cpus
    else:
        avail = os.cpu_count() or 4
        if max_cap is not None:
            avail = min(avail, max_cap)
    if "RAYON_NUM_THREADS" not in os.environ:
        rayon_threads = max(1, avail - 6)  # reserve headroom for main + GPU I/O
        os.environ["RAYON_NUM_THREADS"] = str(rayon_threads)
        logger.info(f"Set RAYON_NUM_THREADS={rayon_threads} (from {avail} available CPUs)")
    return avail


def build_rust_extraction_kwargs(
    *,
    signal_context: tuple[int, int],
    kmer_context: int,
    signal_len: int,
    compute_features: bool,
    reverse_signal: bool,
    feature_start: int | None,
    feature_end: int | None,
    anchor: str,
    seq_encoding: str,
    signal_kmer_context: tuple[int, int],
    refine_signal_map: bool,
    signal_refiner,
    refine_half_bandwidth: int,
    refine_scale_iters: int,
    signal_in_channels: int,
    base_justify: str,
    signal_context_bases: tuple[int, int] | None = None,
    feature_channels: list[str] | None = None,
) -> dict:
    """Build the kwargs dict passed to the rust extraction functions.

    Extracts kmer table + kmer length + kmer center from ``signal_refiner``
    when refinement is enabled; otherwise fills in inert defaults.

    Every key the Rust entry points accept and the Python extraction path
    honors belongs here. ``base_justify`` did not, so the Rust signature's
    ``"center"`` default silently overrode a model trained with
    ``--base-justify end`` -- which moves the focus sample within the base and
    so shifts every signal window. ``data prepare`` passed it; only predict
    dropped it.

    This function runs once per predict run (the returned dict is reused
    across every mega-batch via ``**_rs_kwargs``), which is exactly where the
    k-mer table's ``dict -> KmerLevels`` conversion belongs: building it here
    means every batch call after this one borrows the same handle instead of
    re-marshalling the 262,144-entry table itself (issue #259).

    ``signal_context_bases`` (``(L, R)`` base offsets, issue #278/#341) maps
    to the Rust entry points' ``signal_context_bases_left``/``_right``
    keyword pair -- ``None`` for either leaves both unset, which the Rust
    side reads as "sample-context model" exactly like the training path.

    ``feature_channels`` (issue #358) is the checkpoint's recorded list
    (``InferenceSpec.feature_channels``) -- ``None`` here leaves the Rust
    side's own ``None`` default, which resolves to the historical twelve.
    """
    kmer_table_handle = None
    kmer_table_len = 9
    kmer_table_center = -1
    if refine_signal_map and signal_refiner is not None:
        kmer_to_level = getattr(signal_refiner, "kmer_to_level", None)
        kmer_table_handle = make_kmer_levels(kmer_to_level)
        kmer_table_len = getattr(signal_refiner, "kmer_len", 9)
        kmer_table_center = getattr(signal_refiner, "center_idx", -1)

    return {
        "signal_context_left": signal_context[0],
        "signal_context_right": signal_context[1],
        "kmer_context": kmer_context,
        "signal_len": signal_len,
        "compute_features": compute_features,
        "reverse_signal": reverse_signal,
        "feature_start": feature_start,
        "feature_end": feature_end,
        "anchor": anchor,
        "seq_encoding": seq_encoding,
        "signal_kmer_context": (signal_kmer_context if seq_encoding == "signal_kmer" else None),
        "refine_signal_map": refine_signal_map,
        "kmer_table": kmer_table_handle,
        "kmer_len": kmer_table_len,
        "kmer_center_idx": kmer_table_center,
        "refine_half_bandwidth": refine_half_bandwidth,
        "refine_scale_iters": refine_scale_iters,
        "signal_in_channels": signal_in_channels,
        "base_justify": base_justify,
        "signal_context_bases_left": (
            signal_context_bases[0] if signal_context_bases is not None else None
        ),
        "signal_context_bases_right": (
            signal_context_bases[1] if signal_context_bases is not None else None
        ),
        "feature_channels": feature_channels,
    }


def collect_bam_metadata_for_rust(
    aln_batch: list,
    *,
    motif: str,
    motif_offset: int,
    motif_searcher,
    anchor: str,
    reference_sequences: dict[str, str] | None,
    max_positions_per_read: int | None = None,
    reference_fasta: Path | None = None,
) -> tuple[
    list[str],
    list[str],
    list[int],
    list[np.ndarray],
    list[int],
    list[int],
    list[list[int]],
    list[list[tuple[int, int]]],
    list[str | None],
    list[dict[int, tuple[int, bool]]],
]:
    """Collect pysam alignment metadata into the parallel-list format expected
    by ``_rs_extract_inference_chunks`` / ``_rs_preload_pod5_signals``.

    Must be called on the thread that owns ``aln_batch`` — pysam is not
    thread-safe across iteration.

    Args:
        aln_batch: Batch of pysam ``AlignedSegment`` objects.
        motif: Motif to search for in each read's sequence.
        motif_offset: Offset added to each motif match position.
        motif_searcher: Configured motif searcher.
        anchor: "reference" or "basecall".
        reference_sequences: Per-reference sequence dict; required for
            ``anchor == "reference"``.
        reference_fasta: Indexed FASTA sliced per read when
            ``reference_sequences`` is not loaded (genome scale, issue #514).
        max_positions_per_read: Cap on motif positions emitted per read,
            lowest position first. ``None`` keeps every site.

    Returns:
        Ten parallel lists: (rids, seqs, strides, moves, num_samples,
        trim_offsets, motif_positions, cigar_tuples, reference_sequences,
        junctions). ``junctions[i]`` maps each of ``motif_positions[i]`` to
        its ``(junction_indel, junction_mapped)`` (issue #282) -- the Rust
        extraction call itself is unaware of it; a caller correlates it back
        onto Rust's returned ``(sig, seq_arr, feat, read_id, base_idx)``
        chunks by ``base_idx``, which Rust always sets to the position that
        produced the chunk. See :func:`junction_lookup_from_rs_meta`.
    """
    from leech.features import extract_move_table

    rs_rids: list[str] = []
    rs_seqs: list[str] = []
    rs_strides: list[int] = []
    rs_mvs: list[np.ndarray] = []
    rs_ns: list[int] = []
    rs_trims: list[int] = []
    rs_motifs: list[list[int]] = []
    rs_cigars: list[list[tuple[int, int]]] = []
    rs_refs: list[str | None] = []
    rs_junctions: list[dict[int, tuple[int, bool]]] = []

    for aln in aln_batch:
        if aln.query_name is None or aln.query_sequence is None:
            continue
        try:
            mt = extract_move_table(aln)

            # Resolve the reference slice BEFORE searching. Motif positions are
            # indices into whatever sequence chunks are cut from, which under
            # anchor="reference" is that slice and not the basecall. This
            # searched `aln.query_sequence` unconditionally, so a
            # BasecalledMotifSearcher -- which `predict` selects whenever there
            # is no reference FASTA -- returned query coordinates for windows
            # cut in reference coordinates.
            ref_seq = None
            cigar_list: list[tuple[int, int]] = []
            if anchor == "reference":
                cigar_list = list(aln.cigartuples) if aln.cigartuples else []
                ref_seq, _ref_source = resolve_alignment_reference(
                    aln, reference_sequences, reference_fasta
                )
            # Read order for a reverse-strand alignment (issue #514 S8b): the
            # Rust call takes these as given, exactly as the Python paths do.
            read_seq, oriented_cigar, ref_seq, _ = orient_alignment(
                aln.query_sequence, cigar_list or None, ref_seq, aln.is_reverse
            )
            cigar_list = oriented_cigar or []

            matches = motif_searcher.find_motif_positions(
                aln.query_name,
                extraction_sequence(
                    anchor=anchor,
                    basecall=read_seq,
                    reference_sequence=ref_seq,
                    cigar_tuples=cigar_list or None,
                ),
                aln,
                motif,
            )
            positions = [m.position + motif_offset for m in matches]
            if not positions:
                continue
            junctions = {
                m.position + motif_offset: (m.junction_indel, m.junction_mapped) for m in matches
            }
            if max_positions_per_read is not None:
                positions = sorted(positions)[:max_positions_per_read]

            rs_rids.append(aln.query_name)
            rs_seqs.append(read_seq)
            rs_strides.append(mt.stride)
            # Zero-copy uint8 view (moves are 0/1, same bit pattern as int8) --
            # the Rust entry point borrows this array's buffer directly
            # instead of re-marshalling `.tolist()` per read (issue #259).
            rs_mvs.append(mt.moves.view(np.uint8))
            rs_ns.append(mt.num_samples)
            rs_trims.append(mt.trim_offset)
            rs_motifs.append(positions)
            rs_cigars.append(cigar_list)
            rs_refs.append(ref_seq)
            rs_junctions.append(junctions)
        except Exception as e:
            logger.warning(f"Skipping read {aln.query_name}: {e}")
            continue

    return (
        rs_rids,
        rs_seqs,
        rs_strides,
        rs_mvs,
        rs_ns,
        rs_trims,
        rs_motifs,
        rs_cigars,
        rs_refs,
        rs_junctions,
    )


def junction_lookup_from_rs_meta(
    rs_meta: tuple,
) -> dict[tuple[str, int], tuple[int, bool]]:
    """Flatten ``collect_bam_metadata_for_rust``'s per-read junction dicts.

    ``rs_meta[0]`` (read ids) and ``rs_meta[9]`` (per-read
    ``{base_idx: (junction_indel, junction_mapped)}``) are parallel lists;
    this builds the single ``(read_id, base_idx) -> (junction_indel,
    junction_mapped)`` lookup a Rust chunk consumer keys into (issue #282).
    """
    lookup: dict[tuple[str, int], tuple[int, bool]] = {}
    for read_id, per_base in zip(rs_meta[0], rs_meta[9], strict=True):
        for base_idx, info in per_base.items():
            lookup[(read_id, base_idx)] = info
    return lookup

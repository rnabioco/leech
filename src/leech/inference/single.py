"""Single-model inference: run_inference and _inference_worker."""

import functools
import logging
import math
import multiprocessing as mp
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pysam
import torch
from rich.progress import Progress

from leech._rust_accel import python_backend_if_requested
from leech.configs import ChunkConfig, InferenceConfig, MotifConfig, SignalConfig
from leech.constants import PREDICT_COMPILE_MIN_SAMPLES
from leech.features import encode_signal_kmer_batch, extract_move_table, sequence_to_int
from leech.inference.helpers import (
    BatchAccumulator,
    GpuBatchRunner,
    InferenceConfigError,
    InferenceDwellTemplate,
    InferenceSpec,
    ModTagWriter,
    RefineTally,
    _run_batch,
    _run_batch_multiclass,
    _write_mega_batch_predictions,
    build_rust_extraction_kwargs,
    cap_rayon_threads_for_slurm,
    check_rust_extraction_available,
    chunks_for_read,
    collect_bam_metadata_for_rust,
    junction_lookup_from_rs_meta,
    load_inference_dwell_template,
    load_model_auto,
    predict_refinement_requested,
    prepare_inference_features,
    prepare_signal_channels,
    validate_inference_shapes,
)
from leech.io.bam_reader import (
    BamFilterStats,
    count_bam_reads,
    iter_bam_batches,
)
from leech.io.bam_reader import (
    raise_if_strand_excluded_everything as _raise_if_strand_excluded_everything,
)
from leech.io.motif_search import get_motif_searcher
from leech.io.orientation import orient_alignment, output_bam_header, predict_motif_mode
from leech.io.pod5_reader import POD5Reader
from leech.io.reference import (
    raise_if_no_reference_resolved,
    reference_tally,
    reset_reference_tally,
    resolve_alignment_reference,
    resolve_read_info_reference,
)
from leech.models.inference_wrapper import ModelInferenceWrapper
from leech.models.remora_compat import RemoraModelWrapper
from leech.preparation.reader import build_leech_read

logger = logging.getLogger("leech.inference")


class _PadToBatch(torch.nn.Module):
    """Run ``inner`` at one fixed batch size, so a tail batch cannot recompile.

    Every mega-batch ends in a short batch, and a compiled graph is keyed on
    shape: each new tail size is a recompile (#253 measured 45.8s -> 101.5s).
    Inputs shorter than ``pad_to`` are zero-padded along dim 0 and the output
    is sliced back. Rows are independent in eval mode, so padding rows cannot
    change real rows' outputs. A repr hook's ``captured_repr`` keeps the padded
    row count; consumers index it by real row, so the extra rows are ignored.
    """

    def __init__(self, inner: torch.nn.Module, pad_to: int):
        super().__init__()
        self.inner = inner
        self.pad_to = pad_to

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        n = inputs[0].shape[0]
        if n >= self.pad_to:
            return self.inner(*inputs)
        padded = [
            torch.nn.functional.pad(x, (0, 0) * (x.dim() - 1) + (0, self.pad_to - n))
            for x in inputs
        ]
        return self.inner(*padded)[:n]


def _maybe_compile_for_predict(
    model_wrapper,
    *,
    device: str,
    n_total_reads: int,
    batch_size: int,
    no_compile: bool,
) -> bool:
    """torch.compile the model for ``predict`` when it is worth it. Returns whether it did.

    Gated on ``PREDICT_COMPILE_MIN_SAMPLES`` (not the constant ``eval test``
    uses), CUDA only, and skipped by ``--no-compile``. Batches are padded to
    ``batch_size`` so tails do not recompile. With a repr capture hook (CL
    regression) CUDA graphs cannot be used, so ``mode="default"``; otherwise
    ``reduce-overhead``.
    """
    if no_compile:
        logger.info("torch.compile disabled (--no-compile)")
        return False
    if n_total_reads < PREDICT_COMPILE_MIN_SAMPLES:
        logger.info(
            f"torch.compile auto-skipped ({n_total_reads} reads < "
            f"{PREDICT_COMPILE_MIN_SAMPLES} predict threshold)"
        )
        return False
    if not (
        isinstance(model_wrapper, ModelInferenceWrapper)
        and device.startswith("cuda")
        and hasattr(torch, "compile")
    ):
        return False
    has_hook = model_wrapper._repr_hook is not None
    mode = "default" if has_hook else "reduce-overhead"
    try:
        # forward_batch() dispatches through forward_module, not model (#264).
        compiled = torch.compile(model_wrapper.model, mode=mode)
        model_wrapper.model = compiled
        model_wrapper.forward_module = _PadToBatch(compiled, batch_size)
        logger.info(f"torch.compile enabled (mode={mode}, pad_to={batch_size})")
        return True
    except Exception as e:
        logger.warning(f"torch.compile failed, using eager mode: {e}")
        return False


def _inference_worker(
    args: tuple[list, InferenceConfig, InferenceDwellTemplate | None],
) -> tuple[list[tuple[str, int, np.ndarray, np.ndarray, np.ndarray | None, int, bool]], int, int]:
    """
    Worker for parallel chunk extraction during inference.

    Extracts chunks from reads and optionally pre-computes signal_kmer encoding.

    A model's dwell template (if any) is threaded in as ``args[2]`` and
    applied here, inside the worker, before the feature array is narrowed to
    the model's k-mer window -- the same order training used
    (``LeechDataset._prepare_features``) and every other extraction path
    already followed. Before this the worker narrowed with no template
    knowledge at all, and the caller appended the template afterward keyed to
    the *stored* window's origin -- wrong by
    ``(-kmer_context + dwell_offset) - feature_start`` columns whenever the
    stored window was wider than ``kmer_len`` (issue #376).

    Returns:
        ``(results, n_refine_attempted, n_refine_failed)``. ``results`` is a
        list of (read_id, base_idx, signal, encoded_sequence, features_or_none,
        junction_indel, junction_mapped) tuples -- the last two are the
        CIGAR-measured junction disruption at this focus base's motif span
        (issue #282), 0/False when no motif measurement applies. The two counts
        are the refinement tally over this sub-batch's reads with a focus
        position (issue #514 S10), the same figure the Rust backend returns.
    """
    from leech.io.pod5_reader import read_pod5_signals_batch_cached
    from leech.preparation.reader import build_leech_read

    read_infos, config, dwell_template = args
    dwell_templates_arr: np.ndarray | None = (
        dwell_template.templates if dwell_template is not None else None
    )
    dwell_template_min_pos: int = dwell_template.min_pos if dwell_template is not None else 0
    dwell_row: int | None = dwell_template.dwell_row if dwell_template is not None else None

    results: list[tuple[str, int, np.ndarray, np.ndarray, np.ndarray | None, int, bool]] = []
    _shape_validated = False
    refine_requested = predict_refinement_requested(
        config.signal.refine_signal_map, config.signal.signal_refiner
    )
    n_refine_attempted = 0
    n_refine_failed = 0
    # signal_kmer encoding is batched once for the whole worker call rather
    # than once per chunk (issue #260): each pending entry is
    # (index into `results`, seq_ints, seq_to_sig_map), filled in after every
    # read has been processed.
    _pending_signal_kmer: list[tuple[int, np.ndarray, np.ndarray]] = []

    # Batch-read all POD5 signals via the process-local reader cache.
    read_info_by_id = {ri.read_id: ri for ri in read_infos}
    pod5_cache = read_pod5_signals_batch_cached(config.pod5_path, list(read_info_by_id.keys()))

    for read_info in read_infos:
        try:
            cached = pod5_cache.get(read_info.read_id)
            if cached is None:
                continue
            raw_signal, pod5_metadata = cached

            # Build SignalConfig with compute_features override
            sig_cfg = SignalConfig(
                reverse_signal=config.signal.reverse_signal,
                anchor=config.signal.anchor,
                norm_method=config.signal.norm_method,
                pa_mean=config.signal.pa_mean,
                pa_stdev=config.signal.pa_stdev,
                refine_signal_map=config.signal.refine_signal_map,
                signal_refiner=config.signal.signal_refiner,
                compute_features=config.requires_features or config.signal_in_channels > 1,
                feature_channels=config.signal.feature_channels,
            )

            # One resolver, no silent re-anchoring (issue #514 S4): a read with no
            # MD tag and no FASTA raises here and is skipped, not basecall-anchored.
            ref_seq = read_info.reference_sequence
            if config.signal.anchor == "reference":
                ref_seq, _ref_source = resolve_read_info_reference(
                    read_info, config.motif.reference_sequences, config.reference_fasta
                )
            # Read order for a reverse-strand alignment (issue #514 S8b); a
            # no-op for forward reads, the only ones a forward-policy model sees.
            read_seq, read_cigar, ref_seq, _ = orient_alignment(
                read_info.sequence, read_info.cigar_tuples, ref_seq, read_info.is_reverse
            )

            leech_read = build_leech_read(
                read_id=read_info.read_id,
                sequence=read_seq,
                raw_signal=raw_signal,
                move_table=read_info.to_move_table(),
                signal_config=sig_cfg,
                reference_sequence=ref_seq,
                cigar_tuples=read_cigar,
                cal_offset=pod5_metadata.get("calibration_offset"),
                cal_scale=pod5_metadata.get("calibration_scale"),
            )

            # Find motif positions
            if config.motif.motif is not None:
                searcher = get_motif_searcher(
                    mode=predict_motif_mode(config.motif.reference_sequences, config.strand_policy),
                    reference_sequences=config.motif.reference_sequences,
                    skip_indels=config.motif.skip_motif_indels,
                    anchor=config.signal.anchor,
                    require_query_mapping=config.motif.require_query_mapping,
                )
                aln = read_info.to_mock_alignment()
                matches = searcher.find_motif_positions(
                    read_info.read_id,
                    # The sequence chunks are cut from -- under
                    # anchor="reference" that is the aligned reference
                    # slice, which `leech_read.sequence` already is.
                    # `read_info.sequence` is the basecall, a different
                    # coordinate frame.
                    leech_read.sequence,
                    aln,
                    config.motif.motif,
                )
                positions = [m.position + config.motif.motif_offset for m in matches]
                junction_by_base = {
                    m.position + config.motif.motif_offset: (m.junction_indel, m.junction_mapped)
                    for m in matches
                }
            else:
                kmer_context = config.chunk.kmer_context
                positions = list(range(kmer_context, leech_read.num_bases - kmer_context))
                junction_by_base = {}

            if refine_requested and positions:
                n_refine_attempted += 1
                n_refine_failed += int(bool(leech_read.metadata.get("refine_failed")))

            for base_idx in positions:
                chunk = leech_read.get_chunk(base_idx, config=config.chunk)
                if chunk is None:
                    continue

                # Signal (with optional kmer residual channel)
                sig = prepare_signal_channels(chunk, config.signal_len, config.signal_in_channels)

                # Sequence encoding. signal_kmer's own encoding is deferred to
                # a single batched Rust call after the read loop (below);
                # `enc_seq` is a placeholder here and backfilled in place.
                pending_seq_ints: np.ndarray | None = None
                pending_seq_to_sig: np.ndarray | None = None
                if config.seq_encoding == "signal_kmer":
                    seq_ctx = chunk.get("sequence_with_kmer_context")
                    seq_to_sig = chunk.get("seq_to_sig_map")
                    if seq_ctx is not None and isinstance(seq_to_sig, np.ndarray):
                        pending_seq_ints = sequence_to_int(seq_ctx)
                        pending_seq_to_sig = seq_to_sig
                        enc_seq = None
                    else:
                        from leech.preparation.encoding import encode_kmer as _enc

                        enc_seq = _enc(chunk["sequence"]).numpy()
                else:
                    from leech.preparation.encoding import encode_kmer as _enc

                    enc_seq = _enc(chunk["sequence"]).numpy()

                # Features
                feat = None
                if config.requires_features:
                    feat_arr = np.asarray(chunk["features"])
                    if feat_arr.size > 0:
                        feat = prepare_inference_features(
                            feat_arr.astype(np.float32),
                            kmer_len=config.kmer_len,
                            feature_start=chunk.get("feature_start"),
                            dwell_offset=config.dwell_offset,
                            wide_features=config.wide_features,
                            dwell_templates=dwell_templates_arr,
                            template_min_pos=dwell_template_min_pos,
                            dwell_row=dwell_row,
                        )

                if not _shape_validated:
                    # config is InferenceConfig dataclass; build dict for validator
                    _cfg_dict = {
                        "signal_in_channels": config.signal_in_channels,
                        "signal_len": config.signal_len,
                    }
                    validate_inference_shapes(sig, feat, _cfg_dict)
                    _shape_validated = True

                junction_indel, junction_mapped = junction_by_base.get(base_idx, (0, False))
                results.append(
                    (
                        read_info.read_id,
                        base_idx,
                        sig,
                        enc_seq,
                        feat,
                        junction_indel,
                        junction_mapped,
                    )
                )
                if pending_seq_ints is not None:
                    _pending_signal_kmer.append(
                        (len(results) - 1, pending_seq_ints, pending_seq_to_sig)
                    )

        except InferenceConfigError:
            # A model/extraction mismatch fails every read identically; swallowing
            # it per read finishes "successfully" with no predictions (issue #456).
            raise
        except Exception as e:
            logger.warning(f"Worker: skipping read {read_info.read_id}: {e}")
            continue

    if _pending_signal_kmer:
        n = len(_pending_signal_kmer)
        max_si = max(seq_ints.shape[0] for _, seq_ints, _ in _pending_signal_kmer)
        max_s2 = max(s2s.shape[0] for _, _, s2s in _pending_signal_kmer)
        padded_seq_ints = np.full((n, max_si), -1, dtype=np.int8)
        padded_s2s = np.full((n, max_s2), config.signal_len, dtype=np.int32)
        for i, (_, seq_ints, s2s) in enumerate(_pending_signal_kmer):
            padded_seq_ints[i, : seq_ints.shape[0]] = seq_ints
            padded_s2s[i, : s2s.shape[0]] = s2s
        batch_enc = encode_signal_kmer_batch(
            padded_seq_ints, padded_s2s, config.signal_len, tuple(config.signal_kmer_context)
        )
        for i, (result_idx, _, _) in enumerate(_pending_signal_kmer):
            rid, bidx, sig, _, feat, ji, jm = results[result_idx]
            results[result_idx] = (rid, bidx, sig, batch_enc[i], feat, ji, jm)

    return results, n_refine_attempted, n_refine_failed


@python_backend_if_requested
def run_inference(
    model_and_config: tuple[torch.nn.Module | ModelInferenceWrapper | RemoraModelWrapper, dict]
    | None = None,
    model_path: Path | None = None,
    pod5_path: Path | None = None,
    bam_path: Path | None = None,
    output_path: Path | None = None,
    device: str = "cuda",
    min_mapq: int = 0,
    motif: str | None = None,
    motif_offset: int = 0,
    batch_size: int = 256,
    base_justify: str = "center",
    reverse_signal: bool = True,
    num_workers: int = 0,
    chunk_size: int = 100,
    anchor: str = "reference",
    reference_fasta: Path | None = None,
    raw: bool = False,
    min_confidence: int = 0,
    min_margin: int = 0,
    abstain_on_junction_indel: bool = False,
    read_batch_size: int = 10_000,
    backend: str = "auto",
    no_compile: bool = False,
    output_format: str = "bam",
    copy_tags: list[str] | None = None,
    parameter_sources: dict[str, bool] | None = None,
    kmer_table: Path | None = None,
    strict_provenance: bool = False,
) -> None:
    """
    Run inference on POD5 and BAM files.

    Supports both leech native models and Remora TorchScript models (auto-detected).
    Supports parallel chunk extraction via num_workers > 0.

    Args:
        model_and_config: Pre-loaded (wrapper_or_model, config) tuple.
        model_path: Path to model checkpoint directory or Remora .pt file.
        pod5_path: Path to POD5 file with raw signal
        bam_path: Path to input BAM file with alignments
        output_path: Path to output BAM file with predictions
        raw: Write full float probabilities (default: compact uint8)
        min_confidence: Confidence threshold in 0-255 uint8 space
        min_margin: Margin threshold in 0-255 uint8 space
        abstain_on_junction_indel: Multiclass only (BAM ``aa`` tag / TSV
            ``predicted_aa``). When True, ``min_margin`` is enforced only on
            chunks whose motif junction is disrupted (unmapped, or a nonzero
            CIGAR indel) rather than on every chunk -- issue #282's compound
            abstention rule. A ``junction_indel``/``junction_mapped`` value is
            always attached to a multiclass prediction when a motif
            measurement was made, regardless of this flag; it only changes
            whether that value gates the call.
        device: Device for inference
        min_mapq: Minimum mapping quality
        motif: Optional motif to filter predictions (auto-read from config if None)
        motif_offset: Offset within motif for prediction (auto-read from config if 0)
        batch_size: Chunks per forward pass
        base_justify: Signal justification within focus base
        reverse_signal: Whether to reverse signal for RNA
        num_workers: Parallel chunk extraction workers (0=sequential).
            Only beneficial with GPU inference, where CPU chunk extraction
            overlaps with GPU forward passes. For CPU-only inference, the
            sequential path (0) is faster due to batched POD5 access and
            no multiprocessing overhead.
        backend: Extraction backend. "auto" uses Rust if available, "rust"
            forces Rust (error if unavailable), "python" forces Python.
        chunk_size: Reads per worker batch
        anchor: "basecall" or "reference" for reference-anchored mode
        reference_fasta: Path to reference FASTA (for reference-anchored mode)
        read_batch_size: Reads per mega-batch for memory-bounded streaming (default 50K).
            Each mega-batch loads BAM alignments + POD5 signals, runs inference,
            writes predictions, then frees memory. Set to 0 to disable (load all).
        output_format: "bam" for BAM output with tags, "tsv" for gzipped TSV.
            TSV mode requires a multiclass model.
        parameter_sources: Optional ``{param_name: was_explicit}`` from
            click's ``get_parameter_source``, so an explicit CLI value that
            equals its own default is still checked against the model config
            rather than assumed to be "not passed" (see
            ``InferenceSpec.from_config``).
        strict_provenance: Refuse (instead of warn) when the BAM's basecaller
            differs from the one the model's config records, or either is
            unrecorded (issue #399).
    """
    logger.info(f"Extraction backend: {backend}")

    # Load model
    if model_and_config is not None:
        wrapper_or_model, config = model_and_config
    elif model_path is not None:
        logger.info(f"Loading model from {model_path}")
        wrapper_or_model, config = load_model_auto(model_path, device=device)
    else:
        raise ValueError("Either model_and_config or model_path must be provided")

    # The basecaller the model trained on vs the one behind this BAM (#399).
    from leech.io.run_info import check_basecaller_provenance

    check_basecaller_provenance(config.get("basecaller"), bam_path, strict=strict_provenance)

    # The model's declared molecule and sample rate vs this POD5's run info
    # (issue #514 S14); a model recording neither is legacy, unverified.
    from leech.deployment import check_deployment_against_data

    if pod5_path is not None:
        check_deployment_against_data(config, pod5_path)

    # Determine if this is a Remora model or a leech model
    is_remora = config.get("is_remora", False)

    if is_remora:
        model_wrapper = wrapper_or_model
    elif isinstance(wrapper_or_model, ModelInferenceWrapper):
        model_wrapper = wrapper_or_model
    else:
        model_wrapper = ModelInferenceWrapper(wrapper_or_model, config["model_name"])

    # The checkpoint's own directory, for resolving a non-absolute
    # dwell_template_table (issue #369) -- a checkpoint is a directory
    # (config.json + model_best.pt); a Remora/leech-exported model is a
    # single .pt file, so its containing directory is the closest analogue.
    # None when the caller passed a pre-loaded (model, config) with no
    # model_path of its own -- the recorded value (if any) then stays
    # whatever it was, and only resolves if it happens to be absolute.
    model_dir: Path | None = None
    if model_path is not None:
        _model_path = Path(model_path)
        model_dir = _model_path if _model_path.is_dir() else _model_path.parent

    spec = InferenceSpec.from_config(
        config,
        model_type=getattr(model_wrapper, "model_type", ""),
        motif=motif,
        motif_offset=motif_offset,
        base_justify=base_justify,
        anchor=anchor,
        reference_fasta=reference_fasta,
        reverse_signal=reverse_signal,
        default_refine_scale_iters=-1 if is_remora else 2,
        parameter_sources=parameter_sources,
        model_dwell_margin=lambda: (
            getattr(model_wrapper.model, "dwell_margin", 0)
            if hasattr(model_wrapper, "model")
            else 0
        ),
        base_dir=model_dir,
    )
    # Standard MM/ML only when the model declares what its positive class means
    # as a SAM modification (#514 S13, D10); MP/lm are written either way.
    mod_tags = ModTagWriter.for_spec(spec)
    if mod_tags is not None:
        logger.info(
            f"Writing MM/ML for {mod_tags.mod_base}+{mod_tags.mod_code} (declared by the model)"
        )
    # Strand policy is the model's (issue #514 S8b): a "both" model sees
    # reverse-strand alignments, oriented into read order on every extraction
    # path; a "forward" one (and every checkpoint predating S8) never does.
    include_reverse = spec.strand_policy == "both"
    logger.info(f"Strand policy (from the model): {spec.strand_policy}")
    signal_len = spec.signal_len
    kmer_len = spec.kmer_len
    seq_encoding = spec.seq_encoding
    signal_kmer_context = spec.signal_kmer_context
    dwell_offset = spec.dwell_offset
    signal_context = spec.signal_context
    kmer_context = spec.kmer_context
    requires_features = spec.requires_features
    wide_features = spec.wide_features
    _feature_start = spec.feature_start
    _feature_end = spec.feature_end
    num_out = spec.num_out
    is_multiclass = spec.is_multiclass
    motif = spec.motif
    motif_offset = spec.motif_offset
    base_justify = spec.base_justify
    anchor = spec.anchor
    reference_fasta = spec.reference_fasta
    # From here on the model's own orientation, not the CLI default (#514 S2).
    reverse_signal = spec.reverse_signal

    # Load per-AA dwell templates if this checkpoint was trained with them
    # (issue #370). `run_bundle_inference` has always done this;
    # `run_inference` had no equivalent, so a template checkpoint
    # (num_features = base + n_aa) failed shape validation on the first
    # chunk. `load_inference_dwell_template` is the one definition of this
    # load, shared with bundle.py.
    dwell_template = load_inference_dwell_template(spec, model_dir)
    dwell_templates_arr: np.ndarray | None = (
        dwell_template.templates if dwell_template is not None else None
    )
    dwell_template_min_pos: int = dwell_template.min_pos if dwell_template is not None else 0
    dwell_row: int | None = dwell_template.dwell_row if dwell_template is not None else None

    int_to_label = {v: k for k, v in spec.label_map.items()} if spec.label_map else None

    # Signal map refinement setup
    refine_signal_map = spec.refine_signal_map
    signal_refiner = None
    if refine_signal_map:
        from leech.inference.helpers import resolve_inference_kmer_table
        from leech.signal_refine import SigMapRefiner

        kmer_table_path = resolve_inference_kmer_table(spec.kmer_table_sha256, kmer_table)
        signal_refiner = SigMapRefiner.from_table(
            kmer_table_path,
            half_bandwidth=spec.refine_half_bandwidth,
            scale_iters=spec.refine_scale_iters,
            center_idx=spec.refine_kmer_center_idx,
        )
        logger.info(
            f"Signal map refinement enabled: half_bw={spec.refine_half_bandwidth}, "
            f"scale_iters={spec.refine_scale_iters}, center_idx={spec.refine_kmer_center_idx}"
        )

    logger.info(f"Signal length: {signal_len}, K-mer length: {kmer_len}")
    if is_multiclass:
        logger.info(f"Multi-class model: num_out={num_out}")
    if spec.signal_context_bases is not None:
        logger.info(
            f"Base-defined signal window: {spec.signal_context_bases} "
            f"(padded/centre-cropped to signal_len={signal_len})"
        )
    else:
        logger.info(f"Signal context: {signal_context}")
    logger.info(f"Sequence encoding: {seq_encoding}, base_justify: {base_justify}")
    if _feature_start is not None or _feature_end is not None:
        _fs = _feature_start if _feature_start is not None else -kmer_context
        _fe = _feature_end if _feature_end is not None else kmer_context
        logger.info(f"Feature window: [{_fs}, {_fe}] relative to focus (width={_fe - _fs + 1})")
    logger.info(f"Motif: {motif} (offset={motif_offset})")
    logger.info(f"anchor: {anchor}")
    if reference_fasta is not None:
        logger.info(f"reference_fasta: {reference_fasta}")

    # Open BAM for header and normalization detection
    bam_in = pysam.AlignmentFile(str(bam_path), "rb")

    # Detect normalization method: read from config, with sm/sd tag override for Remora
    norm_method = config.get("signal_norm", "median_mad")
    pa_mean = config.get("pa_mean")
    pa_stdev = config.get("pa_stdev")
    if is_remora:
        # Peek at first alignment for pa_scaling tags
        for first_aln in bam_in.fetch(until_eof=True):
            if first_aln.query_name is not None:
                if first_aln.has_tag("sm") and first_aln.has_tag("sd"):
                    pa_mean = float(first_aln.get_tag("sm"))
                    pa_stdev = float(first_aln.get_tag("sd"))
                    norm_method = "pa_scaling"
                    logger.info(f"Using pa_scaling normalization (sm={pa_mean}, sd={pa_stdev})")
                break

    if abstain_on_junction_indel and not is_multiclass:
        raise RuntimeError(
            "--abstain-on-junction-indel is only supported for multiclass models: it "
            "gates the multiclass 'aa'/predicted_aa call, which a binary/pairwise model's "
            "MP/ML BAM tags have no equivalent of. Drop the flag for a binary model."
        )

    # Create output writer (BAM or TSV)
    if output_path is None:
        raise ValueError("run_inference requires output_path")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tsv_writer = None
    bam_out = None
    if output_format == "tsv":
        if not is_multiclass:
            raise RuntimeError(
                "TSV output is only supported for multiclass models. "
                "Use .bam extension for binary models."
            )
        from leech.io.tsv_writer import TsvPredictionWriter

        _has_cl = (
            config.get("cl_regression", False)
            and config.get("cl_regression_head_state_dict") is not None
        )
        if int_to_label:
            _tsv_class_names = [int_to_label[i] for i in range(num_out)]
        else:
            _tsv_class_names = [str(i) for i in range(num_out)]
        tsv_writer = TsvPredictionWriter(
            output_path,
            _tsv_class_names,
            _has_cl,
            copy_tags=copy_tags,
            min_margin=min_margin,
            abstain_on_junction_indel=abstain_on_junction_indel,
        )
        logger.info(f"TSV output: {output_path} ({len(_tsv_class_names)} classes)")
    else:
        bam_out = pysam.AlignmentFile(
            str(output_path), "wb", header=output_bam_header(bam_in, spec.strand_policy)
        )
    bam_in.close()

    total_reads = 0
    total_predictions = 0

    inner_model = getattr(model_wrapper, "model", None)
    if isinstance(inner_model, torch.nn.Module):
        inner_model.eval()
    if hasattr(model_wrapper, "eval"):
        model_wrapper.eval()

    # Set up CL regression head if present in config (multiclass bundles)
    _cl_head: torch.nn.Module | None = None
    if config.get("cl_regression") and isinstance(model_wrapper, ModelInferenceWrapper):
        from leech.losses import RegressionHead

        cl_state = config.get("cl_regression_head_state_dict")
        if cl_state is not None:
            repr_dim = model_wrapper.enable_repr_capture()
            _cl_head = RegressionHead(input_dim=repr_dim)
            _cl_head.load_state_dict(cl_state)
            _cl_head.to(device)
            _cl_head.eval()
            logger.info(f"CL regression head loaded (repr_dim={repr_dim})")

    # Enable TF32 matmul for better performance on Ampere+ GPUs.
    if device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")

    # torch.compile decision deferred until after BAM read count is known (see below)

    # Skip feature computation when model doesn't need them (big speedup)
    # But always compute when signal_in_channels > 1 (needed for kmer residual)
    signal_in_channels = spec.signal_in_channels
    compute_features = requires_features or signal_in_channels > 1

    # Load reference sequences for reference-anchored mode and/or reference-based motif search
    reference_sequences = None
    # Under strand_policy "both" (genome-scale DNA) nothing is loaded whole:
    # motif search runs on the oriented extraction sequence, and a read without
    # an MD tag is resolved from the indexed FASTA one slice at a time (#514).
    lazy_reference_fasta = reference_fasta if include_reverse else None
    if (anchor == "reference" or motif is not None) and not include_reverse:
        from leech.io import get_reference_sequences

        reference_sequences = get_reference_sequences(bam_path, reference_fasta)
        logger.info(f"Loaded {len(reference_sequences)} reference sequences")

    # Create motif searcher (reference-based when reference_sequences available)
    motif_searcher = get_motif_searcher(
        mode=predict_motif_mode(reference_sequences, spec.strand_policy),
        reference_sequences=reference_sequences,
        skip_indels=spec.skip_motif_indels,
        anchor=anchor,
        # Recorded by `data prepare` and carried through `model train`. Without
        # it, a corpus prepared with --no-require-query-mapping was scored at
        # predict time with the gate back on, i.e. on a different read
        # population than the model was trained on.
        require_query_mapping=spec.require_query_mapping,
    )

    # Prepare class_names_str for multiclass (shared across mega-batches)
    class_names_str = None
    if is_multiclass:
        if int_to_label:
            class_names = [int_to_label[i] for i in range(num_out)]
            class_names_str = ",".join(class_names)
        else:
            class_names_str = ",".join(str(i) for i in range(num_out))

    logger.info(f"Streaming inference with read_batch_size={read_batch_size}")

    bam_drops = BamFilterStats()
    reset_reference_tally()
    n_total_reads = count_bam_reads(bam_path)
    n_total_mega_batches = math.ceil(n_total_reads / read_batch_size) if n_total_reads > 0 else 0
    logger.info(
        f"BAM contains ~{n_total_reads} mapped reads -> ~{n_total_mega_batches} mega-batches "
        f"of {read_batch_size}"
    )
    mega_batch_idx = 0

    _maybe_compile_for_predict(
        model_wrapper,
        device=device,
        n_total_reads=n_total_reads,
        batch_size=batch_size,
        no_compile=no_compile,
    )

    # `--backend` is settled before `--workers` is looked at (issue #263): the
    # mp.Pool below is the *Python* extraction path, so it may only run when
    # Rust is not going to be used. A usable Rust backend runs the threaded
    # sequential path instead -- as `run_bundle_inference` already does -- and
    # `--backend rust` that cannot be honored raises here, not after the pool.
    if num_workers > 0:
        _rust_usable, *_ = check_rust_extraction_available(
            backend,
            norm_method,
            spec.recover_softclip_signal,
            signal_context_bases=spec.signal_context_bases,
            mask_seq_side=spec.mask_seq_side,
        )
        if _rust_usable:
            logger.info(
                f"--workers {num_workers} ignored: the Rust backend extracts on its own "
                "threads (use --backend python for the multiprocessing path)"
            )
            num_workers = 0

    # Refinement outcome over the reads scored (issue #514 S10), reported once
    # at the end of the run by whichever extraction path ran.
    refine_tally = RefineTally(predict_refinement_requested(refine_signal_map, signal_refiner))
    refine_backend = "python"

    if num_workers > 0:
        # ---- Parallel path (mega-batched) ----
        from leech.io.bam_reader import ReadInfo

        logger.info(f"Parallel inference with {num_workers} workers")

        inf_config = InferenceConfig(
            pod5_path=pod5_path,
            signal=SignalConfig(
                reverse_signal=reverse_signal,
                anchor=anchor,
                norm_method=norm_method,
                pa_mean=pa_mean,
                pa_stdev=pa_stdev,
                refine_signal_map=refine_signal_map,
                signal_refiner=signal_refiner,
                feature_channels=spec.feature_channels,
            ),
            motif=MotifConfig(
                motif=motif,
                motif_offset=motif_offset,
                reference_sequences=reference_sequences,
                skip_motif_indels=spec.skip_motif_indels,
                require_query_mapping=spec.require_query_mapping,
            ),
            chunk=ChunkConfig(
                base_justify=base_justify,
                feature_start=_feature_start,
                feature_end=_feature_end,
                signal_context=signal_context,
                kmer_context=kmer_context,
                recover_softclip_signal=spec.recover_softclip_signal,
                signal_context_bases=spec.signal_context_bases,
                signal_len=signal_len,
                mask_seq_side=spec.mask_seq_side,
            ),
            seq_encoding=seq_encoding,
            signal_kmer_context=signal_kmer_context,
            signal_len=signal_len,
            kmer_len=kmer_len,
            dwell_offset=dwell_offset,
            wide_features=wide_features,
            requires_features=requires_features,
            signal_in_channels=signal_in_channels,
            strand_policy=spec.strand_policy,
            reference_fasta=lazy_reference_fasta,
        )

        calibration = spec.calibration
        _batch_fn_p = (
            functools.partial(
                _run_batch_multiclass,
                calibration=calibration,
                cl_regression_head=_cl_head,
            )
            if is_multiclass
            else _run_batch
        )

        def _run_worker_batch(sigs, seqs, feats, meta) -> None:
            """Flush callback: score one batch into the current mega-batch's ``pending``."""
            _batch_fn_p(
                sigs,
                seqs,
                feats,
                meta,
                model_wrapper,
                requires_features,
                device,
                pending,
            )

        with Progress() as progress:
            task = progress.add_task("[cyan]Running inference...", total=None)

            with mp.Pool(processes=num_workers) as pool:
                for aln_batch in iter_bam_batches(
                    bam_path,
                    batch_size=read_batch_size,
                    min_mapq=min_mapq,
                    stats=bam_drops,
                    include_reverse=include_reverse,
                ):
                    logger.info(f"Mega-batch: {len(aln_batch)} alignments read from BAM")

                    # Build ReadInfo objects from this mega-batch
                    read_infos = []
                    for aln in aln_batch:
                        try:
                            read_infos.append(ReadInfo(aln))
                        except Exception as e:
                            logger.warning(f"Skipping read {aln.query_name}: {e}")

                    logger.info(
                        f"Built {len(read_infos)} ReadInfo objects, "
                        f"dispatching to {num_workers} workers"
                    )

                    if not read_infos:
                        if bam_out is not None:
                            for aln in aln_batch:
                                bam_out.write(aln)
                        total_reads += len(aln_batch)
                        continue

                    # Split into worker sub-batches and dispatch
                    worker_batches = [
                        read_infos[i : i + chunk_size]
                        for i in range(0, len(read_infos), chunk_size)
                    ]
                    worker_args = [(wb, inf_config, dwell_template) for wb in worker_batches]

                    pending: dict[str, list] = {}
                    accumulator = BatchAccumulator(batch_size, _run_worker_batch)
                    for worker_results, n_att, n_fail in pool.imap_unordered(
                        _inference_worker, worker_args
                    ):
                        refine_tally.add(n_att, n_fail)
                        for read_id, base_idx, sig, enc_seq, feat, ji, jm in worker_results:
                            # The template, if any, is already applied inside
                            # the worker -- before it narrowed the feature
                            # window to the model's k-mer width, the same
                            # order training used (issue #376).
                            accumulator.add(sig, enc_seq, feat, (read_id, base_idx, ji, jm))
                        # One worker's results never share a batch with the
                        # next worker's -- imap_unordered hands them back
                        # whole, and this is the batching the path has always
                        # had.
                        accumulator.flush()

                    # Write this mega-batch's predictions
                    if tsv_writer is not None:
                        batch_preds = tsv_writer.write_predictions(aln_batch, pending, int_to_label)
                    else:
                        batch_preds = _write_mega_batch_predictions(
                            aln_batch,
                            pending,
                            bam_out,
                            is_multiclass,
                            int_to_label,
                            class_names_str,
                            raw,
                            min_confidence,
                            min_margin,
                            abstain_on_junction_indel,
                            mod_tags=mod_tags,
                        )
                    total_reads += len(aln_batch)
                    total_predictions += batch_preds
                    mega_batch_idx += 1
                    logger.info(
                        f"Mega-batch {mega_batch_idx}/{n_total_mega_batches} complete: "
                        f"wrote {batch_preds} predictions for {len(aln_batch)} reads"
                    )

                    progress.update(
                        task,
                        advance=0,
                        description=(
                            f"[cyan]Processed {total_reads} reads "
                            f"({total_predictions} predictions)..."
                        ),
                    )

    else:
        # ---- Sequential path (mega-batched, double-buffered GPU) ----
        from concurrent.futures import Future, ThreadPoolExecutor

        pending: dict[str, list] = {}
        _shape_validated = False

        calibration = spec.calibration
        _batch_fn = (
            functools.partial(
                _run_batch_multiclass,
                calibration=calibration,
                cl_regression_head=_cl_head,
            )
            if is_multiclass
            else _run_batch
        )

        def _score_batch(sigs, seqs, feats, meta) -> None:
            """Score one batch into the *current* ``pending`` dict.

            A plain closure, not ``functools.partial(..., pending=pending)``:
            ``_finalize_mega_batch`` below rebinds the name ``pending`` to a
            fresh dict every mega-batch (so the async BAM-write thread can
            keep draining the old one without racing the next mega-batch's
            writes). A partial captures the dict *object* bound at
            construction and keeps writing into it forever; a closure looks
            ``pending`` up again on every call, which is what a rebind needs.
            """
            _batch_fn(sigs, seqs, feats, meta, model_wrapper, requires_features, device, pending)

        # Double-buffered, single-worker GPU submission (PR #253): the
        # accumulator has already detached each batch's buffers when it
        # flushes, so the GPU thread owns them and extraction keeps filling
        # the next batch while this one scores.
        gpu_runner = GpuBatchRunner(_score_batch)
        accumulator = BatchAccumulator(batch_size, gpu_runner.submit)
        _bam_write_executor = ThreadPoolExecutor(max_workers=1)
        _bam_write_future: Future | None = None

        seq_signal_config = SignalConfig(
            reverse_signal=reverse_signal,
            anchor=anchor,
            norm_method=norm_method,
            pa_mean=pa_mean,
            pa_stdev=pa_stdev,
            refine_signal_map=refine_signal_map,
            signal_refiner=signal_refiner,
            compute_features=compute_features,
            feature_channels=spec.feature_channels,
        )
        seq_chunk_config = ChunkConfig(
            base_justify=base_justify,
            feature_start=_feature_start,
            feature_end=_feature_end,
            signal_context=signal_context,
            kmer_context=kmer_context,
            recover_softclip_signal=spec.recover_softclip_signal,
            signal_context_bases=spec.signal_context_bases,
            signal_len=signal_len,
            mask_seq_side=spec.mask_seq_side,
        )

        # Extraction thread count + rust setup (all three shared with
        # run_bundle_inference via helpers.py).
        _MAX_THREADS = 8  # sensible cap to avoid oversubscription on shared nodes
        _avail_cpus = cap_rayon_threads_for_slurm(max_cap=_MAX_THREADS)
        n_extract = max(1, _avail_cpus - 6)  # reserve headroom for main + GPU I/O

        logger.info(f"Sequential path with {n_extract} extraction threads, double-buffered GPU")

        (
            _use_rust_extraction,
            _rs_extract_inference_chunks,
            _rs_preload_pod5_signals,
            _rs_extract_chunks_from_preloaded,
        ) = check_rust_extraction_available(
            backend,
            norm_method,
            seq_chunk_config.recover_softclip_signal,
            signal_context_bases=spec.signal_context_bases,
            mask_seq_side=seq_chunk_config.mask_seq_side,
        )
        if _use_rust_extraction:
            refine_backend = "rust"
            logger.info("Using Rust monolithic extraction (escapepod-rs + leech_core)")
        else:
            logger.info(
                "Using Python extraction path"
                + (" (forced via --backend python)" if backend == "python" else "")
            )

        # Check for prefetch support (split POD5 preload + chunk extraction)
        _has_prefetch = (
            _use_rust_extraction
            and _rs_preload_pod5_signals is not None
            and _rs_extract_chunks_from_preloaded is not None
        )
        if _has_prefetch:
            logger.info("POD5 prefetch pipeline enabled (overlapped I/O)")

        def _extract_one_read(
            aln: pysam.AlignedSegment,
        ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray | None, tuple[str, int, int, bool]]]:
            """Extract ready-to-batch chunks from one alignment. Thread-safe."""
            read_id = aln.query_name
            read_seq = aln.query_sequence
            if read_id is None or read_seq is None:
                return []

            try:
                move_table = extract_move_table(aln)
                assert pod5_reader is not None  # Python extraction opens the reader
                raw_signal, pod5_metadata = pod5_reader.get_signal(read_id)

                ref_seq = None
                cigar_tuples = None
                if seq_signal_config.anchor == "reference":
                    ref_seq, _ref_source = resolve_alignment_reference(
                        aln, reference_sequences, lazy_reference_fasta
                    )
                    cigar_tuples = aln.cigartuples
                read_seq, cigar_tuples, ref_seq, _ = orient_alignment(
                    read_seq, cigar_tuples, ref_seq, aln.is_reverse
                )

                leech_read = build_leech_read(
                    read_id=read_id,
                    sequence=read_seq,
                    raw_signal=raw_signal,
                    move_table=move_table,
                    signal_config=seq_signal_config,
                    metadata={},
                    reference_sequence=ref_seq,
                    cigar_tuples=cigar_tuples,
                    cal_offset=pod5_metadata.get("calibration_offset"),
                    cal_scale=pod5_metadata.get("calibration_scale"),
                )
            except Exception as e:
                logger.warning(f"Skipping read {read_id}: {e}")
                return []

            # Find positions to predict
            assert motif is not None
            matches = motif_searcher.find_motif_positions(
                leech_read.read_id, leech_read.sequence, aln, motif
            )
            positions = [m.position + motif_offset for m in matches]
            refine_tally.add_read(leech_read, len(positions))
            # Junction disruption at each position's motif span (issue #282),
            # looked up by base_idx after chunks_for_read (which may drop
            # some positions) rather than threaded through it.
            junction_by_base = {
                m.position + motif_offset: (m.junction_indel, m.junction_mapped) for m in matches
            }

            return [
                (
                    sig,
                    seq_arr,
                    feat,
                    (read_id, base_idx, *junction_by_base.get(base_idx, (0, False))),
                )
                for sig, seq_arr, feat, base_idx in chunks_for_read(
                    leech_read,
                    positions,
                    chunk_config=seq_chunk_config,
                    signal_len=signal_len,
                    seq_encoding=seq_encoding,
                    signal_kmer_context=signal_kmer_context,
                    requires_features=requires_features,
                    kmer_len=kmer_len,
                    dwell_offset=dwell_offset,
                    wide_features=wide_features,
                    signal_in_channels=signal_in_channels,
                    dwell_templates=dwell_templates_arr,
                    template_min_pos=dwell_template_min_pos,
                    dwell_row=dwell_row,
                )
            ]

        _extract_pool = ThreadPoolExecutor(max_workers=n_extract)

        # Shared Rust kwargs + metadata collection (shared with
        # run_bundle_inference via helpers.py).
        assert motif is not None  # type narrowing for helpers below
        _rs_kwargs = build_rust_extraction_kwargs(
            signal_context=signal_context,
            kmer_context=kmer_context,
            signal_len=signal_len,
            compute_features=compute_features,
            reverse_signal=reverse_signal,
            feature_start=_feature_start,
            feature_end=_feature_end,
            anchor=anchor,
            seq_encoding=seq_encoding,
            signal_kmer_context=signal_kmer_context,
            refine_signal_map=refine_signal_map,
            signal_refiner=signal_refiner,
            refine_half_bandwidth=spec.refine_half_bandwidth,
            refine_scale_iters=spec.refine_scale_iters,
            signal_in_channels=signal_in_channels,
            base_justify=base_justify,
            signal_context_bases=spec.signal_context_bases,
            feature_channels=spec.feature_channels,
        )

        def _collect_bam_metadata(aln_batch: list) -> tuple:
            return collect_bam_metadata_for_rust(
                aln_batch,
                motif=motif,
                motif_offset=motif_offset,
                motif_searcher=motif_searcher,
                anchor=anchor,
                reference_sequences=reference_sequences,
                reference_fasta=lazy_reference_fasta,
            )

        _SUB_BATCH_SIZE = 50_000  # Sub-batch Rust extraction for continuous GPU feeding

        def _extract_chunks_from_preloaded(preloaded, rs_meta):
            """Yield chunks in sub-batches for continuous GPU feeding.

            Instead of extracting all reads at once (blocking GPU for ~2 min),
            process ~25K reads at a time (~15-20s each) so chunks flow to GPU
            after each sub-batch completes.
            """
            (
                rs_rids,
                rs_seqs,
                rs_strides,
                rs_mvs,
                rs_ns,
                rs_trims,
                rs_motifs,
                rs_cigars,
                rs_refs,
                _rs_junctions,
            ) = rs_meta
            assert _rs_extract_chunks_from_preloaded is not None
            n = len(rs_rids)
            for start in range(0, n, _SUB_BATCH_SIZE):
                end = min(start + _SUB_BATCH_SIZE, n)
                if n > _SUB_BATCH_SIZE:
                    logger.info(
                        f"  Sub-batch {start // _SUB_BATCH_SIZE + 1}/"
                        f"{(n + _SUB_BATCH_SIZE - 1) // _SUB_BATCH_SIZE}: "
                        f"reads {start}-{end} of {n}"
                    )
                sub_chunks, n_att, n_fail = _rs_extract_chunks_from_preloaded(
                    preloaded,
                    read_ids=rs_rids[start:end],
                    sequences=rs_seqs[start:end],
                    mv_strides=rs_strides[start:end],
                    mv_arrays=rs_mvs[start:end],
                    num_samples_list=rs_ns[start:end],
                    trim_offsets=rs_trims[start:end],
                    motif_positions=rs_motifs[start:end],
                    cigar_tuples=rs_cigars[start:end] if anchor == "reference" else None,
                    reference_sequences=rs_refs[start:end] if anchor == "reference" else None,
                    **_rs_kwargs,
                )
                refine_tally.add(n_att, n_fail)
                yield from sub_chunks

        def _consume_rust_chunks(chunks, junction_lookup: dict[tuple[str, int], tuple[int, bool]]):
            """Iterate Rust chunks into batch buffers, flushing to GPU as needed.

            ``junction_lookup`` (from :func:`junction_lookup_from_rs_meta`) is
            built by the caller from the same metadata that produced
            ``chunks``' ``motif_positions`` -- Rust's own chunk tuples carry
            no junction information (issue #282).
            """
            nonlocal _shape_validated
            for sig, seq_arr, feat, read_id, base_idx in chunks:
                junction_indel, junction_mapped = junction_lookup.get(
                    (read_id, base_idx), (0, False)
                )
                if signal_in_channels > 1 and sig.ndim == 1:
                    sig = sig.reshape(signal_in_channels, -1)
                # Rust returns features at the full requested window width, the
                # same as a Python chunk's `features`. Both need the same
                # narrowing to the model's k-mer window -- this loop used to
                # skip it, so a wide-window corpus fed the model the wrong
                # width and `dwell_offset` was inert on the Rust path.
                feat = prepare_inference_features(
                    feat,
                    kmer_len=kmer_len,
                    feature_start=_feature_start,
                    dwell_offset=dwell_offset,
                    wide_features=wide_features,
                    dwell_templates=dwell_templates_arr,
                    template_min_pos=dwell_template_min_pos,
                    dwell_row=dwell_row,
                )
                if not _shape_validated:
                    validate_inference_shapes(sig, feat, config)
                    _shape_validated = True
                accumulator.add(
                    sig, seq_arr, feat, (read_id, base_idx, junction_indel, junction_mapped)
                )

        def _wait_for_bam_write():
            """Wait for any in-flight async BAM write to complete."""
            nonlocal _bam_write_future
            if _bam_write_future is not None:
                _bam_write_future.result()
                _bam_write_future = None

        def _finalize_mega_batch(aln_batch_to_write):
            """Flush GPU, submit async BAM write, update counters.

            BAM writes are overlapped with the next mega-batch's extraction.
            We serialize writes (wait for previous) since pysam is not thread-safe.
            """
            nonlocal total_reads, total_predictions, mega_batch_idx
            nonlocal pending, _bam_write_future
            accumulator.flush()
            gpu_runner.drain()
            # Wait for any previous BAM write (serializes bam_out access)
            _wait_for_bam_write()
            # Swap pending -> snapshot; next mega-batch gets a fresh dict
            write_pending = pending
            pending = {}
            batch_preds = len(write_pending)
            # Submit write to background thread
            if tsv_writer is not None:
                _bam_write_future = _bam_write_executor.submit(
                    tsv_writer.write_predictions,
                    aln_batch_to_write,
                    write_pending,
                    int_to_label,
                )
            else:
                _bam_write_future = _bam_write_executor.submit(
                    _write_mega_batch_predictions,
                    aln_batch_to_write,
                    write_pending,
                    bam_out,
                    is_multiclass,
                    int_to_label,
                    class_names_str,
                    raw,
                    min_confidence,
                    min_margin,
                    abstain_on_junction_indel,
                    mod_tags=mod_tags,
                )
            total_reads += len(aln_batch_to_write)
            total_predictions += batch_preds
            mega_batch_idx += 1
            logger.info(
                f"Mega-batch {mega_batch_idx}/{n_total_mega_batches} complete: "
                f"wrote {batch_preds} predictions for {len(aln_batch_to_write)} reads"
            )

        import queue as _queue
        import threading as _threading
        import time as _time

        _t_total_start = _time.perf_counter()

        with Progress() as progress:
            task = progress.add_task("[cyan]Running inference...", total=None)

            # Skip opening Python DatasetReader when Rust handles all POD5 I/O.
            # Opening a 40+ GB POD5 file in Python just to index it is expensive
            # and completely unused on the Rust extraction paths.
            _pod5_ctx = nullcontext() if _use_rust_extraction else POD5Reader(pod5_path)
            with _pod5_ctx as pod5_reader:
                if _has_prefetch:
                    # ---- Queue-based extraction pipeline ----
                    # A producer thread handles BAM reading, metadata collection,
                    # POD5 prefetch, and Rust extraction. It pushes (aln_batch, chunks)
                    # to a bounded queue. The main thread consumes from the queue,
                    # runs GPU inference, and writes results.
                    #
                    # Benefits over the previous prefetch pipeline:
                    # - Consumer (GPU + finalize) runs concurrently with producer
                    # - Metadata for batch N+1 overlaps with extraction of batch N
                    # - No synchronization gap between mega-batches
                    assert _rs_preload_pod5_signals is not None
                    assert _rs_extract_chunks_from_preloaded is not None

                    _SENTINEL = object()
                    _extraction_queue: _queue.Queue = _queue.Queue(maxsize=2)
                    _producer_error: BaseException | None = None

                    def _extraction_producer():
                        """Background thread: reads BAM -> metadata -> prefetch -> extract -> queue."""
                        nonlocal _producer_error
                        try:
                            _meta_exec = ThreadPoolExecutor(max_workers=1)
                            _prefetch_exec = ThreadPoolExecutor(max_workers=1)

                            # Pipeline state for overlapping metadata and prefetch
                            _prev = None  # (prefetch_future, rs_meta, aln_batch) or None
                            _meta_future = None

                            for aln_batch in iter_bam_batches(
                                bam_path,
                                batch_size=read_batch_size,
                                min_mapq=min_mapq,
                                stats=bam_drops,
                                include_reverse=include_reverse,
                            ):
                                if _prev is not None:
                                    p_future, p_meta, p_aln = _prev
                                    preloaded = p_future.result()
                                    p_rids = p_meta[0]

                                    # Overlap: start metadata for CURRENT batch
                                    # while extracting PREVIOUS (Rust releases GIL)
                                    _meta_future = _meta_exec.submit(
                                        _collect_bam_metadata, aln_batch
                                    )

                                    chunk_list: list = []
                                    if p_rids:
                                        for chunk in _extract_chunks_from_preloaded(
                                            preloaded, p_meta
                                        ):
                                            chunk_list.append(chunk)

                                    # Push to queue (blocks if queue full -- backpressure).
                                    # The junction lookup travels with the chunks: the
                                    # consumer thread never sees p_meta itself.
                                    _extraction_queue.put(
                                        (
                                            p_aln,
                                            chunk_list,
                                            len(p_rids),
                                            junction_lookup_from_rs_meta(p_meta),
                                        )
                                    )

                                    # Get metadata result (should be done by now)
                                    rs_meta = _meta_future.result()
                                else:
                                    # First batch -- no previous, collect metadata sync
                                    rs_meta = _collect_bam_metadata(aln_batch)

                                # Submit prefetch for current batch (overlaps with
                                # consumer processing + next BAM read)
                                cur_future = _prefetch_exec.submit(
                                    _rs_preload_pod5_signals,
                                    str(pod5_path),
                                    rs_meta[0],
                                )
                                _prev = (cur_future, rs_meta, aln_batch)

                            # Process final batch
                            if _prev is not None:
                                p_future, p_meta, p_aln = _prev
                                preloaded = p_future.result()
                                p_rids = p_meta[0]
                                chunk_list = []
                                if p_rids:
                                    for chunk in _extract_chunks_from_preloaded(preloaded, p_meta):
                                        chunk_list.append(chunk)
                                _extraction_queue.put(
                                    (
                                        p_aln,
                                        chunk_list,
                                        len(p_rids),
                                        junction_lookup_from_rs_meta(p_meta),
                                    )
                                )

                            _meta_exec.shutdown(wait=True)
                            _prefetch_exec.shutdown(wait=True)
                        except BaseException as exc:
                            _producer_error = exc
                        finally:
                            _extraction_queue.put(_SENTINEL)

                    _producer_thread = _threading.Thread(target=_extraction_producer, daemon=True)
                    _producer_thread.start()
                    logger.info("Queue-based extraction pipeline started (producer thread)")

                    # Consumer loop: pull from queue -> GPU -> finalize
                    while True:
                        item = _extraction_queue.get()
                        if item is _SENTINEL:
                            break
                        aln_batch, chunk_list, n_rids, chunk_junction_lookup = item
                        _t_mb_start = _time.perf_counter()

                        logger.info(
                            f"Mega-batch: {len(aln_batch)} alignments, {n_rids} for Rust extraction"
                        )

                        if chunk_list:
                            _consume_rust_chunks(iter(chunk_list), chunk_junction_lookup)
                        _t_consume = _time.perf_counter()

                        _finalize_mega_batch(aln_batch)
                        _t_finalize = _time.perf_counter()

                        logger.debug(
                            f"  Timing: consume+gpu={_t_consume - _t_mb_start:.2f}s "
                            f"finalize={_t_finalize - _t_consume:.2f}s"
                        )
                        progress.update(
                            task,
                            advance=0,
                            description=(
                                f"[cyan]Processed {total_reads} reads "
                                f"({total_predictions} predictions)..."
                            ),
                        )

                    _producer_thread.join()
                    if _producer_error is not None:
                        raise RuntimeError("Extraction producer thread failed") from _producer_error

                else:
                    # ---- Non-prefetch fallback paths ----
                    for aln_batch in iter_bam_batches(
                        bam_path,
                        batch_size=read_batch_size,
                        min_mapq=min_mapq,
                        stats=bam_drops,
                        include_reverse=include_reverse,
                    ):
                        if _use_rust_extraction:
                            # ---- Rust monolithic hot path (no prefetch) ----
                            _t_mb_start = _time.perf_counter()
                            rs_meta = _collect_bam_metadata(aln_batch)
                            _t_meta = _time.perf_counter()
                            rs_read_ids = rs_meta[0]

                            logger.info(
                                f"Mega-batch: {len(aln_batch)} alignments, "
                                f"{len(rs_read_ids)} for Rust extraction"
                            )

                            if rs_read_ids:
                                assert _rs_extract_inference_chunks is not None
                                chunks, n_att, n_fail = _rs_extract_inference_chunks(
                                    str(pod5_path),
                                    read_ids=rs_read_ids,
                                    sequences=rs_meta[1],
                                    mv_strides=rs_meta[2],
                                    mv_arrays=rs_meta[3],
                                    num_samples_list=rs_meta[4],
                                    trim_offsets=rs_meta[5],
                                    motif_positions=rs_meta[6],
                                    cigar_tuples=(rs_meta[7] if anchor == "reference" else None),
                                    reference_sequences=(
                                        rs_meta[8] if anchor == "reference" else None
                                    ),
                                    **_rs_kwargs,
                                )
                                refine_tally.add(n_att, n_fail)
                                _consume_rust_chunks(chunks, junction_lookup_from_rs_meta(rs_meta))
                            _t_extract = _time.perf_counter()
                            logger.debug(
                                f"  Timing: metadata={_t_meta - _t_mb_start:.2f}s "
                                f"extract+gpu={_t_extract - _t_meta:.2f}s"
                            )
                        else:
                            # ---- Python extraction path ----
                            batch_read_ids = [
                                aln.query_name
                                for aln in aln_batch
                                if aln.query_name is not None and aln.query_sequence is not None
                            ]
                            if batch_read_ids:
                                assert pod5_reader is not None  # Python extraction path
                                pod5_reader.preload(batch_read_ids)

                            logger.info(
                                f"Mega-batch: {len(aln_batch)} alignments, "
                                f"{len(batch_read_ids)} preloaded from POD5"
                            )

                            # Parallel extraction -> GPU batching
                            for chunks in _extract_pool.map(_extract_one_read, aln_batch):
                                for sig, seq_arr, feat, meta in chunks:
                                    if not _shape_validated:
                                        validate_inference_shapes(sig, feat, config)
                                        _shape_validated = True

                                    accumulator.add(sig, seq_arr, feat, meta)

                        _finalize_mega_batch(aln_batch)

                        progress.update(
                            task,
                            advance=0,
                            description=(
                                f"[cyan]Processed {total_reads} reads "
                                f"({total_predictions} predictions)..."
                            ),
                        )

        _t_total = _time.perf_counter() - _t_total_start
        logger.info(
            f"Inference wall time: {_t_total:.1f}s "
            f"({total_reads} reads, {total_predictions} predictions, "
            f"{total_reads / _t_total:.0f} reads/s)"
        )

        # wait=True, not False. Every one of these pools is already drained here
        # (`gpu_runner.drain()` and `_wait_for_bam_write` above), so waiting
        # costs nothing -- but `wait=False` leaves worker threads alive past
        # the return, and the parallel path below forks an `mp.Pool`. A fork
        # inherits the memory of a process with running threads, including any
        # lock those threads hold, but not the threads themselves, so nothing
        # ever releases it: calling `run_inference` with `num_workers=0` and
        # then with `num_workers>0` in one process hung forever, with no error.
        _extract_pool.shutdown(wait=True)
        gpu_runner.shutdown()
        _wait_for_bam_write()  # Ensure final BAM write completes before close
        _bam_write_executor.shutdown(wait=True)

    if tsv_writer is not None:
        tsv_writer.close()
    if bam_out is not None:
        bam_out.close()
        if mod_tags is not None:
            mod_tags.log_summary()

    logger.info("Inference complete!")
    logger.info(f"Reads processed: {total_reads}")
    if bam_drops.total_dropped:
        logger.info(
            f"{bam_drops.summary()}. Dropped records are not passed through to the "
            f"output BAM; only reads that were predicted on are written."
        )
    _raise_if_strand_excluded_everything(bam_drops, total_reads)
    _tally = reference_tally()
    if _tally:
        logger.info(f"Reference sources: {_tally}")
    raise_if_no_reference_resolved(_tally, anchor=anchor)
    refine_tally.report(refine_backend)
    logger.info(f"Total predictions: {total_predictions}")
    if total_reads > 0 and total_predictions == 0:
        # One loud line, not only the per-read ones (issue #456). Zero is
        # legitimate when no read carries the motif, so this warns, not raises.
        logger.warning(
            f"Processed {total_reads} reads but wrote 0 predictions. Check the motif, "
            f"--anchor/--reference-fasta, and the per-read warnings above."
        )
    logger.info(f"Output written to: {output_path}")

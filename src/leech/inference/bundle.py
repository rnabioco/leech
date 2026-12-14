"""Bundle inference: run_bundle_inference."""

import logging
import math
import multiprocessing as mp
from functools import partial
from pathlib import Path

import numpy as np
import pysam
import torch
from rich.progress import Progress

from leech._rust_accel import python_backend_if_requested
from leech.configs import ChunkConfig, InferenceConfig, MotifConfig, SignalConfig
from leech.constants import BELOW_THRESHOLD_LABEL
from leech.features import extract_move_table
from leech.inference.aggregation import (
    aggregate_one_vs_all,
    aggregate_pairwise,
    aggregate_pairwise_tournament,
    aggregate_pairwise_weighted,
    resolve_pair_labels,
)
from leech.inference.helpers import (
    BatchAccumulator,
    GpuBatchRunner,
    InferenceSpec,
    ModTagWriter,
    RefineTally,
    _passes_thresholds,
    _write_multisite_tags,
    _write_prediction_tags,
    build_rust_extraction_kwargs,
    cap_rayon_threads_for_slurm,
    check_rust_extraction_available,
    chunks_for_read,
    collect_bam_metadata_for_rust,
    load_inference_dwell_template,
    predict_refinement_requested,
    prepare_inference_features,
    validate_inference_shapes,
)
from leech.io.bam_reader import (
    BamFilterStats,
    ReadInfo,
    count_bam_reads,
    iter_bam_batches,
    raise_if_strand_excluded_everything,
)
from leech.io.motif_search import get_motif_searcher
from leech.io.orientation import orient_alignment, output_bam_header, predict_motif_mode
from leech.io.pod5_reader import POD5Reader
from leech.io.reference import (
    raise_if_no_reference_resolved,
    reference_tally,
    reset_reference_tally,
    resolve_alignment_reference,
)
from leech.model_export import deserialize_exported_model, deserialize_traced_model
from leech.model_loading import _instantiate_model, strip_compile_prefix
from leech.models.inference_wrapper import ModelInferenceWrapper, TracedModelWrapper
from leech.preparation.reader import build_leech_read

logger = logging.getLogger("leech.inference")


def _write_bundle_mega_batch(
    aln_batch: list[pysam.AlignedSegment],
    read_probs: dict[str, dict[int, np.ndarray]],
    pairs: list,
    pair_to_idx: dict,
    aggregate_fn,
    pair_names_str: str,
    bam_out: pysam.AlignmentFile,
    raw: bool,
    min_confidence: int,
    min_margin: int,
    positions_per_read: int | None = None,
    *,
    mod_tags: ModTagWriter | None = None,
) -> int:
    """Aggregate per-site probabilities and write one mega-batch of alignments.

    ``read_probs[read_id][base_idx]`` is one motif site's ``(n_pairs,)``
    probability vector. The scalar tags describe the first (lowest-position)
    site; a read with more than one site additionally carries the per-site
    array tags (issue #141). ``positions_per_read`` keeps only that many
    lowest-position sites (``None`` = all); applying it here, not at
    extraction, is what makes it deterministic on the unordered worker pool.

    Every alignment is written, tagged or not; the return value is how many
    carried a prediction. All three extraction paths below shared a verbatim
    copy of this loop.

    ``mod_tags`` (a bundle whose members declare one modification, see
    :func:`bundle_mod_tags`) adds standard ``MM``/``ML``/``MN`` for the same
    sites, each scored as the mean of the members' positive-class
    probabilities -- the one member's own probability in a single-model bundle.
    """
    n_written = 0
    for aln in aln_batch:
        site_probs = read_probs.get(aln.query_name)
        if not site_probs:
            bam_out.write(aln)
            continue

        sites = sorted(site_probs)
        if positions_per_read is not None:
            sites = sites[:positions_per_read]

        labels: list[str] = []
        confs: list[float] = []
        for i, base_idx in enumerate(sites):
            prob_vec = site_probs[base_idx]
            probs = [float(prob_vec[pair_to_idx[pair]]) for pair in pairs]
            predicted_aa, confidence, _ = aggregate_fn(pairs, probs)
            labels.append(
                predicted_aa
                if _passes_thresholds(confidence, probs, min_confidence, min_margin)
                else BELOW_THRESHOLD_LABEL
            )
            confs.append(confidence)
            if i == 0:
                _write_prediction_tags(
                    aln,
                    predicted_aa,
                    confidence,
                    pair_names_str,
                    probs,
                    raw,
                    min_confidence,
                    min_margin,
                )
        if len(sites) > 1:
            _write_multisite_tags(aln, sites, labels, confs, raw)
        if mod_tags is not None:
            mod_tags.write(aln, [(int(b), float(np.mean(site_probs[b]))) for b in sites])
        bam_out.write(aln)
        n_written += 1
    return n_written


def bundle_mod_tags(
    spec: InferenceSpec, pairs: list[str], pair_labels: dict | None
) -> ModTagWriter | None:
    """An ``MM``/``ML`` writer for a bundle whose members declare a modification.

    ``None`` when nothing is declared: the bundle writes ``aa``/``ac``/``pp``
    only, as before. ``leech model bundle`` refuses members that disagree on
    the declaration, so the bundle config's one is every member's.

    A declaration says what a binary model's *positive class* is, so it can
    become one probability per site only when every member is the same binary
    task -- one ``(negative, positive)`` class pair, e.g. a single-model bundle
    or replicate members, whose positive-class probabilities are averaged. A
    bundle of different class pairs (a pairwise or one-vs-all vote over 3+
    classes) has no single modification probability to write, and is refused
    rather than written with a number that is not one; ``--pair`` scores one
    member, with its declaration, through the single-model path.
    """
    mod_tags = ModTagWriter.for_spec(spec)
    if mod_tags is None:
        return None
    label_pairs = sorted({resolve_pair_labels(p, pair_labels) for p in pairs})
    if len(label_pairs) != 1:
        raise ValueError(
            f"This bundle declares the modification {mod_tags.mod_base}+{mod_tags.mod_code}, "
            f"but its {len(pairs)} members are {len(label_pairs)} different binary tasks "
            f"({', '.join(f'{n} vs {p}' for n, p in label_pairs)}): their vote is a class, "
            f"not one modification probability per site, so MM/ML cannot be written. "
            f"Score one member with --pair, or bundle members of one task."
        )
    return mod_tags


class BundleScorer:
    """Runs every model in a bundle over one batch of chunks.

    Replaces the ``_run_bundle_batch`` closure that all three of
    ``run_bundle_inference``'s extraction paths (Rust, parallel, serial) used
    to share: same vmap-vs-sequential-wrappers branch, same Platt scaling.
    Wrapping it as a scorer object rather than a closure is what lets it be
    handed to :class:`~leech.inference.helpers.GpuBatchRunner` the same way
    the single-model path's ``_run_batch`` is (issue #268).
    """

    def __init__(
        self,
        *,
        pairs: list[str],
        pair_to_idx: dict[str, int],
        n_pairs: int,
        needs_features: bool,
        device: str,
        is_vmap: bool,
        wrappers: dict | None = None,
        platt_params: dict[str, tuple[float, float]] | None = None,
        vmapped_forward=None,
        vmap_stacked_params: dict | None = None,
        vmap_stacked_buffers: dict | None = None,
        vmap_platt_a=None,
        vmap_platt_b=None,
    ):
        self.pairs = pairs
        self.pair_to_idx = pair_to_idx
        self.n_pairs = n_pairs
        self.needs_features = needs_features
        self.device = device
        self.is_vmap = is_vmap
        self.wrappers = wrappers or {}
        self.platt_params = platt_params or {}
        self.vmapped_forward = vmapped_forward
        self.vmap_stacked_params = vmap_stacked_params
        self.vmap_stacked_buffers = vmap_stacked_buffers
        self.vmap_platt_a = vmap_platt_a
        self.vmap_platt_b = vmap_platt_b
        self.n_batches_done = 0

    def score(self, sigs: list, seqs: list, feats: list, rids: list, *, read_probs: dict) -> None:
        """Score one batch, writing each site's ``(n_pairs,)`` probability
        vector into ``read_probs[read_id][base_idx]``; ``rids`` carries
        ``(read_id, base_idx)`` pairs (issue #141). Matches :class:`GpuBatchRunner`'s
        ``score_fn(signals, sequences, features, meta)`` shape via
        ``functools.partial(scorer.score, read_probs=read_probs)``."""
        sig_t = torch.stack(sigs).to(self.device)
        seq_t = torch.stack(seqs).to(self.device)
        feat_t = None
        if self.needs_features:
            valid_feats = [f for f in feats if f is not None]
            if valid_feats:
                feat_t = torch.stack(valid_feats).to(self.device)

        with torch.inference_mode():
            if self.is_vmap and self.vmapped_forward is not None:
                if self.needs_features:
                    all_logits = self.vmapped_forward(
                        self.vmap_stacked_params, self.vmap_stacked_buffers, sig_t, seq_t, feat_t
                    )
                else:
                    all_logits = self.vmapped_forward(
                        self.vmap_stacked_params, self.vmap_stacked_buffers, sig_t, seq_t, None
                    )
                all_logits = (
                    self.vmap_platt_a[:, None, None] * all_logits + self.vmap_platt_b[:, None, None]  # ty: ignore[not-subscriptable]  # vmap buffers are set whenever use_vmap is true
                )
                all_p = torch.sigmoid(all_logits).squeeze(-1).cpu().numpy()
            else:
                all_p = np.empty((self.n_pairs, len(sigs)), dtype=np.float32)
                for pair in self.pairs:
                    batch_dict: dict[str, torch.Tensor] = {"signal": sig_t, "sequence": seq_t}
                    if feat_t is not None:
                        batch_dict["features"] = feat_t
                    logits = self.wrappers[pair].forward_batch(batch_dict, self.device)
                    pp = self.platt_params.get(pair)
                    if pp is not None:
                        a, b = pp
                        logits = a * logits + b
                    all_p[self.pair_to_idx[pair]] = torch.sigmoid(logits).cpu().numpy().flatten()

        for i, (rid, base_idx) in enumerate(rids):
            read_probs.setdefault(rid, {})[int(base_idx)] = all_p[:, i]

        self.n_batches_done += 1


@python_backend_if_requested
def run_bundle_inference(
    bundle_path: Path,
    pod5_path: Path,
    bam_path: Path,
    output_path: Path,
    device: str = "cuda",
    min_mapq: int = 10,
    motif: str | None = None,
    motif_offset: int = 0,
    base_justify: str = "center",
    reverse_signal: bool = True,
    raw: bool = False,
    min_confidence: int = 0,
    min_margin: int = 0,
    aggregation: str = "naive",
    anchor: str = "reference",
    reference_fasta: Path | None = None,
    batch_size: int = 512,
    num_workers: int = 0,
    read_batch_size: int = 10_000,
    backend: str = "auto",
    parameter_sources: dict[str, bool] | None = None,
    positions_per_read: int | None = None,
    kmer_table: Path | None = None,
) -> None:
    """
    Run all models from a bundle on each read, aggregate to a single AA prediction.

    Writes output BAM with tags (compact by default, float with --raw):
    - aa:Z:Gly -- predicted amino acid (or "unc" if below threshold)
    - ac:C:238 (compact) or ac:f:0.93 (raw) -- confidence score
    - pn:Z:Ala_Gly,... -- pair names (omitted for uncharged unless --raw)
    - pp:B:B,... (compact) or pp:B:f,... (raw) -- probabilities

    Args:
        bundle_path: Path to bundle .pt file
        pod5_path: Path to POD5 file with raw signal
        bam_path: Path to input BAM file with alignments
        output_path: Path to output BAM file with predictions
        device: Device for inference
        min_mapq: Minimum mapping quality
        motif: Optional motif to filter predictions
        motif_offset: Offset within motif for prediction
        base_justify: Signal justification within focus base
        reverse_signal: Whether to reverse signal for RNA
        raw: If True, also write per-pair probabilities (pn/pp tags)
        anchor: "basecall" or "reference" for reference-anchored mode
        reference_fasta: Path to reference FASTA (for reference-anchored mode)
        positions_per_read: Cap on motif sites scored per read, lowest position
            first; ``None`` (default) scores every site. The scalar tags always
            describe the first site; reads with several carry ``sp``/``sa``/``sc``
            arrays (issue #141).
    """
    logger.info(f"Extraction backend: {backend}")

    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    metadata = bundle["metadata"]
    config = bundle["config"]
    pairs = metadata["pairs"]
    comparison_type = metadata["comparison_type"]
    is_torchscript = metadata.get("torchscript", False)

    # The deployment contract (issue #514 S14): the stored block must agree
    # with the bundle's own config, and the model's molecule and sample rate
    # with this POD5's run info. A bundle predating S14 is legacy, unverified.
    from leech.deployment import check_deployment_against_data, check_recorded_preprocessing

    check_recorded_preprocessing(metadata.get("preprocessing"), config, source=str(bundle_path))
    check_deployment_against_data(config, pod5_path)

    model_type = config.get("model_name", metadata.get("architecture", ""))
    spec = InferenceSpec.from_config(
        config,
        model_type=model_type,
        motif=motif,
        motif_offset=motif_offset,
        base_justify=base_justify,
        anchor=anchor,
        reference_fasta=reference_fasta,
        reverse_signal=reverse_signal,
        default_refine_scale_iters=2,
        parameter_sources=parameter_sources,
        strict_model_type=True,
        model_dwell_margin=lambda: getattr(_instantiate_model(config), "dwell_margin", 0),
        # The bundle's own directory -- the closest analogue to a checkpoint
        # directory a single .pt file has -- for resolving a non-embedded
        # dwell_template_table (issue #369). Bundles built after this fix
        # embed the table as bytes instead and never need this fallback.
        base_dir=bundle_path.parent,
    )
    # Strand policy is the model's (issue #514 S8b): a "both" model sees
    # reverse-strand alignments, oriented into read order on every extraction
    # path; a "forward" one (and every checkpoint predating S8) never does.
    include_reverse = spec.strand_policy == "both"
    logger.info(f"Strand policy (from the model): {spec.strand_policy}")
    # Standard MM/ML when the members declare one modification and are one
    # binary task (#514 S13/D10); aa/ac/pp are written either way.
    mod_tags = bundle_mod_tags(spec, pairs, metadata.get("pair_labels"))
    if mod_tags is not None:
        logger.info(
            f"Writing MM/ML for {mod_tags.mod_base}+{mod_tags.mod_code} "
            f"(declared by the bundle's {len(pairs)} member(s))"
        )
    signal_len = spec.signal_len
    kmer_len = spec.kmer_len
    dwell_offset = spec.dwell_offset
    seq_encoding = spec.seq_encoding
    signal_kmer_context = spec.signal_kmer_context
    motif = spec.motif
    motif_offset = spec.motif_offset
    base_justify = spec.base_justify
    anchor = spec.anchor
    reference_fasta = spec.reference_fasta
    # The bundle's own orientation, not the CLI default (#514 S2).
    reverse_signal = spec.reverse_signal
    signal_context = spec.signal_context
    kmer_context = spec.kmer_context
    wide_features = spec.wide_features
    _feature_start = spec.feature_start
    _feature_end = spec.feature_end

    logger.info(f"Motif from bundle config: {motif} (offset={motif_offset})")
    logger.info(f"base_justify: {base_justify}")
    logger.info(f"anchor: {anchor}")
    if reference_fasta is not None:
        logger.info(f"reference_fasta: {reference_fasta}")
    logger.info(
        f"Bundle: {metadata['architecture']}, {len(pairs)} models, v{metadata['bundle_version']}"
        f"{' (TorchScript)' if is_torchscript else ''}"
    )
    logger.info(f"Signal context: {signal_context}, kmer_len: {kmer_len}")
    logger.info(f"seq_encoding: {seq_encoding}, base_justify: {base_justify}")
    _fs = _feature_start if _feature_start is not None else -kmer_context
    _fe = _feature_end if _feature_end is not None else kmer_context
    logger.info(f"dwell_offset: {dwell_offset}, feature window: [{_fs}, {_fe}]")
    if _feature_start is not None or _feature_end is not None:
        logger.info(f"Feature window: [{_fs}, {_fe}] relative to focus (width={_fe - _fs + 1})")

    # Select aggregation function
    if comparison_type == "pairwise":
        _pairwise_agg = {
            "naive": aggregate_pairwise,
            "weighted": aggregate_pairwise_weighted,
            "tournament": aggregate_pairwise_tournament,
        }
        if aggregation not in _pairwise_agg:
            raise ValueError(
                f"Unknown aggregation '{aggregation}'. "
                f"Available for pairwise: {list(_pairwise_agg.keys())}"
            )
        aggregate_fn = _pairwise_agg[aggregation]
        logger.info(f"Pairwise aggregation method: {aggregation}")
    else:
        aggregate_fn = aggregate_one_vs_all

    # Bind the bundle's recorded class names so aggregation never has to recover
    # them by splitting pair strings. Absent on bundles built before this was
    # stored; resolve_pair_labels() warns and falls back in that case.
    aggregate_fn = partial(aggregate_fn, pair_labels=metadata.get("pair_labels"))

    # Load all models (skip for vmap bundles -- stacked params loaded in vmap setup)
    wrappers: dict[str, ModelInferenceWrapper | TracedModelWrapper] = {}
    format_version = metadata.get("format_version", 1)
    platt_params: dict[str, tuple[float, float]] = {}

    if format_version == 4:
        # vmap bundle: params are pre-stacked, Platt scaling is pre-vectorized
        logger.info("vmap bundle (format_version=4): using vectorized inference")
    elif is_torchscript and format_version >= 3:
        # torch.export format (format_version 3+)
        requires_features = metadata.get("requires_features", False)
        for pair in pairs:
            model = deserialize_exported_model(
                bundle["models"][pair]["exported_bytes"], device=device
            )
            wrappers[pair] = TracedModelWrapper(model, requires_features=requires_features)
    elif is_torchscript:
        # Legacy TorchScript format (format_version 2)
        requires_features = metadata.get("requires_features", False)
        for pair in pairs:
            traced = deserialize_traced_model(bundle["models"][pair]["traced_bytes"], device=device)
            wrappers[pair] = TracedModelWrapper(traced, requires_features=requires_features)
    else:
        for pair in pairs:
            m = _instantiate_model(config)
            state_dict = bundle["models"][pair]["state_dict"]
            # Strip _orig_mod. prefix from torch.compile'd state dicts
            state_dict = strip_compile_prefix(state_dict)
            from leech.model_loading import _migrate_state_dict_keys

            state_dict = _migrate_state_dict_keys(state_dict)
            m.load_state_dict(state_dict)
            m = m.to(device)
            m.eval()
            wrappers[pair] = ModelInferenceWrapper(m, model_type)

    # Load per-model Platt scaling params (for post-hoc calibration, non-vmap bundles)
    if format_version != 4 and "models" in bundle:
        for pair in pairs:
            a = bundle["models"][pair].get("platt_a")
            b = bundle["models"][pair].get("platt_b")
            if a is not None and b is not None:
                platt_params[pair] = (a, b)
        if platt_params:
            logger.info(f"Platt scaling enabled for {len(platt_params)}/{len(pairs)} models")

    pair_names_str = ",".join(pairs)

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

    # Open BAM for header only
    bam_in = pysam.AlignmentFile(str(bam_path), "rb")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bam_out = pysam.AlignmentFile(
        str(output_path), "wb", header=output_bam_header(bam_in, spec.strand_policy)
    )
    bam_in.close()

    # Determine feature requirements (needs_features for vmap detection too)
    if format_version == 4:
        needs_features = metadata.get("requires_features", False)
    else:
        first_wrapper = next(iter(wrappers.values()))
        needs_features = first_wrapper.requires_features
    bundle_signal_in_channels = spec.signal_in_channels
    bundle_compute_features = needs_features or bundle_signal_in_channels > 1

    # Signal map refinement for bundle models (needed for kmer residual signal channel)
    bundle_refine = spec.refine_signal_map
    bundle_refiner = None
    if bundle_refine:
        from leech.inference.helpers import resolve_inference_kmer_table
        from leech.signal_refine import SigMapRefiner

        kmer_table_path = resolve_inference_kmer_table(spec.kmer_table_sha256, kmer_table)
        bundle_refiner = SigMapRefiner.from_table(
            kmer_table_path,
            half_bandwidth=spec.refine_half_bandwidth,
            scale_iters=spec.refine_scale_iters,
            center_idx=spec.refine_kmer_center_idx,
        )
        logger.info(
            f"Signal map refinement enabled for bundle "
            f"(signal_in_channels={bundle_signal_in_channels})"
        )

    # Load per-AA dwell templates if the bundle was trained with them. The
    # model expects `base_features + N_AA` channels, so inference must apply
    # the same template-append that the training dataset did. This is
    # label-independent (computes dwell/expected for all AAs), so it works
    # verbatim at inference time.
    #
    # Embedded at bundle time (issue #369) takes priority: a bundle is a
    # single .pt file with no directory of its own, so `create_bundle`/etc.
    # embed the source checkpoint's table as bytes rather than depending on
    # that checkpoint directory still existing at inference time. Only a
    # bundle built before this fix (or one whose source checkpoint had no
    # table) falls back to `spec.dwell_template_table`, which
    # `InferenceSpec.from_config` already tried to resolve against the
    # bundle's own directory (`base_dir=bundle_path.parent` above).
    dwell_template = load_inference_dwell_template(
        spec, bundle_path.parent, embedded_bytes=bundle.get("dwell_template_table_bytes")
    )
    dwell_templates_arr: np.ndarray | None = (
        dwell_template.templates if dwell_template is not None else None
    )
    dwell_template_min_pos: int = dwell_template.min_pos if dwell_template is not None else 0
    dwell_row: int | None = dwell_template.dwell_row if dwell_template is not None else None

    # -- Setup vmap forward for format_version 4, else use sequential wrappers --
    is_vmap = format_version == 4
    vmapped_forward = None
    vmap_stacked_params = None
    vmap_stacked_buffers = None
    vmap_platt_a = None
    vmap_platt_b = None
    vmap_base_model = None

    if is_vmap:
        vmap_stacked_params = {k: v.to(device) for k, v in bundle["stacked_params"].items()}
        vmap_stacked_buffers = {k: v.to(device) for k, v in bundle["stacked_buffers"].items()}
        vmap_platt_a = bundle["platt_a"].to(device)  # (n_models,)
        vmap_platt_b = bundle["platt_b"].to(device)  # (n_models,)

        vmap_base_model = _instantiate_model(config).to(device).eval()

        def _single_forward(params, buffers, signal, sequence, features):
            if needs_features:
                return torch.func.functional_call(
                    vmap_base_model, (params, buffers), (signal, sequence, features)
                )
            else:
                return torch.func.functional_call(
                    vmap_base_model, (params, buffers), (signal, sequence)
                )

        vmapped_forward = torch.vmap(_single_forward, in_dims=(0, 0, None, None, None))
        logger.info("vmap vectorized forward initialized")

    # -- Streaming mega-batch inference --
    pair_to_idx = {pair: i for i, pair in enumerate(pairs)}
    n_pairs = len(pairs)

    read_probs: dict[str, dict[int, np.ndarray]] = {}  # read_id -> base_idx -> (n_pairs,)
    _shape_validated = False
    n_chunks = 0

    scorer = BundleScorer(
        pairs=pairs,
        pair_to_idx=pair_to_idx,
        n_pairs=n_pairs,
        needs_features=needs_features,
        device=device,
        is_vmap=is_vmap,
        wrappers=wrappers,
        platt_params=platt_params,
        vmapped_forward=vmapped_forward,
        vmap_stacked_params=vmap_stacked_params,
        vmap_stacked_buffers=vmap_stacked_buffers,
        vmap_platt_a=vmap_platt_a,
        vmap_platt_b=vmap_platt_b,
    )
    # Double-buffered, single-worker GPU submission (PR #253's pattern,
    # extended here to bundle predict -- issue #268). All three extraction
    # paths below (Rust, parallel, serial) share this one accumulator and
    # runner; each must `gpu_runner.drain()` before reading `read_probs`,
    # since a flush only guarantees the batch was *submitted*, not scored.
    gpu_runner = GpuBatchRunner(partial(scorer.score, read_probs=read_probs))
    accumulator = BatchAccumulator(batch_size, gpu_runner.submit)

    n_reads = 0
    n_predicted = 0
    bam_drops = BamFilterStats()
    reset_reference_tally()
    # Refinement outcome over the reads scored (issue #514 S10), reported once
    # at the end by whichever extraction path ran.
    refine_tally = RefineTally(predict_refinement_requested(bundle_refine, bundle_refiner))

    bundle_signal_config = SignalConfig(
        reverse_signal=reverse_signal,
        anchor=anchor,
        norm_method=config.get("signal_norm", "median_mad"),
        pa_mean=config.get("pa_mean"),
        pa_stdev=config.get("pa_stdev"),
        compute_features=bundle_compute_features,
        refine_signal_map=bundle_refine,
        signal_refiner=bundle_refiner,
        feature_channels=spec.feature_channels,
    )
    bundle_chunk_config = ChunkConfig(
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

    logger.info(f"Streaming bundle inference with read_batch_size={read_batch_size}")

    n_total_reads = count_bam_reads(bam_path)
    n_total_mega_batches = math.ceil(n_total_reads / read_batch_size) if n_total_reads > 0 else 0
    logger.info(
        f"BAM contains ~{n_total_reads} mapped reads -> ~{n_total_mega_batches} mega-batches "
        f"of {read_batch_size}"
    )
    mega_batch_idx = 0

    # ---- Rust monolithic extraction setup ----
    #
    # The fast path lives in leech_core (escapepod-rs + rust chunk extractor).
    # All three helpers (availability check, rayon thread cap, kwargs builder)
    # are shared with run_inference in single.py via helpers.py.
    assert motif is not None  # type narrowing for helpers below
    (
        _use_rust_extraction,
        _rs_extract_inference_chunks,
        _rs_preload_pod5_signals,
        _rs_extract_chunks_from_preloaded,
    ) = check_rust_extraction_available(
        backend,
        bundle_signal_config.norm_method,
        bundle_chunk_config.recover_softclip_signal,
        signal_context_bases=spec.signal_context_bases,
        mask_seq_side=bundle_chunk_config.mask_seq_side,
    )
    if _use_rust_extraction:
        logger.info("Using Rust monolithic extraction (escapepod-rs + leech_core)")
        cap_rayon_threads_for_slurm()
    elif backend == "python":
        logger.info("Using Python extraction path (forced via --backend python)")
    else:
        logger.info("Using Python extraction path (leech_core unavailable)")

    _rs_kwargs: dict | None = None
    if _use_rust_extraction:
        _rs_kwargs = build_rust_extraction_kwargs(
            signal_context=signal_context,
            kmer_context=kmer_context,
            signal_len=signal_len,
            compute_features=bundle_compute_features,
            reverse_signal=reverse_signal,
            feature_start=_feature_start,
            feature_end=_feature_end,
            anchor=anchor,
            seq_encoding=seq_encoding,
            signal_kmer_context=signal_kmer_context,
            refine_signal_map=bundle_refine,
            signal_refiner=bundle_refiner,
            refine_half_bandwidth=spec.refine_half_bandwidth,
            refine_scale_iters=spec.refine_scale_iters,
            signal_in_channels=bundle_signal_in_channels,
            base_justify=base_justify,
            signal_context_bases=spec.signal_context_bases,
            feature_channels=spec.feature_channels,
        )

    # Build InferenceConfig for parallel workers (reused across mega-batches).
    # Only constructed when num_workers > 0 — the serial path uses its own
    # local SignalConfig/ChunkConfig.
    inf_config: InferenceConfig | None = None
    if num_workers > 0 and not _use_rust_extraction:
        inf_config = InferenceConfig(
            pod5_path=pod5_path,
            signal=SignalConfig(
                reverse_signal=reverse_signal,
                anchor=anchor,
                norm_method=config.get("signal_norm", "median_mad"),
                pa_mean=config.get("pa_mean"),
                pa_stdev=config.get("pa_stdev"),
                refine_signal_map=bundle_refine,
                signal_refiner=bundle_refiner,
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
            requires_features=needs_features,
            signal_in_channels=bundle_signal_in_channels,
            strand_policy=spec.strand_policy,
            reference_fasta=lazy_reference_fasta,
        )

    with Progress() as progress:
        task = progress.add_task("[cyan]Processing reads...", total=None)

        if _use_rust_extraction:
            # ---- Rust monolithic hot path ----
            #
            # Mirrors run_inference's rust sequential path (single.py:1375-1413):
            # main thread collects pysam metadata for a mega-batch, rust
            # consumes the metadata + POD5 path and returns extracted chunks,
            # main thread batches them into torch tensors and runs the existing
            # multi-model batch accumulator.
            assert _rs_extract_inference_chunks is not None
            assert _rs_kwargs is not None

            logger.info("Rust bundle inference: serial mega-batches")

            for aln_batch in iter_bam_batches(
                bam_path,
                batch_size=read_batch_size,
                min_mapq=min_mapq,
                stats=bam_drops,
                include_reverse=include_reverse,
            ):
                read_probs.clear()

                rs_meta = collect_bam_metadata_for_rust(
                    aln_batch,
                    motif=motif,
                    motif_offset=motif_offset,
                    motif_searcher=motif_searcher,
                    anchor=anchor,
                    reference_sequences=reference_sequences,
                    reference_fasta=lazy_reference_fasta,
                    max_positions_per_read=positions_per_read,
                )
                rs_read_ids = rs_meta[0]

                n_reads += len(aln_batch)

                logger.info(
                    f"Mega-batch: {len(aln_batch)} alignments, "
                    f"{len(rs_read_ids)} for Rust extraction"
                )

                if rs_read_ids:
                    chunks, n_att, n_fail = _rs_extract_inference_chunks(  # ty: ignore[not-callable]  # extension function is bound when HAS_RUST is true
                        str(pod5_path),
                        read_ids=rs_read_ids,
                        sequences=rs_meta[1],
                        mv_strides=rs_meta[2],
                        mv_arrays=rs_meta[3],
                        num_samples_list=rs_meta[4],
                        trim_offsets=rs_meta[5],
                        motif_positions=rs_meta[6],
                        cigar_tuples=(rs_meta[7] if anchor == "reference" else None),
                        reference_sequences=(rs_meta[8] if anchor == "reference" else None),
                        **_rs_kwargs,
                    )
                    refine_tally.add(n_att, n_fail)

                    # Consume rust chunks into batch buffers: one per motif
                    # site (capped by `positions_per_read` above), keyed by
                    # `(read_id, base_idx)`.
                    for sig, seq_arr, feat, read_id, base_idx in chunks:
                        if bundle_signal_in_channels > 1 and sig.ndim == 1:
                            sig = sig.reshape(bundle_signal_in_channels, -1)

                        # Rust hands back the full requested feature window,
                        # exactly as a Python chunk's `features` does, so it
                        # needs the same preparation: templates appended
                        # against the stored window, then narrowed to the
                        # model's k-mer window. This loop used to append but
                        # never narrow.
                        if needs_features and feat is not None:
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

                        n_chunks += 1
                        accumulator.add(
                            torch.from_numpy(sig),
                            torch.from_numpy(seq_arr),
                            torch.from_numpy(feat) if needs_features and feat is not None else None,
                            (read_id, int(base_idx)),
                        )

                # Flush remaining chunks for this mega-batch
                accumulator.flush()
                gpu_runner.drain()

                # -- Aggregate per-read and write BAM for this mega-batch --
                batch_preds = _write_bundle_mega_batch(
                    aln_batch,
                    read_probs,
                    pairs,
                    pair_to_idx,
                    aggregate_fn,
                    pair_names_str,
                    bam_out,
                    raw,
                    min_confidence,
                    min_margin,
                    positions_per_read,
                    mod_tags=mod_tags,
                )
                n_predicted += batch_preds

                mega_batch_idx += 1
                logger.info(
                    f"Mega-batch {mega_batch_idx}/{n_total_mega_batches} "
                    f"complete: wrote {batch_preds} predictions for "
                    f"{len(aln_batch)} reads"
                )

                progress.update(
                    task,
                    advance=0,
                    description=(
                        f"[cyan]Processed {n_chunks} chunks from "
                        f"{n_reads} reads ({scorer.n_batches_done} batches, "
                        f"{n_predicted} predicted)..."
                    ),
                )

            logger.info(f"Extracted and inferred {n_chunks} chunks from {n_reads} reads")
            logger.info(f"Predicted {n_predicted} reads")
            bam_out.close()
            gpu_runner.shutdown()
            if mod_tags is not None:
                mod_tags.log_summary()
            refine_tally.report("rust")

            logger.info(f"Bundle inference complete: {n_reads} reads, {len(pairs)} models")
            logger.info(f"Output written to: {output_path}")
            return

        if num_workers > 0:
            # ---- Parallel path: dispatch chunk extraction to mp.Pool workers ----
            #
            # Each worker opens its own escapepod Reader, extracts chunks for a
            # sub-batch of ReadInfo objects, and returns (read_id, base_idx, sig,
            # enc_seq, feat) tuples. The main process collects results,
            # batches them, and runs the multi-model GPU forward via the
            # shared batch accumulator. `positions_per_read` is applied when
            # writing, since results arrive unordered.
            from leech.inference.single import _inference_worker

            assert inf_config is not None  # constructed above
            logger.info(f"Parallel bundle inference with {num_workers} workers")

            # reads per worker sub-batch. 100 is too small — mp.Pool IPC
            # overhead dominates with many tiny sub-batches. Large sub-batches
            # amortize escapepod open + kmer table load + pickling cost across
            # many reads. Requires read_batch_size >= num_workers * this value
            # to actually saturate the worker pool within a mega-batch.
            _worker_chunk_size = 50000

            with mp.Pool(processes=num_workers) as pool:
                for aln_batch in iter_bam_batches(
                    bam_path,
                    batch_size=read_batch_size,
                    min_mapq=min_mapq,
                    stats=bam_drops,
                    include_reverse=include_reverse,
                ):
                    read_probs.clear()

                    # Build ReadInfo objects (lightweight, picklable) from this
                    # mega-batch. This is single-threaded but cheap.
                    read_infos: list[ReadInfo] = []
                    for aln in aln_batch:
                        try:
                            read_infos.append(ReadInfo(aln))
                        except Exception as e:
                            logger.warning(f"Skipping read {aln.query_name}: {e}")

                    logger.info(
                        f"Mega-batch: {len(aln_batch)} alignments, "
                        f"{len(read_infos)} ReadInfo objects "
                        f"-> {num_workers} workers"
                    )

                    n_reads += len(read_infos)

                    if not read_infos:
                        # Nothing to infer but still write the mega-batch through
                        for aln in aln_batch:
                            bam_out.write(aln)
                        mega_batch_idx += 1
                        continue

                    # Split into sub-batches and dispatch
                    worker_batches = [
                        read_infos[i : i + _worker_chunk_size]
                        for i in range(0, len(read_infos), _worker_chunk_size)
                    ]
                    worker_args = [(wb, inf_config, dwell_template) for wb in worker_batches]

                    for worker_results, n_att, n_fail in pool.imap_unordered(
                        _inference_worker, worker_args
                    ):
                        refine_tally.add(n_att, n_fail)
                        for (
                            read_id,
                            base_idx,
                            sig,
                            enc_seq,
                            feat,
                            _junction_indel,
                            _junction_mapped,
                        ) in worker_results:
                            # The template, if any, is already applied inside
                            # the worker -- before it narrowed the feature
                            # window to the model's k-mer width, the same
                            # order training used (issue #376).
                            if not _shape_validated:
                                validate_inference_shapes(sig, feat, config)
                                _shape_validated = True

                            n_chunks += 1
                            accumulator.add(
                                torch.from_numpy(sig),
                                torch.from_numpy(enc_seq),
                                torch.from_numpy(feat)
                                if needs_features and feat is not None
                                else None,
                                (read_id, int(base_idx)),
                            )

                    # Flush remaining chunks for this mega-batch
                    accumulator.flush()
                    gpu_runner.drain()

                    # -- Aggregate per-read and write BAM for this mega-batch --
                    batch_preds = _write_bundle_mega_batch(
                        aln_batch,
                        read_probs,
                        pairs,
                        pair_to_idx,
                        aggregate_fn,
                        pair_names_str,
                        bam_out,
                        raw,
                        min_confidence,
                        min_margin,
                        positions_per_read,
                        mod_tags=mod_tags,
                    )
                    n_predicted += batch_preds

                    mega_batch_idx += 1
                    logger.info(
                        f"Mega-batch {mega_batch_idx}/{n_total_mega_batches} "
                        f"complete: wrote {batch_preds} predictions for "
                        f"{len(aln_batch)} reads"
                    )

                    progress.update(
                        task,
                        advance=0,
                        description=(
                            f"[cyan]Processed {n_chunks} chunks from "
                            f"{n_reads} reads ({scorer.n_batches_done} batches, "
                            f"{n_predicted} predicted)..."
                        ),
                    )

            logger.info(f"Extracted and inferred {n_chunks} chunks from {n_reads} reads")
            logger.info(f"Predicted {n_predicted} reads")
            bam_out.close()
            gpu_runner.shutdown()
            if mod_tags is not None:
                mod_tags.log_summary()
            refine_tally.report("python")

            logger.info(f"Bundle inference complete: {n_reads} reads, {len(pairs)} models")
            logger.info(f"Output written to: {output_path}")
            return

        with POD5Reader(pod5_path) as pod5_reader:
            for aln_batch in iter_bam_batches(
                bam_path,
                batch_size=read_batch_size,
                min_mapq=min_mapq,
                stats=bam_drops,
                include_reverse=include_reverse,
            ):
                # Preload POD5 signals for this mega-batch
                batch_rids = [
                    aln.query_name
                    for aln in aln_batch
                    if aln.query_name is not None and aln.query_sequence is not None
                ]
                if batch_rids:
                    pod5_reader.preload(batch_rids)

                logger.info(
                    f"Mega-batch: {len(aln_batch)} alignments, "
                    f"{len(batch_rids)} preloaded from POD5"
                )

                read_probs.clear()

                for aln in aln_batch:
                    read_id = aln.query_name
                    read_seq = aln.query_sequence
                    if read_id is None or read_seq is None:
                        continue

                    try:
                        move_table = extract_move_table(aln)
                        raw_signal, pod5_metadata = pod5_reader.get_signal(read_id)

                        ref_seq = None
                        cigar_tuples = None
                        if bundle_signal_config.anchor == "reference":
                            ref_seq, _ref_source = resolve_alignment_reference(
                                aln, reference_sequences, lazy_reference_fasta
                            )
                            cigar_tuples = aln.cigartuples
                        # Read order for a reverse-strand alignment (#514 S8b).
                        read_seq, cigar_tuples, ref_seq, _ = orient_alignment(
                            read_seq, cigar_tuples, ref_seq, aln.is_reverse
                        )

                        leech_read = build_leech_read(
                            read_id=read_id,
                            sequence=read_seq,
                            raw_signal=raw_signal,
                            move_table=move_table,
                            signal_config=bundle_signal_config,
                            metadata={"alignment": aln},
                            reference_sequence=ref_seq,
                            cigar_tuples=cigar_tuples,
                            cal_offset=pod5_metadata.get("calibration_offset"),
                            cal_scale=pod5_metadata.get("calibration_scale"),
                        )
                    except Exception as e:
                        logger.warning(f"Skipping read {read_id}: {e}")
                        continue

                    n_reads += 1

                    # Find prediction position(s)
                    assert motif is not None, "motif must not be None at inference time"
                    aln_meta = leech_read.metadata.get("alignment")
                    positions = [
                        m.position + motif_offset
                        for m in motif_searcher.find_motif_positions(
                            leech_read.read_id, leech_read.sequence, aln_meta, motif
                        )
                    ]

                    if not positions:
                        continue
                    refine_tally.add_read(leech_read, len(positions))

                    # Every motif site up to `positions_per_read` (issue #141);
                    # see chunks_for_read's own note on why read construction
                    # and position-finding stay with the caller.
                    for sig, seq_arr, feat, base_idx in chunks_for_read(
                        leech_read,
                        sorted(positions)[:positions_per_read],
                        chunk_config=bundle_chunk_config,
                        signal_len=signal_len,
                        seq_encoding=seq_encoding,
                        signal_kmer_context=signal_kmer_context,
                        requires_features=needs_features,
                        kmer_len=kmer_len,
                        dwell_offset=dwell_offset,
                        wide_features=wide_features,
                        signal_in_channels=bundle_signal_in_channels,
                        dwell_templates=dwell_templates_arr,
                        template_min_pos=dwell_template_min_pos,
                        dwell_row=dwell_row,
                    ):
                        n_chunks += 1
                        signal_t = torch.from_numpy(sig)
                        seq_t = torch.from_numpy(seq_arr)
                        feat_t = torch.from_numpy(feat) if feat is not None else None

                        if not _shape_validated:
                            validate_inference_shapes(sig, feat, config)
                            _shape_validated = True

                        accumulator.add(
                            signal_t, seq_t, feat_t, (leech_read.read_id, int(base_idx))
                        )

                # Flush remaining chunks for this mega-batch
                accumulator.flush()
                gpu_runner.drain()

                # -- Aggregate per-read and write BAM for this mega-batch --
                batch_preds = _write_bundle_mega_batch(
                    aln_batch,
                    read_probs,
                    pairs,
                    pair_to_idx,
                    aggregate_fn,
                    pair_names_str,
                    bam_out,
                    raw,
                    min_confidence,
                    min_margin,
                    positions_per_read,
                    mod_tags=mod_tags,
                )
                n_predicted += batch_preds

                mega_batch_idx += 1
                logger.info(
                    f"Mega-batch {mega_batch_idx}/{n_total_mega_batches} complete: "
                    f"wrote {batch_preds} predictions for {len(aln_batch)} reads"
                )

                progress.update(
                    task,
                    advance=0,
                    description=(
                        f"[cyan]Processed {n_chunks} chunks from {n_reads} reads "
                        f"({scorer.n_batches_done} batches, {n_predicted} predicted)..."
                    ),
                )

    logger.info(f"Extracted and inferred {n_chunks} chunks from {n_reads} reads")
    logger.info(f"Predicted {n_predicted} reads")
    bam_out.close()
    gpu_runner.shutdown()
    if mod_tags is not None:
        mod_tags.log_summary()
    if bam_drops.total_dropped:
        logger.info(f"{bam_drops.summary()}.")
    raise_if_strand_excluded_everything(bam_drops, n_reads)
    _tally = reference_tally()
    if _tally:
        logger.info(f"Reference sources: {_tally}")
    raise_if_no_reference_resolved(_tally, anchor=anchor)
    refine_tally.report("python")

    logger.info(f"Bundle inference complete: {n_reads} reads, {len(pairs)} models")
    logger.info(f"Output written to: {output_path}")

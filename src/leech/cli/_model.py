"""The ``leech model`` command group."""

from pathlib import Path

import rich_click as click
from click.core import ParameterSource

from leech.cli._common import WorkflowGroup, _resolve_confound_token, cli
from leech.cli_options import (
    LazyChoice,
    get_model_choices,
    model_provenance,
    training_hyperparams,
    training_loop_options,
    validate_selection_metric,
)
from leech.constants import DEFAULT_DEVICE, DEFAULT_STANDARDIZE_FEATURES

# ============================================================================
# MODEL TRAINING COMMANDS
# ============================================================================


@cli.group(cls=WorkflowGroup)
def model():
    """Train and optimize models."""
    pass


model.command_order = (
    "train",
    "train-crf",
    "optimize",
    "benchmark",
    "calibrate",
    "bundle",
    "bundle-info",
    "export",
)


@model.command("train-crf")
@click.option(
    "--corpus",
    required=True,
    type=click.Path(path_type=Path),
    help="Corpus stem — reads <corpus>_X.npy and <corpus>_meta.npz",
)
@click.option(
    "--output-dir",
    "-o",
    type=click.Path(path_type=Path),
    help="Where to write model.pt and model.json (omit to train without saving)",
)
@click.option(
    "--config",
    "arch_config",
    type=click.Path(exists=True, path_type=Path),
    help="Architecture TOML [default: the packaged geometry]",
)
@click.option(
    "--epochs",
    default=32,
    show_default=True,
    type=int,
    help="32, not 16: a longer target is under-trained at 16 and measures ~1.2pp worse than it is",
)
@click.option("--batch-size", default=256, show_default=True, type=int)
@click.option("--lr", default=2e-3, show_default=True, type=float)
@click.option("--weight-decay", default=1e-5, show_default=True, type=float)
@click.option("--max-grad-norm", default=2.0, show_default=True, type=float)
@click.option(
    "--seed",
    default=0,
    show_default=True,
    type=int,
    help="Fixes the split, the weight init and the batch order together",
)
@click.option(
    "--gate/--no-gate",
    default=True,
    show_default=True,
    help="Apply the label-quality gate. --no-gate is a deliberate opt-out: "
    "on one panel, gating moved accuracy from 0.875 to 0.97",
)
@click.option("--min-score", default=66.0, show_default=True, type=float)
@click.option("--min-margin", default=5.0, show_default=True, type=float)
@click.option(
    "--min-coverage",
    default=0.9,
    show_default=True,
    type=float,
    help="Refuse to gate a corpus scored below this fraction — an unscored "
    "read cannot pass, so it is dropped silently",
)
@click.option(
    "--test-frac",
    default=0.1,
    show_default=True,
    type=float,
    help="Only used when the corpus carries no split, or with --resplit",
)
@click.option("--resplit", is_flag=True, help="Ignore the corpus's own split and seed a new one")
@click.option(
    "--holdout-batch",
    default=None,
    help="Train on every batch but this one and test on it (prefix match). The "
    "honest generalisation number when classes are crossed with batch",
)
@click.option("--chunk", default=None, type=int, help="Window samples [default: as extracted]")
@click.option("--target-len", default=None, type=int, help="Target nt [default: as extracted]")
@click.option(
    "--select-tol",
    default=0.25,
    show_default=True,
    type=float,
    help="Ship the best epoch instead of the last when the last is worse by "
    "more than this. A divergence detector, not a ranking",
)
@click.option(
    "--always-final", is_flag=True, help="Always ship the last epoch, disabling --select-tol"
)
@click.option(
    "--device", default="auto", show_default=True, type=click.Choice(["auto", "cuda", "cpu"])
)
def train_crf(corpus, output_dir, arch_config, **options):
    """Train a CTC-CRF sequence model on a prepared corpus.

    Unlike `model train`, which fits a classifier, this fits a model that emits a
    SEQUENCE: a CRF whose Viterbi traceback produces one base per move.

    \b
    The model cannot emit the first `state_len` bases of its target — they only
    fix the initial state — so a target of length L decodes to L - state_len
    bases at ANY window width. Widening the window does not lengthen the decode.

    Writes model.pt and model.json. The sidecar carries the standardisation
    constants, which are in neither the architecture config nor the checkpoint,
    so anything downstream that ignores it decodes silently worse.
    """
    from leech.commands.train_crf import handle_train_crf

    handle_train_crf(corpus=corpus, output_dir=output_dir, arch_config=arch_config, **options)


@model.command()
@click.option(
    "--train-data",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Training dataset config (JSON)",
)
@click.option(
    "--val-data",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Validation dataset config (JSON)",
)
@click.option(
    "--model",
    type=LazyChoice(get_model_choices),
    default="ConvLSTMDwell",
    help="Model architecture",
)
@click.option(
    "--model-config",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Model hyperparameters (JSON)",
)
@click.option(
    "--output-dir",
    "-o",
    required=True,
    type=click.Path(path_type=Path),
    help="Output directory for model and logs",
)
@training_hyperparams
@training_loop_options
@model_provenance
@click.option(
    "--use-class-weights/--no-class-weights",
    default=True,
    help="Auto-compute class weights from training data to handle class imbalance (default: enabled)",
)
@click.option(
    "--pos-weight",
    type=float,
    default=None,
    help="Manual positive class weight for BCEWithLogitsLoss (overrides --use-class-weights)",
)
@click.option(
    "--resume",
    type=click.Path(path_type=Path),
    default=None,
    help="Resume training from a checkpoint file. Pass model_resume.pt (written every "
    "epoch, including after an interrupted run -- e.g. a SLURM walltime kill) to "
    "recover mid-run, or model_last.pt to extend a run that finished cleanly. "
    "Ignored if the file doesn't exist. Refuses to resume if the recipe or the "
    "corpus changed since the checkpoint was written.",
)
@click.option(
    "--seq-encoding",
    type=click.Choice(["base_onehot", "signal_kmer"]),
    default="signal_kmer",
    help="Sequence encoding type: signal_kmer (36, signal_len) or base_onehot (4, kmer_len)",
)
@click.option(
    "--encoding-fallback/--no-encoding-fallback",
    default=None,
    help="Allow signal_kmer to fall back to base_onehot when the corpus carries no "
    "base-to-signal maps. Default: allowed only when --seq-encoding was left at its "
    "default, so an encoding you asked for by name is never substituted silently.",
)
@click.option(
    "--strict-window/--no-strict-window",
    default=False,
    help="Raise instead of zero-padding when the signal crop window (left_context/"
    "right_context, e.g. via --model-config) extends outside the stored chunk. "
    "Default: log one warning per dataset the first time it happens.",
)
@click.option(
    "--signal-dtype",
    type=click.Choice(["float32", "float16"]),
    default="float32",
    show_default=True,
    help="Resident dtype of the training signal tensor. float16 halves the largest "
    "in-memory tensor (and it is held once per --gpus rank); batches are cast back to "
    "float32 after the gather, so models and augmentation are unchanged. Rounds the "
    "signal to fp16 (~1e-3 relative), so a --resume across a change is refused.",
)
@click.option(
    "--num-workers",
    type=int,
    default=0,
    help="DataLoader workers (0=auto: up to 8 on GPU, capped by CPUs; 0 on CPU)",
)
@click.option(
    "--gpus",
    type=int,
    default=1,
    show_default=True,
    help=(
        "Data-parallel ranks on this node (1 = single GPU). --batch-size stays the "
        "GLOBAL batch and is split across ranks, so the recipe -- step count, LR "
        "schedule, accumulation -- is identical at any value. Needs the job to hold "
        "that many GPUs (--gres=gpu:N) and roughly N x the memory, since each rank "
        "loads its own copy of the corpus."
    ),
)
@click.option(
    "--balance-groups/--no-balance-groups",
    default=False,
    help="Balance sampling across source groups (e.g., per-AA) so each group contributes equally per epoch",
)
@click.option(
    "--oversample-minority/--no-oversample-minority",
    default=False,
    help="Oversample minority classes so each class contributes equally per epoch "
    "(mutually exclusive with --balance-groups)",
)
@click.option(
    "--sample-weight-field",
    type=str,
    default=None,
    help="Chunk metadata field to inverse-frequency weight sampling by, one group per "
    "distinct value (mutually exclusive with --balance-groups/--oversample-minority). "
    "E.g. 'junction_indel' to over-sample chunks whose motif junction mapped with an "
    "indel (issue #282).",
)
@click.option(
    "--min-label-quality",
    type=float,
    default=None,
    help="Drop TRAIN chunks whose label_quality (from 'data prepare --label-quality-table') "
    "is below this. Sweepable: the threshold is applied here, never at extraction. Raises if "
    "the corpus is unscored or only partly scored (issue #398).",
)
@click.option(
    "--num-out",
    type=int,
    default=1,
    help="Number of output classes. 1 = binary (BCE), >1 = multi-class (CrossEntropy). Default: 1.",
)
@click.option(
    "--adversarial-lambda",
    type=float,
    default=0.0,
    help="Gradient reversal strength for adversarial confound removal (0 = disabled).",
)
@click.option(
    "--adversarial-anneal-epochs",
    type=int,
    default=0,
    help="Linearly ramp adversarial lambda from 0 to target over this many epochs (0 = constant).",
)
@click.option(
    "--confound",
    type=str,
    default=None,
    help=(
        "Confound to decorrelate via gradient reversal. Built-in aliases: "
        "'disc_base' (discriminator base at position 73, 4 classes) and "
        "'trna_id' (tRNA isoacceptor identity, one class per reference). "
        "Or an inline spec 'source:mapping[:table]', e.g. "
        "'reference_name:identity' or 'source_group:lookup:groups.json'."
    ),
)
@click.option(
    "--confound-config",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Path to a JSON/YAML confound config (single confound). Takes precedence over --confound.",
)
@click.option(
    "--label-noise-rate",
    type=str,
    default=None,
    help=(
        "Per-source_group label-flip probability for --loss noise_corrected_bce, "
        "as 'group=rate[,group=rate,...]' (e.g. 'gold=0.09,enzymatic=0.17'). Rates "
        "are measured upstream, not estimated by leech; unmapped source_group "
        "values get rate 0 (no correction)."
    ),
)
@click.option(
    "--cl-regression/--no-cl-regression",
    default=False,
    help="Enable continuous charging-level (CL) regression head. Uses CL tag from BAM as regression target.",
)
@click.option(
    "--cl-lambda",
    type=float,
    default=1.0,
    help="Weight for CL regression loss (default: 1.0). Combined loss = main + cl_lambda * cl_loss.",
)
@click.option(
    "--signal-mode",
    type=click.Choice(["both", "residual", "signal"]),
    default="both",
    help="Signal input: 'both' (raw+residual, 2ch), 'residual' (1ch), 'signal' (1ch).",
)
@click.option(
    "--dwell-template-table",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help=(
        "TSV with per-AA per-position expected dwell for 20-channel template features. "
        "`position` is counted from the focus base (--motif-offset); precede the table "
        "with '# motif_offset: N' (and optionally '# motif: ...') header lines recording "
        "what it was built against -- a mismatch with this run's --motif-offset raises, "
        "and an unlabelled table warns if this run's is not the historical default of 2."
    ),
)
@click.option(
    "--checkpoint-metric",
    type=str,
    default="auto",
    callback=validate_selection_metric,
    help=(
        "Validation metric used for best-model checkpointing and early stopping. "
        "'auto' = val_f1 for multiclass, val_auc for binary (recommended; "
        "val_acc is gameable on imbalanced one-vs-all heads). Also accepts "
        "'tpr_at_fpr:<f>' (TPR at a fixed FPR) and 'callable_at_precision:<p>' "
        "(fraction of validation reads callable at a precision floor) for the "
        "low-FPR operating regime -- binary tasks only."
    ),
)
@click.option(
    "--standardize-features/--no-standardize-features",
    default=DEFAULT_STANDARDIZE_FEATURES,
    help=(
        "Compute per-channel feature mean/std once over the training corpus and "
        "freeze them into the feature branch as an affine layer. Only models that "
        "declare feature_mean/feature_std params accept this (e.g. the TCN and "
        "ConvLSTM families); requesting it for one that doesn't raises."
    ),
)
@click.option(
    "--feature-channels",
    type=str,
    default=None,
    help=(
        "Comma-separated feature-channel names selecting and ordering a "
        "SUBSET of the training corpus's recorded feature rows (channel "
        "ablation) -- e.g. 'dwell,dwell_log,level_mean'. Every name must be "
        "in the corpus's recorded feature_channels list (see 'data prepare "
        "--feature-channels'); an unknown or absent one is refused before "
        "training starts, naming the missing channels and the corpus's "
        "list. Default (unset): use every row the corpus has, exactly as "
        "before this flag existed. The selected list is what the checkpoint's "
        "config.json records as feature_channels -- 'leech predict' extracts "
        "exactly those rows -- and the corpus's full list is kept alongside "
        "it as corpus_feature_channels, for provenance."
    ),
)
@click.option(
    "--mod-code",
    type=str,
    default=None,
    help=(
        "SAM modification code the positive class means (one letter such as 'm', or a "
        "ChEBI number), recorded in config.json. With --mod-base, 'leech predict' then "
        "writes standard MM/ML tags for this model (binary models only). Unset: only "
        "leech's own MP/lm tags."
    ),
)
@click.option(
    "--mod-base",
    type=click.Choice(["A", "C", "G", "T", "U"], case_sensitive=False),
    default=None,
    help="Canonical base --mod-code modifies (e.g. C for 5mC). Must fit the motif's focus base.",
)
def train(
    train_data,
    val_data,
    model,
    model_config,
    output_dir,
    epochs,
    batch_size,
    learning_rate,
    device,
    seed,
    early_stopping,
    use_class_weights,
    pos_weight,
    resume,
    weight_decay,
    max_grad_norm,
    quantile_grad_clip,
    grad_accum_split,
    save_optim_every,
    scheduler,
    scheduler_patience,
    scheduler_factor,
    warmup_epochs,
    loss_type,
    focal_gamma,
    focal_neg_gamma,
    label_smoothing,
    mixed_precision,
    augment_jitter,
    augment_scale_min,
    augment_scale_max,
    augment_time_mask_bases,
    augment_time_mask_count,
    augment_shift_max_bases,
    augment_feature_noise_scale,
    augment_time_stretch,
    motif,
    motif_offset,
    base_justify,
    seq_encoding,
    encoding_fallback,
    strict_window,
    signal_dtype,
    num_workers,
    gpus,
    balance_groups,
    oversample_minority,
    sample_weight_field,
    min_label_quality,
    num_out,
    adversarial_lambda,
    adversarial_anneal_epochs,
    confound,
    confound_config,
    label_noise_rate,
    cl_regression,
    cl_lambda,
    signal_mode,
    dwell_template_table,
    checkpoint_metric,
    standardize_features,
    feature_channels,
    mod_code,
    mod_base,
):
    """Train a model on prepared data."""
    from leech.commands.train import handle_train
    from leech.losses import parse_label_noise_rate

    confound = _resolve_confound_token(confound, confound_config)

    parsed_feature_channels = (
        [c.strip() for c in feature_channels.split(",") if c.strip()] if feature_channels else None
    )

    try:
        label_noise_rates = parse_label_noise_rate(label_noise_rate)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--label-noise-rate") from exc

    # An encoding the user named is not a preference to be overruled: a corpus
    # that cannot supply signal_kmer should stop the run, not quietly train a
    # different model input. Taking the default is the case that deserves the
    # fallback, and only that one (#230).
    if encoding_fallback is None:
        ctx = click.get_current_context()
        assert ctx is not None  # raises RuntimeError itself outside a click context
        source = ctx.get_parameter_source("seq_encoding")
        encoding_fallback = source is ParameterSource.DEFAULT

    handle_train(
        train_data=train_data,
        val_data=val_data,
        model_name=model,
        model_config=model_config,
        output_dir=output_dir,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        device=device,
        seed=seed,
        early_stopping=early_stopping,
        use_class_weights=use_class_weights,
        pos_weight=pos_weight,
        resume=resume,
        weight_decay=weight_decay,
        max_grad_norm=max_grad_norm,
        quantile_grad_clip=quantile_grad_clip,
        grad_accum_split=grad_accum_split,
        save_optim_every=save_optim_every,
        scheduler=scheduler,
        scheduler_patience=scheduler_patience,
        scheduler_factor=scheduler_factor,
        warmup_epochs=warmup_epochs,
        loss_type=loss_type,
        focal_gamma=focal_gamma,
        focal_neg_gamma=focal_neg_gamma,
        label_smoothing=label_smoothing,
        mixed_precision=mixed_precision,
        augment_jitter=augment_jitter,
        augment_scale_min=augment_scale_min,
        augment_scale_max=augment_scale_max,
        augment_time_mask_bases=augment_time_mask_bases,
        augment_time_mask_count=augment_time_mask_count,
        augment_shift_max_bases=augment_shift_max_bases,
        augment_feature_noise_scale=augment_feature_noise_scale,
        augment_time_stretch=augment_time_stretch,
        num_workers=num_workers,
        gpus=gpus,
        motif=motif,
        motif_offset=motif_offset,
        base_justify=base_justify,
        seq_encoding=seq_encoding,
        allow_encoding_fallback=encoding_fallback,
        strict_window=strict_window,
        signal_dtype=signal_dtype,
        balance_groups=balance_groups,
        oversample_minority=oversample_minority,
        sample_weight_field=sample_weight_field,
        min_label_quality=min_label_quality,
        num_out=num_out,
        adversarial_lambda=adversarial_lambda,
        adversarial_anneal_epochs=adversarial_anneal_epochs,
        confound=confound,
        label_noise_rates=label_noise_rates,
        cl_regression=cl_regression,
        cl_lambda=cl_lambda,
        signal_mode=signal_mode,
        dwell_template_table=dwell_template_table,
        checkpoint_metric=checkpoint_metric,
        standardize_features=standardize_features,
        feature_channels=parsed_feature_channels,
        mod_code=mod_code,
        mod_base=mod_base,
    )


@model.command()
@click.option(
    "--train-data",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Training dataset (.npz or JSON chunks config) to benchmark against",
)
@click.option(
    "--model",
    "model_name",
    type=LazyChoice(get_model_choices),
    default="ConvLSTMDwell",
    help="Model architecture to benchmark",
)
@click.option(
    "--output-dir",
    "-o",
    required=True,
    type=click.Path(path_type=Path),
    help="Directory to write benchmark.json (and trace.json if --trace)",
)
@click.option("--batch-size", type=int, default=128, help="Batch size")
@click.option("--device", type=click.Choice(["cuda", "cpu"]), default=DEFAULT_DEVICE, help="Device")
@click.option("--num-steps", type=int, default=100, help="Timed training steps")
@click.option(
    "--warmup-steps",
    type=int,
    default=10,
    help="Warmup steps (cuDNN benchmark, torch.compile, prefetch queue)",
)
@click.option(
    "--num-workers",
    type=int,
    default=8,
    help="DataLoader workers (0 disables multiprocessing)",
)
@click.option("--prefetch-factor", type=int, default=4, help="DataLoader prefetch_factor")
@click.option(
    "--mixed-precision/--no-mixed-precision",
    default=True,
    help="Run with torch.amp autocast + GradScaler",
)
@click.option(
    "--non-blocking/--blocking",
    default=False,
    help="Use .to(device, non_blocking=True) for H2D transfers",
)
@click.option("--signal-len", type=int, default=400, help="Signal length")
@click.option("--kmer-len", type=int, default=11, help="K-mer length")
@click.option(
    "--seq-encoding",
    type=click.Choice(["base_onehot", "signal_kmer"]),
    default="signal_kmer",
    help="Sequence encoding",
)
@click.option(
    "--signal-mode",
    type=click.Choice(["both", "residual", "signal"]),
    default="both",
    help="Signal input channels",
)
@click.option(
    "--trace/--no-trace",
    default=False,
    help="Also collect a torch.profiler Chrome trace (saved to output-dir/trace.json)",
)
@click.option(
    "--trace-active-steps",
    type=int,
    default=10,
    help="Number of active steps captured in the torch.profiler trace",
)
@click.option(
    "--model-config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help='Optional JSON file with model hyperparameter overrides (e.g. {"causal": false})',
)
@click.option(
    "--standardize-features/--no-standardize-features",
    default=DEFAULT_STANDARDIZE_FEATURES,
    help=(
        "Compute per-channel feature mean/std over train-data and freeze them into "
        "the feature branch as an affine layer, same as `model train`'s flag."
    ),
)
def benchmark(
    train_data,
    model_name,
    output_dir,
    batch_size,
    device,
    num_steps,
    warmup_steps,
    num_workers,
    prefetch_factor,
    mixed_precision,
    non_blocking,
    signal_len,
    kmer_len,
    seq_encoding,
    signal_mode,
    trace,
    trace_active_steps,
    model_config,
    standardize_features,
):
    """Benchmark one training step: per-phase timing + GPU utilization."""
    from leech.commands.benchmark import handle_benchmark

    handle_benchmark(
        train_data=train_data,
        model_name=model_name,
        output_dir=output_dir,
        batch_size=batch_size,
        device=device,
        num_steps=num_steps,
        warmup_steps=warmup_steps,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        mixed_precision=mixed_precision,
        non_blocking=non_blocking,
        signal_len=signal_len,
        kmer_len=kmer_len,
        seq_encoding=seq_encoding,
        signal_mode=signal_mode,
        trace=trace,
        trace_active_steps=trace_active_steps,
        model_config=model_config,
        standardize_features=standardize_features,
    )


@model.command()
@click.option(
    "--model-dir",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Root dir containing pair subdirectories (each with model_best.pt + config.json)",
)
@click.option(
    "--output",
    "-o",
    required=True,
    type=click.Path(path_type=Path),
    help="Output bundle .pt file path",
)
@click.option(
    "--version",
    "-v",
    "bundle_version",
    required=True,
    type=str,
    help='Semantic version string (e.g., "0.1.0-alpha.1")',
)
@click.option(
    "--comparison-type",
    type=click.Choice(["pairwise", "one_vs_all", "group", "multiclass"]),
    default="pairwise",
    help="Comparison type (default: pairwise)",
)
@click.option(
    "--torchscript/--no-torchscript",
    default=False,
    help="Bundle as TorchScript (standalone, no leech needed to load). Default: False.",
)
@click.option(
    "--vmap/--no-vmap",
    default=False,
    help="Bundle with pre-stacked parameters for vectorized inference (requires vmap-compatible architecture, e.g. TCN with GroupNorm/LayerNorm). Default: False.",
)
def bundle(model_dir, output, bundle_version, comparison_type, torchscript, vmap):
    """Bundle trained models into a single versioned file."""
    from leech.commands.bundle import handle_bundle

    if vmap and torchscript:
        raise click.UsageError("--vmap and --torchscript are mutually exclusive")

    handle_bundle(
        model_dir=model_dir,
        output=output,
        bundle_version=bundle_version,
        comparison_type=comparison_type,
        torchscript=torchscript,
        vmap=vmap,
    )


@model.command(name="bundle-info")
@click.option(
    "--bundle",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Path to bundle .pt file",
)
def bundle_info(bundle):
    """Display metadata from a model bundle."""
    from leech.commands.bundle import handle_bundle_info

    handle_bundle_info(bundle)


@model.command()
@click.option(
    "--model-dir",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Model directory (with config.json and model_best.pt), or parent with pair subdirs",
)
@click.option(
    "--val-data",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Validation data (.npz) used to learn Platt scaling parameters",
)
@click.option(
    "--device",
    type=str,
    default="cpu",
    help="Device for inference (default: cpu)",
)
@click.option(
    "--batch-size",
    type=int,
    default=1024,
    help="Batch size for validation pass (default: 1024)",
)
@click.option(
    "--num-workers",
    type=int,
    default=0,
    help="DataLoader workers (default: 0)",
)
@click.option(
    "--method",
    type=click.Choice(["temperature", "matrix", "dirichlet"]),
    default="temperature",
    help="Multiclass calibration method (default: temperature). Binary models always use Platt scaling.",
)
@click.option(
    "--reg-lambda",
    type=float,
    default=0.01,
    help="L2 regularization toward identity for matrix/dirichlet methods (default: 0.01)",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(path_type=Path),
    default=None,
    help="Output path for calibration JSON (default: model_dir/calibration.json). Single model only.",
)
def calibrate(model_dir, val_data, device, batch_size, num_workers, method, reg_lambda, output):
    """Learn post-hoc calibration on the validation set.

    Binary models: Platt scaling — fits a, b so sigmoid(a*logit + b) is
    better calibrated. Writes platt.json.

    Multiclass models: Temperature (default), matrix, or Dirichlet scaling.
    Writes calibration.json.

    For a parent directory with pair subdirs (e.g., one_vs_all/Ala_notAla/),
    calibrates each pair independently.
    """
    from leech.commands.calibrate import handle_calibrate

    handle_calibrate(
        model_dir=model_dir,
        val_data=val_data,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        method=method,
        reg_lambda=reg_lambda,
        output=output,
    )


@model.command()
@click.option(
    "--model-dir",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Model checkpoint directory (with config.json and model_best.pt)",
)
@click.option(
    "--output",
    "-o",
    required=True,
    type=click.Path(path_type=Path),
    help="Output file path (.pt for torch, .onnx for onnx)",
)
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["torch", "onnx"]),
    default="torch",
    show_default=True,
    help="torch: loadable with torch.export.load(). onnx: loadable by any ONNX "
    "runtime, and the only option for a consumer without PyTorch.",
)
def export(model_dir, output, fmt):
    """Export a trained model as a standalone file.

    \b
    torch  loadable with torch.export.load() — no leech required; config is
           embedded in the file.
    onnx   loadable by any ONNX runtime. Writes a `.json` contract beside the
           graph naming each input's role and the output convention -- a single
           BCE logit for a binary checkpoint, a softmax over `num_out` classes
           for a multiclass one (`loss_type: cross_entropy`) -- neither of
           which a consumer can recover from the graph. Its `preprocessing`
           block (strand_policy, molecule, sample_rate, refine_revision) is
           what escapepod reads from a bundle's
           `waveform_model.preprocessing`, from the checkpoint's own config.

    With `--seq-encoding signal_kmer`, the `sequence` input is produced outside
    the model, in the dataset. The contract names how; `leech-core` ships that
    encoder, and calling it keeps one definition of the rule.
    """
    from leech.commands.bundle import handle_export

    handle_export(model_dir=model_dir, output=output, fmt=fmt)


@model.command()
@click.option(
    "--spec",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="YAML release spec file",
)
@click.option("--dry-run", is_flag=True, default=False, help="Preview without publishing")
@click.option(
    "--overwrite", is_flag=True, default=False, help="Delete existing release with same tag first"
)
@click.option("--repo", type=str, default=None, help="GitHub repo (owner/repo). Default: origin")
def release(spec, dry_run, overwrite, repo):
    """Publish a model bundle to GitHub Releases."""
    from leech.commands.release_model import handle_release

    handle_release(spec_path=spec, dry_run=dry_run, overwrite=overwrite, repo=repo)


@model.command("list")
@click.option("--repo", type=str, default=None, help="GitHub repo (owner/repo). Default: origin")
@click.option("--limit", type=int, default=30, help="Maximum releases to show")
def list_models(repo, limit):
    """Browse available model releases on GitHub."""
    from leech.commands.release_model import handle_list

    handle_list(repo=repo, limit=limit)


@model.command()
@click.option("--name", type=str, default=None, help="Model release name (e.g., ivc-pairwise-v1)")
@click.option("--version", "model_version", type=str, default=None, help="Model version")
@click.option(
    "--tag", type=str, default=None, help="Full release tag (alternative to name+version)"
)
@click.option(
    "--output-dir",
    "-o",
    type=click.Path(path_type=Path),
    default=Path("."),
    help="Directory to download into (default: current dir)",
)
@click.option("--repo", type=str, default=None, help="GitHub repo (owner/repo). Default: origin")
def fetch(name, model_version, tag, output_dir, repo):
    """Download a model bundle from GitHub Releases."""
    from leech.commands.release_model import handle_fetch

    handle_fetch(name=name, version=model_version, tag=tag, output_dir=output_dir, repo=repo)


@model.command()
@click.option(
    "--train-data",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Training dataset (.npz)",
)
@click.option(
    "--val-data",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Validation dataset (.npz)",
)
@click.option(
    "--model",
    type=LazyChoice(get_model_choices),
    default="ConvLSTMDwell",
    help="Model architecture",
)
@click.option(
    "--output-dir",
    "-o",
    required=True,
    type=click.Path(path_type=Path),
    help="Output directory for grid results",
)
@click.option(
    "--context-grid",
    type=str,
    required=False,
    default=None,
    help="Fallback context values when --left-contexts or --right-contexts are not provided. Comma-separated (e.g., '200,500,1000') or range as start:stop:step (e.g., '200:1000:200')",
)
@click.option(
    "--left-contexts",
    type=str,
    default=None,
    help="Override left contexts (comma-separated or start:stop:step). If not provided, uses --context-grid",
)
@click.option(
    "--right-contexts",
    type=str,
    default=None,
    help="Override right contexts (comma-separated or start:stop:step). If not provided, uses --context-grid",
)
@click.option(
    "--kmer-context",
    type=int,
    default=5,
    help="K-mer context for sequence encoding",
)
@training_hyperparams
@model_provenance
@click.option(
    "--dwell-offsets",
    type=str,
    default="0",
    help='Dwell offset values to search (comma-separated or start:stop:step). Shifts dwell/feature window toward 3\' end. Default: "0" (no offset). Requires feature_left >= kmer_context + max_offset.',
)
@click.option(
    "--parallel",
    type=int,
    default=1,
    help="Number of grid points to run concurrently (default: 1, sequential). Each worker loads data independently.",
)
@click.option(
    "--num-workers",
    type=int,
    default=0,
    help="DataLoader workers (0=auto: up to 8 on GPU, capped by CPUs; 0 on CPU)",
)
@click.option(
    "--balance-groups/--no-balance-groups",
    default=False,
    help="Balance sampling across source groups (e.g., per-AA) so each group contributes equally per epoch",
)
@click.option(
    "--oversample-minority/--no-oversample-minority",
    default=False,
    help="Oversample minority classes so each class contributes equally per epoch "
    "(mutually exclusive with --balance-groups)",
)
@click.option(
    "--adversarial-lambda",
    type=float,
    default=0.0,
    help="Gradient reversal strength for adversarial confound removal (0 = disabled).",
)
@click.option(
    "--adversarial-anneal-epochs",
    type=int,
    default=0,
    help="Linearly ramp adversarial lambda from 0 to target over this many epochs (0 = constant).",
)
@click.option(
    "--confound",
    type=str,
    default=None,
    help=(
        "Confound to decorrelate via gradient reversal. Built-in aliases: "
        "'disc_base' (discriminator base at position 73, 4 classes) and "
        "'trna_id' (tRNA isoacceptor identity, one class per reference). "
        "Or an inline spec 'source:mapping[:table]', e.g. "
        "'reference_name:identity' or 'source_group:lookup:groups.json'."
    ),
)
@click.option(
    "--confound-config",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Path to a JSON/YAML confound config (single confound). Takes precedence over --confound.",
)
@click.option(
    "--label-noise-rate",
    type=str,
    default=None,
    help=(
        "Per-source_group label-flip probability for --loss noise_corrected_bce, "
        "as 'group=rate[,group=rate,...]' (e.g. 'gold=0.09,enzymatic=0.17'). Rates "
        "are measured upstream, not estimated by leech; unmapped source_group "
        "values get rate 0 (no correction)."
    ),
)
@click.option(
    "--cl-regression/--no-cl-regression",
    default=False,
    help="Enable continuous charging-level (CL) regression head.",
)
@click.option(
    "--cl-lambda",
    type=float,
    default=1.0,
    help="Weight for CL regression loss (default: 1.0).",
)
@click.option(
    "--signal-mode",
    type=click.Choice(["both", "residual", "signal"]),
    default="both",
    help="Signal input: 'both' (raw+residual, 2ch), 'residual' (1ch), 'signal' (1ch).",
)
@click.option(
    "--selection-metric",
    type=str,
    default="auto",
    callback=validate_selection_metric,
    help=(
        "Metric used to rank grid points and checkpoint the best model. "
        "'auto' = val_f1 for multiclass, val_auc for binary (recommended; "
        "val_acc is gameable on imbalanced one-vs-all heads). Also accepts "
        "'tpr_at_fpr:<f>' and 'callable_at_precision:<p>' -- binary tasks only."
    ),
)
@click.option(
    "--feature-channels",
    type=str,
    default=None,
    help=(
        "Comma-separated feature-channel names selecting and ordering a "
        "SUBSET of the training corpus's recorded feature rows (channel "
        "ablation), passed through to every grid point exactly as 'model "
        "train --feature-channels' -- see that flag's help for the rules "
        "(every name must be in the corpus's recorded list, or refused "
        "before training starts; default unset uses every row)."
    ),
)
def optimize(
    train_data,
    val_data,
    model,
    output_dir,
    context_grid,
    left_contexts,
    right_contexts,
    kmer_context,
    epochs,
    batch_size,
    learning_rate,
    device,
    seed,
    early_stopping,
    base_justify,
    dwell_offsets,
    parallel,
    weight_decay,
    max_grad_norm,
    scheduler,
    scheduler_patience,
    scheduler_factor,
    warmup_epochs,
    loss_type,
    focal_gamma,
    focal_neg_gamma,
    label_smoothing,
    mixed_precision,
    augment_jitter,
    augment_scale_min,
    augment_scale_max,
    augment_time_mask_bases,
    augment_time_mask_count,
    augment_shift_max_bases,
    augment_feature_noise_scale,
    augment_time_stretch,
    num_workers,
    balance_groups,
    oversample_minority,
    motif,
    motif_offset,
    adversarial_lambda,
    adversarial_anneal_epochs,
    confound,
    confound_config,
    label_noise_rate,
    cl_regression,
    cl_lambda,
    signal_mode,
    selection_metric,
    feature_channels,
):
    """Optimize model hyperparameters using grid search over chunk contexts."""
    from leech.commands.optimize import handle_optimize
    from leech.losses import parse_label_noise_rate

    confound = _resolve_confound_token(confound, confound_config)

    parsed_feature_channels = (
        [c.strip() for c in feature_channels.split(",") if c.strip()] if feature_channels else None
    )

    try:
        label_noise_rates = parse_label_noise_rate(label_noise_rate)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--label-noise-rate") from exc

    handle_optimize(
        train_data=train_data,
        val_data=val_data,
        model_name=model,
        output_dir=output_dir,
        context_grid=context_grid,
        left_contexts=left_contexts,
        right_contexts=right_contexts,
        kmer_context=kmer_context,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        device=device,
        seed=seed,
        early_stopping=early_stopping,
        base_justify=base_justify,
        dwell_offsets=dwell_offsets,
        parallel=parallel,
        weight_decay=weight_decay,
        max_grad_norm=max_grad_norm,
        scheduler=scheduler,
        scheduler_patience=scheduler_patience,
        scheduler_factor=scheduler_factor,
        warmup_epochs=warmup_epochs,
        loss_type=loss_type,
        focal_gamma=focal_gamma,
        focal_neg_gamma=focal_neg_gamma,
        label_smoothing=label_smoothing,
        mixed_precision=mixed_precision,
        augment_jitter=augment_jitter,
        augment_scale_min=augment_scale_min,
        augment_scale_max=augment_scale_max,
        augment_time_mask_bases=augment_time_mask_bases,
        augment_time_mask_count=augment_time_mask_count,
        augment_shift_max_bases=augment_shift_max_bases,
        augment_feature_noise_scale=augment_feature_noise_scale,
        augment_time_stretch=augment_time_stretch,
        num_workers=num_workers,
        balance_groups=balance_groups,
        oversample_minority=oversample_minority,
        motif=motif,
        motif_offset=motif_offset,
        adversarial_lambda=adversarial_lambda,
        adversarial_anneal_epochs=adversarial_anneal_epochs,
        confound=confound,
        label_noise_rates=label_noise_rates,
        cl_regression=cl_regression,
        cl_lambda=cl_lambda,
        signal_mode=signal_mode,
        selection_metric=selection_metric,
        feature_channels=parsed_feature_channels,
    )

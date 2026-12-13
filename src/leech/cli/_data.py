"""The ``leech data`` command group."""

from pathlib import Path

import rich_click as click

from leech.cli._common import WorkflowGroup, cli
from leech.constants import DEFAULT_SEED

# ============================================================================
# DATA PREPARATION COMMANDS
# ============================================================================


@cli.group(cls=WorkflowGroup)
def data():
    """Prepare and process training data from POD5/BAM files."""
    pass


data.command_order = ("prepare", "merge")


@data.command()
@click.option(
    "--pod5",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="POD5 file with raw signal",
)
@click.option(
    "--bam",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="BAM file with alignments and mv tags",
)
@click.option(
    "--output-dir",
    "-o",
    required=True,
    type=click.Path(path_type=Path),
    help="Output directory for training chunks",
)
@click.option(
    "--spill-dir",
    type=click.Path(path_type=Path),
    default=None,
    help=(
        "Directory for the temporary spill files written while chunks are "
        "extracted (default: --output-dir). Created if missing. Point it at "
        "node-local $TMPDIR when the node has room for the corpus; the final "
        ".npz still lands in --output-dir."
    ),
)
@click.option(
    "--motif",
    type=str,
    default=None,
    help='Sequence motif to extract (e.g., "CCAGGC" for tRNA 3\' end)',
)
@click.option(
    "--motif-offset",
    type=int,
    default=0,
    help="Offset within motif for focus base (0-indexed)",
)
@click.option(
    "--motif-reference",
    type=click.Choice(["fasta", "bam"]),
    default="fasta",
    help='Where to search for motif: "fasta" (reference sequence, recommended) or "bam" (basecalled sequence)',
)
@click.option(
    "--reference-fasta",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="External reference FASTA file (if not embedded in BAM @SQ header)",
)
@click.option(
    "--skip-motif-indels/--no-skip-motif-indels",
    default=False,
    help=(
        "Skip reads with indels in motif region (for motif-reference=fasta). "
        "Class-selective: charged tRNAs carry junction indels far more often "
        "than uncharged, so this removes more of one class and shifts the "
        "class prior; see the per-class attrition `data prepare` logs."
    ),
)
@click.option(
    "--require-query-mapping/--no-require-query-mapping",
    default=True,
    help=(
        "Require a reference motif to also map cleanly to query coordinates "
        "(motif-reference=fasta, anchor=reference). That mapping is a quality "
        "gate whose result is discarded -- the chunk is positioned from the "
        "reference through CIGAR interpolation -- so --no-require-query-mapping "
        "keeps reads whose motif basecalled badly without moving any chunk. Use "
        "it when the modification under study mis-calls the motif itself, "
        "otherwise those reads are dropped for carrying the very signal being "
        "measured. Class-selective for the same reason: the dropped reads "
        "are mostly one class (see the per-class attrition `data prepare` logs)."
    ),
)
@click.option(
    "--label",
    type=str,
    default=None,
    help="Label identifier for this sample (e.g., 'Ala', 'Gly', 'charged', 'uncharged'). Numeric labels (0/1) are assigned during merge-and-split for pairwise comparisons.",
)
@click.option(
    "--min-mapq",
    type=int,
    default=0,
    help="Minimum mapping quality",
)
@click.option(
    "--train-split",
    type=float,
    default=0.7,
    help="Fraction of data for training",
)
@click.option(
    "--val-split",
    type=float,
    default=0.15,
    help="Fraction of data for validation",
)
@click.option(
    "--seed",
    type=int,
    default=DEFAULT_SEED,
    help="Random seed for reproducibility",
)
@click.option(
    "--no-split",
    is_flag=True,
    default=False,
    help="Extract chunks without splitting (for later merge-then-split workflow)",
)
@click.option(
    "--no-compress",
    is_flag=True,
    default=False,
    help="Save uncompressed NPZ (faster writes, larger files). Useful for intermediate outputs that will be merged later.",
)
@click.option(
    "--workers",
    type=int,
    default=8,
    help="Number of batches in flight during data processing (1=no concurrency, >1=parallel)",
)
@click.option(
    "--chunk-size",
    type=int,
    default=100,
    help="Number of reads to process per worker batch (for parallel processing)",
)
@click.option(
    "--backend",
    type=click.Choice(["auto", "rust", "python"]),
    default="auto",
    help=(
        'Extraction backend: "auto" (default, Rust when available and the config '
        'is supported), "rust" (force Rust, error if unavailable), "python" (force '
        "the worker pool). Both backends produce identical chunks, so this only "
        "changes throughput — use it to compare the two on your own data."
    ),
)
@click.option(
    "--base-justify",
    type=click.Choice(["start", "center", "end"]),
    default="center",
    help='Where to center signal chunk within the focus base: "start" (first sample), "center" (midpoint, default), or "end" (last sample, useful for 3\' modifications)',
)
@click.option(
    "--feature-start",
    type=int,
    default=None,
    help="Feature window start as signed offset from focus base. Negative=left, 0=at focus. Default: -kmer_context (-5).",
)
@click.option(
    "--feature-end",
    type=int,
    default=None,
    help=(
        "Feature window end as signed offset from focus base (inclusive). Default: "
        "kmer_context (5). E.g., --feature-start 0 --feature-end 20 for right-only. "
        "CAUTION: where the classes differ by library chemistry (adapters that diverge "
        "downstream of the focus base), a long window stores the divergent sequence and "
        "lets a model read the label from it; declare the divergence with "
        "--label-divergence-position and leech refuses such a window."
    ),
)
@click.option(
    "--chemistry",
    type=click.Choice(["rna004", "dna-r10", "custom"]),
    default=None,
    help=(
        "Sequencing chemistry; sets --no-reverse-signal / --refine-signal-map / --kmer-table "
        "together. rna004: reversed signal, refinement with the bundled RNA004 table. "
        "dna-r10: forward signal, refinement with the bundled R10.4.1 400 bps DNA table at its "
        "dominant base (6). "
        "custom: your flags; refinement needs --kmer-table. Omitted: legacy direct-RNA "
        "defaults, with a warning when they are relied on implicitly."
    ),
)
@click.option(
    "--strand",
    type=click.Choice(["forward", "both"]),
    default=None,
    help=(
        "Which alignments to use. forward: reverse-strand alignments are excluded and "
        "counted. both: they are oriented into read order (SEQ, CIGAR and the reference "
        "slice reverse-complemented together; the move table never turns) and every chunk "
        "records its strand and genomic focus position. both requires --anchor reference "
        "and refuses --motif-reference fasta. Default: both for --chemistry dna-r10, "
        "forward otherwise. Recorded as strand_policy."
    ),
)
@click.option(
    "--focus-positions",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help=(
        "BED (optionally .gz) of sites a chunk may be centred on: chrom, 0-based start, "
        "end, and optionally name, score, strand (+, - or .; absent = either). A read "
        "uses a site only on its own strand. With --motif the sites filter the motif's "
        "focus bases; without it they are the focus bases. Needs --anchor reference."
    ),
)
@click.option(
    "--max-chunks-per-read",
    type=int,
    default=None,
    help=(
        "At most this many chunks per read, chosen deterministically from --seed and the "
        "read id (so a long read cannot dominate the corpus). 0 = no cap. Default: 15 for "
        "--chemistry dna-r10, no cap otherwise."
    ),
)
@click.option(
    "--no-reverse-signal",
    is_flag=True,
    default=False,
    help="Do NOT reverse the raw signal. By default, signal is reversed for direct RNA sequencing (POD5 stores 3'→5', basecaller expects 5'→3'). Use this flag for DNA data.",
)
@click.option(
    "--anchor",
    type=click.Choice(["basecall", "reference"]),
    default="reference",
    help='Anchor mode: "reference" (default) uses ref sequence + ref->signal mapping via CIGAR, "basecall" uses basecalled sequence',
)
@click.option(
    "--signal-norm",
    type=click.Choice(["median_mad", "zscore", "quantile", "pa_scaling"]),
    default="median_mad",
    help="Signal normalization method",
)
@click.option(
    "--pa-mean",
    type=float,
    default=None,
    help="Global shift for pa_scaling normalization (from basecaller model)",
)
@click.option(
    "--pa-stdev",
    type=float,
    default=None,
    help="Global scale for pa_scaling normalization (from basecaller model)",
)
@click.option(
    "--refine-signal-map/--no-refine-signal-map",
    default=True,
    help="Apply signal map refinement using kmer level tables (default: enabled). Use --no-refine-signal-map for DNA data.",
)
@click.option(
    "--kmer-table",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Path to kmer level table for signal map refinement (e.g., rna004_9mer_levels.txt)",
)
@click.option(
    "--kmer-center-idx",
    type=int,
    default=None,
    help="Position within the level table's k-mer that its level is attributed to (0-based). Default: the table's dominant base for --chemistry dna-r10 and custom (6 for the bundled DNA table, as Remora uses), the midpoint (k // 2; 4 for a 9-mer) for rna004 and no --chemistry. Recorded in prepare_config.json.",
)
@click.option(
    "--scale-iters",
    type=int,
    default=2,
    help="Signal map refinement iterations: -1=no refinement, 0=one round of banded DP, >0=N rounds with rescaling",
)
@click.option(
    "--signal-context",
    nargs=2,
    type=int,
    default=None,
    help="Asymmetric signal context window as LEFT RIGHT (raw samples). E.g., --signal-context 90 450. Default: symmetric (225, 225) (DEFAULT_SIGNAL_CONTEXT). Mutually exclusive with --signal-context-bases.",
)
@click.option(
    "--signal-context-bases",
    nargs=2,
    type=int,
    default=None,
    help=(
        "Base-defined signal context window as L R bases relative to the focus "
        "base (e.g., --signal-context-bases 8 24). The window is cut at the "
        "base-to-signal map positions of offsets -L and +R (inclusive) so two "
        "reads at different translocation speeds read the same BASES of "
        "context, then padded/centre-cropped to a fixed --signal-len. Mutually "
        "exclusive with --signal-context."
    ),
)
@click.option(
    "--signal-len",
    type=int,
    default=None,
    help=(
        "Fixed emitted signal length for --signal-context-bases. Default: "
        "(L + R + 1) * 36 samples/base (a conservative slow-read rate, so a "
        "typical read pads rather than centre-crops). Ignored without "
        "--signal-context-bases."
    ),
)
@click.option(
    "--focus-tsv",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help=(
        "TSV with columns `read_id`, `label_int`, `anchor_sample` for per-read "
        "labeling + externally-anchored chunk extraction. When set, only reads "
        "listed in the TSV are kept; each gets its own numeric label and exactly "
        "one chunk centered at the given signal-sample offset (via the read's "
        "move-table). Skips motif search entirely. Intended for pipelines that "
        "pre-detect a region of interest (e.g. adapter midpoint) per read."
    ),
)
@click.option(
    "--recover-softclip-signal/--no-recover-softclip-signal",
    default=False,
    help=(
        "In ref-anchored mode, fill chunk samples that extend past the aligned "
        "region with real soft-clipped signal instead of zeros. Default off "
        "preserves Remora-compatible behavior. Enabling it forces the Python "
        "backend at any --workers value (the Rust extraction path does not "
        "implement it), which costs throughput but not correctness."
    ),
)
@click.option(
    "--mask-seq-side",
    type=click.Choice(["left", "right"]),
    default=None,
    help=(
        "Blank ('N') sequence-branch bases strictly to this side (5'/left or "
        "3'/right) of the focus base, in both the base_onehot k-mer window "
        "and the signal_kmer context — the focus base itself is never "
        "masked. Use so a feature+signal model cannot read tRNA-body "
        "identity through acceptor-stem bases upstream of a 3'-end motif "
        "(leech#256). Baked into the corpus now; predict reads "
        "mask_seq_side back out of the model's config and applies it to "
        "live chunks automatically. Forces the Python extraction path "
        "(unsupported in Rust)."
    ),
)
@click.option(
    "--feature-channels",
    type=str,
    default=None,
    help=(
        "Comma-separated feature-channel names selecting and ordering the "
        "corpus's feature rows (e.g. 'dwell,dwell_log,level_mean,level_skew'), "
        "or the single word 'all' for every known channel (the historical "
        "twelve plus level_skew/level_kurtosis/dwell_rel) -- prepare once with 'all' "
        "and pick a subset later with 'model train --feature-channels', "
        "instead of re-preparing per ablation arm. Default: the historical "
        "twelve (dwell, dwell_log, dwell_mean, dwell_std, dwell_ratio, "
        "level_mean, level_median, level_std, level_range, kmer_expected, "
        "kmer_residual, kmer_residual_abs), so omitting this reproduces "
        "every corpus prepared before this flag existed byte-identically. "
        "Recorded in prepare_config.json as the expanded list (never the "
        "word 'all'); carried into the trained model's config.json; 'leech "
        "predict' extracts exactly that list. Both extraction backends "
        "honor it. Unknown names are refused before any read is touched."
    ),
)
@click.option(
    "--label-quality-table",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help=(
        "TSV/CSV (optionally .gz) or Parquet with read_id and label_quality columns. "
        "Stamps a numeric label_quality on every chunk of each read (higher = better; "
        "leech does not estimate it). Recorded as a number, never a keep flag, so "
        "'model train --min-label-quality' can sweep the gate (issue #398). Reads the "
        "table does not carry are unscored; coverage is logged."
    ),
)
@click.option(
    "--min-samples-per-base",
    type=click.FloatRange(min=0, min_open=True),
    default=None,
    help="Fastest translocation rate (samples/base) a sample-defined window must tolerate; the label-divergence guard bounds the window's reach with it. Default: 24 for RNA004 (and no --chemistry); none for dna-r10/custom, where it is required with --label-divergence-position unless --signal-context-bases is used. The input BAM's measured rate is checked against it.",
)
@click.option(
    "--max-samples-per-base",
    type=click.FloatRange(min=0, min_open=True),
    default=None,
    help="Slowest translocation rate (samples/base), used to size the default --signal-len of --signal-context-bases. Default: 36 for RNA004 (and no --chemistry); none for dna-r10/custom, where --signal-len is then required.",
)
@click.option(
    "--label-divergence-position",
    type=click.IntRange(min=0),
    default=None,
    help=(
        "0-based position, counted from the first base of --motif, where the "
        "label-defining sequence starts (e.g. where two adapters stop sharing a common "
        "arm). Leech derives the focus-relative D = P - --motif-offset and refuses a "
        "window in which any stored input (features, k-mer feature channels, raw "
        "signal, signal residual, sequence) can carry the identity of a base at +D or "
        "beyond. Requires --motif; not valid with --focus-tsv. Recorded in "
        "prepare_config.json as `label_divergence`. Sample-defined signal windows are "
        "bounded assuming a read no faster than 24 samples/base; "
        "--signal-context-bases is exact."
    ),
)
@click.option(
    "--allow-window-past-divergence",
    is_flag=True,
    default=False,
    help=(
        "Proceed although the window reaches --label-divergence-position. The corpus "
        "is recorded with status 'override', which every downstream metrics table "
        "reports."
    ),
)
def prepare(
    pod5,
    bam,
    output_dir,
    spill_dir,
    motif,
    motif_offset,
    motif_reference,
    reference_fasta,
    skip_motif_indels,
    require_query_mapping,
    label,
    min_mapq,
    train_split,
    val_split,
    seed,
    no_split,
    no_compress,
    workers,
    chunk_size,
    backend,
    base_justify,
    feature_start,
    feature_end,
    chemistry,
    strand,
    focus_positions,
    max_chunks_per_read,
    min_samples_per_base,
    max_samples_per_base,
    no_reverse_signal,
    anchor,
    signal_norm,
    pa_mean,
    pa_stdev,
    refine_signal_map,
    kmer_table,
    scale_iters,
    kmer_center_idx,
    signal_context,
    signal_context_bases,
    signal_len,
    focus_tsv,
    recover_softclip_signal,
    mask_seq_side,
    feature_channels,
    label_quality_table,
    label_divergence_position,
    allow_window_past_divergence,
):
    """Prepare training data from POD5 and BAM files."""
    from leech.commands import handle_prepare

    parsed_feature_channels = (
        [c.strip() for c in feature_channels.split(",") if c.strip()] if feature_channels else None
    )

    # Validate pa_scaling params
    if signal_norm == "pa_scaling" and (pa_mean is None or pa_stdev is None):
        raise click.UsageError("--signal-norm pa_scaling requires --pa-mean and --pa-stdev")
    if signal_context is not None and signal_context_bases is not None:
        raise click.UsageError("--signal-context and --signal-context-bases are mutually exclusive")
    if signal_context_bases is not None and (
        signal_context_bases[0] < 0 or signal_context_bases[1] < 0
    ):
        raise click.UsageError(
            f"--signal-context-bases L R must both be >= 0, got {signal_context_bases}. "
            f"A negative value indexes past either end of a read's base-to-signal map."
        )
    if label_divergence_position is not None:
        if focus_tsv is not None:
            raise click.UsageError(
                "--label-divergence-position cannot be combined with --focus-tsv"
            )
        if not motif:
            raise click.UsageError(
                "--label-divergence-position is counted from --motif; pass --motif"
            )
    from leech.chemistry import preset_defaults

    ctx = click.get_current_context()
    _explicit = lambda name: (  # noqa: E731
        ctx.get_parameter_source(name) == click.core.ParameterSource.COMMANDLINE  # ty: ignore[missing-attribute,missing-union-attribute]  # click.core.ParameterSource is not in click's stubs; get_current_context() is non-None inside a command
    )
    reverse_signal, refine_signal_map = preset_defaults(
        chemistry,
        not no_reverse_signal,
        refine_signal_map,
        kmer_table,
        reverse_explicit=_explicit("no_reverse_signal"),
        refine_explicit=_explicit("refine_signal_map"),
    )

    handle_prepare(
        pod5=pod5,
        bam=bam,
        output_dir=output_dir,
        spill_dir=spill_dir,
        motif=motif,
        motif_offset=motif_offset,
        motif_reference=motif_reference,
        reference_fasta=reference_fasta,
        skip_motif_indels=skip_motif_indels,
        require_query_mapping=require_query_mapping,
        label=label,
        min_mapq=min_mapq,
        train_split=train_split,
        val_split=val_split,
        seed=seed,
        no_split=no_split,
        compress=not no_compress,
        workers=workers,
        chunk_size=chunk_size,
        backend=backend,
        base_justify=base_justify,
        feature_start=feature_start,
        feature_end=feature_end,
        reverse_signal=reverse_signal,
        chemistry=chemistry,
        strand=strand,
        focus_positions=focus_positions,
        max_chunks_per_read=max_chunks_per_read,
        min_samples_per_base=min_samples_per_base,
        max_samples_per_base=max_samples_per_base,
        anchor=anchor,
        signal_norm=signal_norm,
        pa_mean=pa_mean,
        pa_stdev=pa_stdev,
        refine_signal_map=refine_signal_map,
        kmer_table=kmer_table,
        scale_iters=scale_iters,
        kmer_center_idx=kmer_center_idx,
        signal_context=signal_context,
        signal_context_bases=signal_context_bases,
        signal_len=signal_len,
        focus_tsv=focus_tsv,
        recover_softclip_signal=recover_softclip_signal,
        mask_seq_side=mask_seq_side,
        feature_channels=parsed_feature_channels,
        label_quality_table=label_quality_table,
        label_divergence_position=label_divergence_position,
        allow_window_past_divergence=allow_window_past_divergence,
    )


@data.command()
@click.option(
    "--input-chunks",
    "-i",
    required=True,
    multiple=True,
    type=str,
    help="Input chunk files with labels. Format: label=file.npz (e.g., -i Ala=ala.npz -i Gly=gly.npz or -i basic=lys.npz -i basic=arg.npz -i acidic=asp.npz)",
)
@click.option(
    "--output-dir",
    "-o",
    required=True,
    type=click.Path(path_type=Path),
    help="Output directory for split chunks",
)
@click.option(
    "--train-split",
    type=float,
    default=0.7,
    help="Fraction of reads for training",
)
@click.option(
    "--val-split",
    type=float,
    default=0.15,
    help="Fraction of reads for validation",
)
@click.option(
    "--seed",
    type=int,
    default=DEFAULT_SEED,
    help="Random seed for reproducibility",
)
@click.option(
    "--k-fold",
    type=int,
    default=1,
    help="Number of cross-validation folds. When > 1, creates k-fold splits instead of a single train/val/test split. Must be >= 3 when used.",
)
@click.option(
    "--comparison-spec",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="TSV file with comparison specifications (4 columns: meta_label1, label_set1, meta_label2, label_set2). When provided, input-chunks should be directories.",
)
@click.option(
    "--split-by",
    type=str,
    default=None,
    help="NPZ field name to split by group instead of by read (e.g., 'reference_names'). All reads sharing a group value are assigned to the same split. "
    "'run_id' holds out whole sequencing runs as the test split (see --holdout-run).",
)
@click.option(
    "--holdout-run",
    "holdout_runs",
    type=str,
    multiple=True,
    help="Run id (POD5 acquisition id) to hold out entirely as the test split; repeatable. "
    "Implies --split-by run_id. Without it, --split-by run_id picks one run per class. "
    "Refuses a class with fewer than 2 runs unless --allow-single-run-classes is given.",
)
@click.option(
    "--allow-single-run-classes",
    is_flag=True,
    default=False,
    help="With a run-held-out split, split a class that has fewer than 2 runs at read level "
    "(run-level effects are then NOT controlled for that class) instead of refusing.",
)
@click.option(
    "--split-from",
    "split_from",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Directory of an earlier merge (train/val/test.npz). Reproduces its read-level "
    "assignment instead of drawing a new one, so arms compare on identical read sets. Reads "
    "absent from it are dropped (counted per input in the log) and merge_provenance.json "
    "records the source. Not compatible with --k-fold, --comparison-spec, --split-by or --holdout-run.",
)
def merge(
    input_chunks,
    output_dir,
    train_split,
    val_split,
    seed,
    k_fold,
    comparison_spec,
    split_by,
    holdout_runs,
    allow_single_run_classes,
    split_from,
):
    """Merge multiple chunk files and split at read level to prevent data leakage.

    This command implements the correct workflow for multi-sample datasets:
    1. Merge all chunks from different samples
    2. Split merged data at the READ level into train/val/test

    This prevents data leakage that can occur when splitting each sample
    independently and then merging the splits.

    Examples:
        # Pairwise comparison with single labels
        leech data merge -i Ala=ala.npz -i Gly=gly.npz -o merged/

        # Multi-label comparison (chemical properties)
        leech data merge -i basic=lys.npz -i basic=arg.npz -i acidic=asp.npz -o merged/

        # Batch processing from TSV spec
        leech data merge -i chunks/dir1 -i chunks/dir2 --comparison-spec spec.tsv -o merged/

        # 5-fold cross-validation
        leech data merge -i Ala=ala.npz -i Gly=gly.npz -o kfold/ --k-fold 5

        # Split by isodecoder (group-level split)
        leech data merge -i Ala=ala.npz -i Gly=gly.npz -o merged/ --split-by reference_names

        # Reuse an earlier merge's read assignment (compare arms on the same reads)
        leech data merge -i Ala=ala_k0.npz -i Gly=gly_k0.npz -o merged_k0/ --split-from merged/

        # Hold out a whole sequencing run as the test split
        leech data merge -i Cys=cys_r1.npz -i Cys=cys_r2.npz -i Ala=ala.npz -o merged/ \\
            --split-by run_id --holdout-run <acquisition_id>
    """
    if k_fold > 1 and (split_by is not None or holdout_runs):
        raise click.UsageError("--split-by / --holdout-run are not supported with --k-fold")
    if split_from is not None and k_fold > 1:
        raise click.UsageError("--split-from is not supported with --k-fold")
    if split_from is not None and (comparison_spec or split_by is not None or holdout_runs):
        raise click.UsageError(
            "--split-from cannot be combined with --comparison-spec, --split-by or --holdout-run"
        )
    if k_fold > 1:
        from leech.commands import handle_merge_and_split_kfold

        handle_merge_and_split_kfold(
            input_chunks=input_chunks,
            output_dir=output_dir,
            k_fold=k_fold,
            seed=seed,
        )
    else:
        from leech.commands import handle_merge_and_split

        handle_merge_and_split(
            input_chunks=input_chunks,
            output_dir=output_dir,
            train_split=train_split,
            val_split=val_split,
            seed=seed,
            comparison_spec=comparison_spec,
            split_by=split_by,
            holdout_runs=holdout_runs,
            allow_single_run_classes=allow_single_run_classes,
            split_from=split_from,
        )

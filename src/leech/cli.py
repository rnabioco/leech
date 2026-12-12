"""
Command-line interface for leech.

Designed for Snakemake integration with clear input/output paths.
"""

import logging
from importlib.metadata import version as pkg_version
from pathlib import Path

import rich_click as click
from click.core import ParameterSource

from leech.cli_config import configure_rich_click
from leech.cli_options import (
    LazyChoice,
    get_model_choices,
    model_provenance,
    training_hyperparams,
    training_loop_options,
    validate_selection_metric,
)
from leech.constants import DEFAULT_DEVICE, DEFAULT_SEED, DEFAULT_STANDARDIZE_FEATURES
from leech.logging_config import setup_logging

# Apply rich-click styling
configure_rich_click()


def _resolve_confound_token(confound: str | None, confound_config: str | None) -> str | None:
    """Collapse the two confound CLI surfaces into a single canonical token.

    ``--confound-config`` (a JSON/YAML file with exactly one confound, in the
    single-confound scope) takes precedence over the inline ``--confound``
    string. The result is a token string carried through the existing training
    plumbing and parsed by ``leech.confounds.parse_confound_token``.
    """
    if confound_config:
        from leech.confounds import load_confound_config

        specs = load_confound_config(confound_config)
        if len(specs) != 1:
            raise click.BadParameter(
                f"--confound-config must define exactly one confound, found {len(specs)}",
                param_hint="--confound-config",
            )
        return specs[0].to_token()
    return confound


class WorkflowGroup(click.RichGroup):
    """A rich-click group that lists subcommands in workflow order.

    Click sorts subcommands alphabetically by default, which scrambles the
    natural order of a pipeline (e.g. ``merge`` ahead of ``prepare``). Set
    ``command_order`` on the group to list commands in the order a user would
    run them; any command not named there falls back to definition order after
    the explicitly ordered ones.
    """

    command_order: tuple[str, ...] = ()

    def list_commands(self, ctx):
        ordered = [name for name in self.command_order if name in self.commands]
        rest = [name for name in self.commands if name not in self.command_order]
        return ordered + rest


DOCS_URL = "https://rnabioco.github.io/leech/"


@click.group(
    cls=WorkflowGroup,
    context_settings={"help_option_names": ["-h", "--help"]},
    epilog=f"Documentation: {DOCS_URL}",
)
@click.version_option(version=pkg_version("leech"), prog_name="leech")
def cli():
    """LEECH - Learning Enhanced Electrical Classifiers from Hanopore signals

    A workflow-based CLI for nanopore signal classification:

    • leech data     - Prepare and process training data
    • leech model    - Train and optimize models
    • leech eval     - Evaluate models
    • leech predict  - Run inference on new data
    """
    setup_logging(level=logging.INFO)


cli.command_order = ("data", "model", "eval", "predict")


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
        "dna-r10: forward signal, no refinement (refinement needs --kmer-table). "
        "custom: your flags; refinement needs --kmer-table. Omitted: legacy direct-RNA "
        "defaults, with a warning when they are relied on implicitly."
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
    no_reverse_signal,
    anchor,
    signal_norm,
    pa_mean,
    pa_stdev,
    refine_signal_map,
    kmer_table,
    scale_iters,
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
        ctx.get_parameter_source(name) == click.core.ParameterSource.COMMANDLINE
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
        anchor=anchor,
        signal_norm=signal_norm,
        pa_mean=pa_mean,
        pa_stdev=pa_stdev,
        refine_signal_map=refine_signal_map,
        kmer_table=kmer_table,
        scale_iters=scale_iters,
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
           which a consumer can recover from the graph.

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


# ============================================================================
# MODEL EVALUATION COMMANDS
# ============================================================================


@cli.group(cls=WorkflowGroup)
def eval():
    """Evaluate trained models."""
    pass


@eval.command()
@click.option(
    "--model",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Trained model file (.pt)",
)
@click.option(
    "--test-data",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Test dataset config (JSON)",
)
@click.option(
    "--output",
    "-o",
    required=True,
    type=click.Path(path_type=Path),
    help="Output metrics file (JSON)",
)
@click.option(
    "--device",
    type=click.Choice(["cuda", "cpu"]),
    default=DEFAULT_DEVICE,
    help="Device for inference",
)
@click.option(
    "--batch-size",
    type=int,
    default=512,
    help="Batch size for evaluation (default: 512)",
)
@click.option(
    "--num-workers",
    type=int,
    default=0,
    help="DataLoader workers (0=auto: up to 8 on GPU, capped by CPUs; 0 on CPU)",
)
@click.option(
    "--emit-scores",
    type=click.Path(path_type=Path),
    default=None,
    help=(
        "Also write per-chunk scores (read_ids, labels, probs) to this .npz. "
        "The metrics JSON summarises one threshold; these are what any other "
        "question needs."
    ),
)
@click.option(
    "--mixed-precision/--no-mixed-precision",
    default=False,
    help=(
        "Autocast the forward pass on CUDA. Off by default, matching "
        "predict (which never autocasts) -- opt in explicitly (#264)."
    ),
)
@click.option(
    "--no-compile",
    is_flag=True,
    default=False,
    help="Disable torch.compile (same auto-skip-below-threshold gate as predict).",
)
def test(
    model,
    test_data,
    output,
    device,
    batch_size,
    num_workers,
    emit_scores,
    mixed_precision,
    no_compile,
):
    """Test a trained model on a holdout test set."""
    from leech.commands.eval import handle_test

    handle_test(
        model=model,
        test_data=test_data,
        output=output,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        emit_scores=emit_scores,
        mixed_precision=mixed_precision,
        no_compile=no_compile,
    )


# ============================================================================
# INFERENCE COMMAND
# ============================================================================


@cli.command()
@click.option(
    "--model",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Trained model checkpoint directory",
)
@click.option(
    "--bundle",
    "bundle_path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Model bundle .pt file (mutually exclusive with --model)",
)
@click.option(
    "--pair",
    type=str,
    default=None,
    help="Run a single model from the bundle (requires --bundle)",
)
@click.option(
    "--all",
    "run_all",
    is_flag=True,
    default=False,
    help="Run every model in the bundle on each read (requires --bundle)",
)
@click.option(
    "--raw",
    is_flag=True,
    default=False,
    help="Write full float probabilities for all tags (default: compact uint8 encoding for ac/pp)",
)
@click.option(
    "--min-confidence",
    type=click.IntRange(0, 255),
    default=0,
    help="Confidence threshold in uint8 space (0-255). Reads below threshold are called 'unc' (uncharged). Default: 0 (all reads called).",
)
@click.option(
    "--min-margin",
    type=click.IntRange(0, 255),
    default=0,
    help="Margin threshold in uint8 space (0-255). Margin = max_prob - 2nd_prob. Reads below threshold are called 'unc'. Default: 0 (no margin filter).",
)
@click.option(
    "--abstain-on-junction-indel/--no-abstain-on-junction-indel",
    default=False,
    help="Multiclass only: enforce --min-margin only on reads whose motif junction is "
    "disrupted (unmapped, or a nonzero CIGAR indel), calling them 'unc' when the margin "
    "is also below threshold. Reads with an intact junction bypass the margin check "
    "entirely under this flag. junction_indel/junction_mapped are always recorded "
    "(BAM ji/jm tags, or a TSV column) so the rule can be re-applied offline.",
)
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
    help="BAM file with alignments",
)
@click.option(
    "--output",
    "-o",
    required=True,
    type=click.Path(path_type=Path),
    help="Output BAM with predictions",
)
@click.option(
    "--device",
    type=click.Choice(["cuda", "cpu"]),
    default=DEFAULT_DEVICE,
    help="Device for inference",
)
@click.option(
    "--base-justify",
    type=click.Choice(["start", "center", "end"]),
    default="center",
    help='Where to center signal chunk within the focus base: "start" (first sample), "center" (midpoint, default), or "end" (last sample, useful for 3\' modifications)',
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
    "--reference-anchored",
    is_flag=True,
    default=False,
    hidden=True,
    help="Deprecated: use --anchor reference instead.",
)
@click.option(
    "--reference-fasta",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Reference FASTA file for --anchor reference mode (required if BAM header lacks embedded sequences).",
)
@click.option(
    "--motif",
    type=str,
    default=None,
    help="Motif to search for in reads (auto-read from model config if not provided; required for Remora models)",
)
@click.option(
    "--motif-offset",
    type=int,
    default=0,
    help="Offset within motif for the prediction position (0-indexed)",
)
@click.option(
    "--batch-size",
    type=int,
    default=256,
    help="Chunks per forward pass (default: 256)",
)
@click.option(
    "--min-mapq",
    type=int,
    default=0,
    help="Minimum mapping quality (default: 0)",
)
@click.option(
    "--workers",
    type=int,
    default=0,
    help="Parallel chunk extraction workers (0=sequential). Only useful with GPU inference; CPU-only is faster with 0.",
)
@click.option(
    "--aggregation",
    type=click.Choice(["naive", "weighted", "tournament"]),
    default="naive",
    help='Pairwise aggregation method: "naive" (sum votes), "weighted" (confidence-weighted), "tournament" (two-round elimination). Default: naive.',
)
@click.option(
    "--positions-per-read",
    type=click.IntRange(min=1),
    default=None,
    help="Bundle predict only: cap on motif sites scored per read, lowest position first (default: all). The aa/ac/am/pn/pp tags describe the first site; reads with several also carry sp/sa/sc per-site arrays.",
)
@click.option(
    "--read-batch-size",
    type=int,
    default=10_000,
    help="Reads per mega-batch for memory-bounded streaming (default: 10000). Smaller values reduce peak memory and GPU idle time during POD5 preload.",
)
@click.option(
    "--backend",
    type=click.Choice(["auto", "rust", "python"]),
    default="auto",
    help='Extraction backend: "auto" (default, Rust if available), "rust" (force Rust, error if unavailable), "python" (force Python). Useful for comparing outputs between paths.',
)
@click.option(
    "--no-compile",
    is_flag=True,
    default=False,
    help="Disable torch.compile (skip CUDA graph compilation overhead). Faster startup for small inference runs.",
)
@click.option(
    "--copy-tags",
    type=str,
    default=None,
    help='Comma-separated BAM tags to copy to TSV output (e.g., "CL,RG"). Ignored for BAM output.',
)
def predict(
    model,
    bundle_path,
    pair,
    run_all,
    raw,
    min_confidence,
    min_margin,
    abstain_on_junction_indel,
    pod5,
    bam,
    output,
    device,
    base_justify,
    no_reverse_signal,
    anchor,
    reference_anchored,
    reference_fasta,
    motif,
    motif_offset,
    batch_size,
    min_mapq,
    workers,
    aggregation,
    positions_per_read,
    read_batch_size,
    backend,
    no_compile,
    copy_tags,
):
    """Run inference on new data to generate predictions."""
    import warnings

    from leech.commands.predict import handle_predict

    # An explicit CLI value that happens to equal its own default (e.g.
    # `--motif-offset 0`) must still be checked against the model config
    # rather than silently losing to it -- see InferenceSpec.from_config.
    _ctx = click.get_current_context()
    assert _ctx is not None  # raises RuntimeError itself outside a click context
    parameter_sources = {
        name: _ctx.get_parameter_source(name) is ParameterSource.COMMANDLINE
        for name in ("motif", "motif_offset", "base_justify", "anchor")
    }

    if reference_anchored:
        warnings.warn(
            "--reference-anchored is deprecated, use --anchor reference instead",
            FutureWarning,
            stacklevel=2,
        )
        anchor = "reference"
        # The deprecated flag is itself an explicit request for anchor, same
        # as --anchor reference would be -- without this, a model config
        # recording anchor="basecall" silently wins over it instead of
        # raising the conflict InferenceSpec.from_config exists to catch.
        parameter_sources["anchor"] = True

    # Parse --copy-tags into a list
    parsed_copy_tags = [t.strip() for t in copy_tags.split(",") if t.strip()] if copy_tags else None

    # Detect output format from file extension
    output_name = str(output).lower()
    if output_name.endswith(".tsv.gz") or output_name.endswith(".tsv"):
        output_format = "tsv"
    elif output_name.endswith(".bam"):
        output_format = "bam"
    else:
        raise click.UsageError(
            f"Cannot determine output format from extension: {output}. "
            "Use .bam for BAM output or .tsv / .tsv.gz for TSV output."
        )

    handle_predict(
        model=model,
        bundle_path=bundle_path,
        pair=pair,
        run_all=run_all,
        raw=raw,
        min_confidence=min_confidence,
        min_margin=min_margin,
        abstain_on_junction_indel=abstain_on_junction_indel,
        pod5=pod5,
        bam=bam,
        output=output,
        device=device,
        base_justify=base_justify,
        no_reverse_signal=no_reverse_signal,
        anchor=anchor,
        reference_fasta=reference_fasta,
        motif=motif,
        motif_offset=motif_offset,
        batch_size=batch_size,
        min_mapq=min_mapq,
        workers=workers,
        aggregation=aggregation,
        positions_per_read=positions_per_read,
        read_batch_size=read_batch_size,
        backend=backend,
        no_compile=no_compile,
        output_format=output_format,
        copy_tags=parsed_copy_tags,
        parameter_sources=parameter_sources,
    )


def main():
    """Main CLI entry point."""
    cli()


if __name__ == "__main__":
    main()

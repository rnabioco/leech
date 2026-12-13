"""The ``leech predict`` command."""

from pathlib import Path

import rich_click as click
from click.core import ParameterSource

from leech.cli._common import cli
from leech.constants import DEFAULT_DEVICE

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
    help="Do NOT reverse the raw signal. Orientation is read from the model (recorded at training time); this flag can only contradict it, which is refused. It is used only for models that record no orientation (legacy checkpoints; reverse = direct RNA).",
)
@click.option(
    "--kmer-table",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="K-mer level table the model was trained against, if not the bundled RNA004 table. It must match the model's recorded sha256 or predict refuses to run.",
)
@click.option(
    "--strict-provenance",
    is_flag=True,
    default=False,
    help="Refuse to predict when the BAM's basecaller model/version differs from the one the model was trained on (or either is unrecorded). Without it a mismatch only warns. Applies to --model, --pair and multiclass bundles.",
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
    kmer_table,
    strict_provenance,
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
        for name in ("motif", "motif_offset", "base_justify", "anchor", "no_reverse_signal")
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
        kmer_table=kmer_table,
        strict_provenance=strict_provenance,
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

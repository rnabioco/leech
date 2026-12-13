"""
Common variables and functions for the leech pipeline.
"""

import itertools
from pathlib import Path

from snakemake.exceptions import WorkflowError
from snakemake.logging import logger


def get_project_path(base_dir):
    """Insert project_name into directory path if configured.

    This function allows for project-specific subdirectories to organize
    multiple workflows/projects under the same leech installation.

    Examples:
        Without project_name:
            "/scratch/alpine/user/leech/pod5" -> "/scratch/alpine/user/leech/pod5"

        With project_name: "synthetic-trna"
            "/scratch/alpine/user/leech/pod5" -> "/scratch/alpine/user/leech/synthetic-trna/pod5"

    Args:
        base_dir: Base directory path (may be absolute or relative)

    Returns:
        Directory path with project_name inserted after "leech" if configured,
        otherwise returns the original base_dir unchanged.
    """
    project_name = config.get("project_name")
    if not project_name:
        return base_dir

    # Split path and insert project_name after "leech" directory
    path = Path(base_dir)
    parts = list(path.parts)

    # Try to find "leech" in the path and insert project_name after it
    try:
        leech_idx = parts.index("leech")
        # Insert project_name after "leech"
        parts.insert(leech_idx + 1, project_name)
        return str(Path(*parts))
    except ValueError:
        # "leech" not found in path (e.g., relative path like "results/chunks")
        # Insert project_name before the last component
        if len(parts) > 1:
            return str(path.parent / project_name / path.name)
        else:
            # Single-component path, prepend project_name
            return str(Path(project_name) / path.name)


# Extract sample names
SAMPLES = list(config["samples"].keys())

# Output directories (with optional project_name support)
CHUNKS_DIR = get_project_path(config.get("chunks_dir", "results/chunks"))
MODELS_DIR = get_project_path(config.get("models_dir", "results/models"))
INFER_DIR = get_project_path(config.get("inference_dir", "results/inference"))
METRICS_DIR = get_project_path(config.get("metrics_dir", "results/metrics"))

# Model architectures
COMPARE_MODELS = config.get("compare_models", False)
if COMPARE_MODELS:
    MODEL_ARCHITECTURES = config.get("models_to_compare", ["ConvLSTMDwell"])
else:
    MODEL_ARCHITECTURES = [config.get("model", "ConvLSTMDwell")]

# Pairwise comparisons (including charged vs uncharged) from TSV spec file
AA_PAIRS = []
AA_PAIR_TO_LABELS = {}  # Maps pair name to (labels_group1, labels_group2)

comparison_spec_file = config.get("comparison_spec_file")
if comparison_spec_file:
    # Parse TSV comparison spec to extract pairwise comparisons
    # TSV format: meta_label1 \t label_set1 \t meta_label2 \t label_set2
    # Example: "Ala\tAla\tArg\tArg" creates comparison "Ala_Arg"
    from pathlib import Path

    spec_path = Path(comparison_spec_file)
    if spec_path.exists():
        with open(spec_path) as f:
            for line in f:
                line = line.strip()
                # Skip empty lines and comments
                if not line or line.startswith("#"):
                    continue

                parts = line.split("\t")
                if len(parts) != 4:
                    continue

                meta1, labels1_str, meta2, labels2_str = parts
                labels1 = [l.strip() for l in labels1_str.split(",")]
                labels2 = [l.strip() for l in labels2_str.split(",")]

                # Create pair name: meta1_meta2 (e.g., "Ala_Arg", "basic_acidic")
                pair_name = f"{meta1}_{meta2}"
                AA_PAIRS.append(pair_name)
                AA_PAIR_TO_LABELS[pair_name] = (labels1, labels2)


def get_samples_for_aa_pair(pair):
    """Get samples for a specific amino acid pair.

    Supports both TSV-based multi-label comparisons and legacy single-label pairs.

    Args:
        pair: Pair name (e.g., "Ala_Arg", "basic_acidic")

    Returns:
        List of sample names that have labels matching either group in the pair
    """
    if pair in AA_PAIR_TO_LABELS:
        # TSV-based comparison with potentially multiple labels per group
        labels1, labels2 = AA_PAIR_TO_LABELS[pair]
        all_labels = labels1 + labels2
    else:
        # Legacy format: pair name like "Ala_vs_Arg" or "Ala_Arg"
        if "_vs_" in pair:
            aa1, aa2 = pair.split("_vs_")
        else:
            aa1, aa2 = pair.split("_", 1)
        all_labels = [aa1, aa2]

    return [s for s in SAMPLES if config["samples"][s].get("label") in all_labels]


SPLIT_MODES = ("run_holdout", "read")


def merge_split_flags():
    """Extra `leech data merge` flags selecting how train/val/test are split.

    The default holds out a whole sequencing run as the test split
    (`--split-by run_id`). A read-level split puts every flowcell on both sides
    of the train/test line, so any run-level property that correlates with the
    class (loading, pore chemistry, basecaller drift) is scored as accuracy;
    in a one-run-per-class design that is perfectly label-predictive.

    Config:
        split_mode: "run_holdout" (default) or "read". "read" restores the old
            behaviour and logs a warning.
        allow_single_run_classes: false (default). A run-held-out split refuses
            a class with fewer than 2 runs; true splits those classes at read
            level instead (run effects uncontrolled for them).
    """
    mode = config.get("split_mode", "run_holdout")
    if mode not in SPLIT_MODES:
        raise WorkflowError(f"split_mode must be one of {SPLIT_MODES}, got {mode!r}")
    if mode == "read":
        logger.warning(
            "split_mode=read: train/val/test share sequencing runs, so run-level "
            "effects are not controlled for and test scores may be inflated "
            "(rnabioco/leech#394). Use split_mode=run_holdout for a cross-run estimate."
        )
        return ""
    flags = "--split-by run_id"
    if config.get("allow_single_run_classes", False):
        logger.warning(
            "allow_single_run_classes=true: classes with fewer than 2 runs are split "
            "at read level; their test scores are not cross-run."
        )
        flags += " --allow-single-run-classes"
    return flags


def build_merge_input_args(pair, chunk_files):
    """Build -i label=file arguments for merge-and-split command.

    Args:
        pair: Pair name (e.g., "Ala_Arg", "basic_acidic")
        chunk_files: List of chunk file paths

    Returns:
        String of -i arguments like "-i Ala=file1.npz -i Gly=file2.npz"
    """
    if pair in AA_PAIR_TO_LABELS:
        # TSV-based comparison: map samples to meta-labels
        labels1, labels2 = AA_PAIR_TO_LABELS[pair]
        meta1, meta2 = pair.split("_", 1)

        # Build mapping of sample -> meta-label
        sample_to_meta = {}
        for sample in SAMPLES:
            sample_label = config["samples"][sample].get("label")
            if sample_label in labels1:
                sample_to_meta[sample] = meta1
            elif sample_label in labels2:
                sample_to_meta[sample] = meta2

        # Build -i arguments
        args = []
        for chunk_file in chunk_files:
            # Extract sample name from path (e.g., chunks/ala_synthetic/all.npz -> ala_synthetic)
            sample = Path(chunk_file).parent.name
            if sample in sample_to_meta:
                meta_label = sample_to_meta[sample]
                args.append(f"-i {meta_label}={chunk_file}")

        return " ".join(args)
    else:
        # Simple pairwise: use the pair labels directly
        if "_vs_" in pair:
            label1, label2 = pair.split("_vs_")
        else:
            label1, label2 = pair.split("_", 1)

        # Build mapping of sample -> label
        sample_to_label = {}
        for sample in SAMPLES:
            sample_label = config["samples"][sample].get("label")
            if sample_label == label1:
                sample_to_label[sample] = label1
            elif sample_label == label2:
                sample_to_label[sample] = label2

        # Build -i arguments
        args = []
        for chunk_file in chunk_files:
            sample = Path(chunk_file).parent.name
            if sample in sample_to_label:
                label = sample_to_label[sample]
                args.append(f"-i {label}={chunk_file}")

        return " ".join(args)


def get_project_root():
    """Get the root directory for the current project.

    Returns the base directory where project outputs are stored,
    accounting for project_name if configured.

    Examples:
        Without project_name:
            "/scratch/alpine/user/leech"

        With project_name: "synthetic-trna"
            "/scratch/alpine/user/leech/synthetic-trna"

    Returns:
        Path to project root directory
    """
    # Use chunks_dir as reference since it's always configured
    chunks_base = config.get("chunks_dir", "results/chunks")
    project_name = config.get("project_name", "")

    # If project_name is set, find the parent of project_name in the path
    if project_name:
        chunks_path = Path(chunks_base)
        parts = list(chunks_path.parts)

        try:
            # Find project_name in path and return path up to and including it
            project_idx = parts.index(project_name)
            return str(Path(*parts[: project_idx + 1]))
        except ValueError:
            # project_name not in path, use parent of chunks_dir
            return str(chunks_path.parent)
    else:
        # No project_name, return parent of chunks_dir
        chunks_path = Path(chunks_base)
        return str(chunks_path.parent)


# Project root directory for run documentation
PROJECT_ROOT = get_project_root()
RUN_SUMMARY_FILE = str(Path(PROJECT_ROOT) / "run_summary.md")


def build_reference_fasta_arg():
    """Render `--reference-fasta <path>` from config, or "" when unset.

    Shared by `prepare_chunks` and the grid-search re-prepare rules so the
    same reference resolution logic isn't duplicated per rule.
    """
    reference_fasta = config.get("reference_fasta", None)
    if reference_fasta and reference_fasta != "None":
        return f"--reference-fasta {reference_fasta}"
    return ""


def build_skip_indels_arg():
    """Render the junction-gate flags from config (rnabioco/leech#395).

    Both gates default to OFF, matching the CLI: they are class-selective
    (charged reads carry junction indels far more often than uncharged), so
    they are opt-in. `skip_motif_indels: true` -> `--skip-motif-indels`;
    `require_query_mapping: false` -> `--no-require-query-mapping`.
    """
    args = []
    if config.get("skip_motif_indels", False):
        args.append("--skip-motif-indels")
    if not config.get("require_query_mapping", False):
        args.append("--no-require-query-mapping")
    return " ".join(args)


def build_label_arg(wildcards):
    """Render `--label <label>` for a sample's configured label, or "" when unset."""
    label = config["samples"][wildcards.sample].get("label", None)
    return f"--label {label}" if label else ""


def build_signal_context_arg():
    """Render `--signal-context LEFT RIGHT` from config `chunk_context`, or "".

    `chunk_context` is a `[left, right]` pair of raw signal samples around the
    focus base -- the same shape `leech data prepare --signal-context` takes.
    Left unset, `data prepare` falls back to its own default (currently
    (225, 225); see `DEFAULT_SIGNAL_CONTEXT` in src/leech/constants.py).
    """
    chunk_context = config.get("chunk_context", None)
    if not chunk_context:
        return ""
    if len(chunk_context) != 2:
        raise WorkflowError(
            f"config 'chunk_context' must be a [left, right] pair, got {chunk_context!r}"
        )
    left, right = chunk_context
    return f"--signal-context {left} {right}"


def build_feature_channels_arg():
    """Render `--feature-channels <list>` from config `feature_channels`, or "".

    `feature_channels` may be a YAML list (joined with commas here) or a
    string passed straight through -- including the literal "all" (every
    known channel: the default twelve, then level_skew, level_kurtosis).
    Unset/empty renders nothing, so `leech data prepare` falls back to its
    own default (the historical twelve, `leech.constants.DEFAULT_FEATURE_CHANNELS`).

    Shared by prepare_chunks (prepare.smk) and the grid-search re-prepare
    rules (grid_search.smk, compare_models.smk). The channel-ablation
    workflow (ablation.smk) does NOT use this helper -- it always prepares
    its shared corpus with a hardcoded `--feature-channels all`, independent
    of this config key, and selects a subset per arm at train time instead.
    """
    channels = config.get("feature_channels", None)
    if not channels:
        return ""
    if isinstance(channels, (list, tuple)):
        channels = ",".join(str(c) for c in channels)
    return f"--feature-channels {channels}"


def build_spill_dir_arg():
    """Render `--spill-dir <path>` from config `prepare_spill_dir`, or "".

    Unset renders nothing, so `leech data prepare` spills into its output
    directory. Point it at node-local scratch (e.g. "$TMPDIR") when the
    compute node has room for the corpus.
    """
    spill = config.get("prepare_spill_dir", None)
    return f"--spill-dir {spill}" if spill else ""


def build_chemistry_arg():
    """Render `--chemistry <name>` and the chemistry's contract flags, or "".

    `chemistry` is one of rna004, dna-r10, custom (rnabioco/leech#148). Next to
    it, `strand`, `kmer_table`, `kmer_center_idx`, `min_samples_per_base` and
    `max_samples_per_base` are forwarded when set (rnabioco/leech#514 S12);
    unset, `data prepare` resolves each from the chemistry exactly as on the
    command line. All unset renders nothing: the legacy direct-RNA behaviour,
    with the warning `data prepare` gives for it. Shared by every rule that runs
    `leech data prepare`, so the four prepare rules cannot drift apart. The
    values are checked once, at DAG build, by `check_chemistry_config`.
    """
    from leech.chemistry import pipeline_prepare_args

    return pipeline_prepare_args(config)


def check_chemistry_config():
    """DAG-build pre-flight: refuse a chemistry the data or config contradicts.

    `chemistry` against `base_calling_model` (the BAM header the prepare jobs
    will verify against, since this pipeline basecalls its own BAMs), and the
    resolved strand policy against `motif_reference`. Raises before any job.
    """
    from leech.chemistry import check_pipeline_chemistry

    try:
        check_pipeline_chemistry(config)
    except ValueError as exc:
        raise WorkflowError(str(exc))


def build_divergence_arg():
    """Render the label-divergence flags from config, or "" when it is null.

    `label_divergence_position` is REQUIRED (rnabioco/leech#402): where the
    label-defining sequence starts, counted from the first base of `motif`
    (0-based), or null when the labels in this experiment are not defined by
    library chemistry. Absent is an error rather than a default, because a
    pipeline that never asks the question is the one that ships the leak.
    `allow_window_past_divergence: true` adds the override flag.

    Shared by every rule that runs `leech data prepare` (prepare_chunks, both
    grid-search re-prepare rules, ablation_prepare_chunks), so `data prepare`
    itself re-checks whatever window each rule ends up passing.
    """
    from leech.leakage import pipeline_divergence_arg

    try:
        return pipeline_divergence_arg(config)
    except ValueError as exc:
        raise WorkflowError(str(exc))


def check_label_divergence_config():
    """DAG-build pre-flight: refuse a window past the divergence before any job.

    Evaluates `leech.leakage.preflight` over what the prepare rules will
    forward -- `chunk_context` and, with `use_grid_search`, the widest right
    context the grid can select -- so a refusal surfaces at `snakemake -n`
    rather than after a grid search has already run.
    """
    from leech.leakage import preflight

    try:
        return preflight(config)
    except ValueError as exc:
        raise WorkflowError(str(exc))


def get_grid_search_setting(key, default):
    """Read a key from the `grid_search:` config block, falling back to default."""
    grid = config.get("grid_search") or {}
    if not isinstance(grid, dict):
        return default
    value = grid.get(key, default)
    if isinstance(value, (list, tuple)):
        return ",".join(str(v) for v in value)
    return value


def optional_flag(flag, value):
    """Render `--flag value` when value is set, otherwise an empty string."""
    if value is None or value == "":
        return ""
    return f"{flag} '{value}'"


def require_config(key):
    """Read a required config key, failing loudly instead of guessing a default.

    Used for values that decide what the run extracts (e.g. `motif`). A silent
    fallback here produces a full run's worth of chunks centered on the wrong
    base, which is far more expensive than a startup error.
    """
    if key not in config or config[key] in (None, ""):
        raise WorkflowError(
            f"Required config key '{key}' is not set. "
            f"Add it to your config file or pass --config {key}=<value>."
        )
    return config[key]


# Evaluated at DAG build, before any job is submitted (rnabioco/leech#402,
# rnabioco/leech#514 S12).
check_chemistry_config()
check_label_divergence_config()

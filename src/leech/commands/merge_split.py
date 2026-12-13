"""
Handler for the 'merge-and-split' command.

This module contains the business logic for merging multiple chunk files
and splitting at read level to prevent data leakage.
"""

import json
import logging
from pathlib import Path
from typing import Any

from rich.table import Table

from leech.cli_config import make_console
from leech.constants import DEFAULT_FEATURE_CHANNELS, DEFAULT_SEED

logger = logging.getLogger("leech.commands.merge_split")
console = make_console()

# _parse_and_validate_inputs can return one of two shapes depending on whether
# the caller specified 2 meta-labels (pairwise) or N>2 (multiclass).
type _ParsedMulticlass = tuple[list[Path], list[str]]
type _ParsedPairwise = tuple[
    list[Path],
    dict[Path, tuple[int, str]],
    tuple[str, str],
]
type _ParsedInputs = _ParsedMulticlass | _ParsedPairwise


def _extract_file_paths(parsed: Any) -> list[Path]:
    """Extract file paths from _parse_and_validate_inputs result."""
    if isinstance(parsed, tuple) and len(parsed) == 2:
        # Multi-class: (files, labels)
        return parsed[0]
    elif isinstance(parsed, tuple) and len(parsed) == 3:
        # Pairwise: (files, relabel, meta_labels)
        return parsed[0]
    return []


def _propagate_prepare_config(input_paths: list[Path], output_dir: Path) -> None:
    """Collect prepare_config.json from input directories, validate consistency, and write to output.

    If no sidecar is found (old data), silently skips.
    If multiple sidecars disagree on critical fields, logs a warning but writes the first one found.
    `feature_channels` is the one exception: a mismatch there raises rather
    than warns (issue #358) -- unlike the other critical fields, it changes
    the *shape and identity* of every feature row in the merged corpus, not
    just its provenance metadata, so silently keeping "the first input's"
    list would train on a tensor that means something different for however
    many chunks came from the other input(s).
    """
    configs: list[dict] = []
    # Parallel to `input_paths`: an input with no sidecar is legacy direct RNA
    # (its contract is the legacy defaults), not an input to skip -- skipping
    # it let a DNA corpus merge with an unlabelled one (issue #514).
    contract_inputs: list[dict] = []
    # One entry per input: a missing sidecar (old data) is an undeclared input
    # for the label-divergence check, though it contributes no config below.
    divergence_blocks: list[dict | None] = []
    for p in input_paths:
        sidecar = p.parent / "prepare_config.json"
        if sidecar.exists():
            with open(sidecar) as f:
                configs.append(json.load(f))
            contract_inputs.append(configs[-1])
            divergence_blocks.append(configs[-1].get("label_divergence"))
        else:
            contract_inputs.append({})
            divergence_blocks.append(None)

    if not configs:
        return

    # The data contract (reverse_signal, normalisation, anchor, refinement, the
    # k-mer center and the level table) must agree: these change what every
    # array in the corpus means, so a mismatch raises instead of warning and
    # keeping "the first input's" values (issue #514, S1).
    from leech.contract import check_contracts

    check_contracts(contract_inputs, what="input")

    # Label-divergence declarations (issue #402): a merged corpus has one or
    # none. Mixed or disagreeing declarations raise rather than warn -- the
    # guard would otherwise cover only the inputs that happened to declare.
    from leech.leakage import merge_blocks

    merged_divergence = merge_blocks(divergence_blocks)

    # A sidecar predating issue #358 carries no `feature_channels` key at
    # all -- that means the historical twelve, the same fallback pattern as
    # `DEFAULT_SEQ_ENCODING_FALLBACK`, so an old corpus and a new one that
    # explicitly used the default list compare equal here rather than
    # spuriously conflicting.
    feature_channel_lists = [
        cfg.get("feature_channels", DEFAULT_FEATURE_CHANNELS) for cfg in configs
    ]
    first_channels = feature_channel_lists[0]
    for i, channels in enumerate(feature_channel_lists[1:], start=1):
        if channels != first_channels:
            raise ValueError(
                f"prepare_config.json mismatch on 'feature_channels': input 0 has "
                f"{first_channels!r}, input {i} has {channels!r}. Merging corpora "
                f"prepared with different feature-channel lists would silently "
                f"misalign the feature tensor -- re-prepare every input with the "
                f"same --feature-channels before merging."
            )

    # Validate consistency on critical fields
    # Resolved, not requested: `feature_start=None` and `feature_start=-5`
    # describe the same window at kmer_context=5, and merging corpora whose
    # feature geometry actually differs is a silent shape/alignment error
    # downstream (issue #189). Old sidecars lack these keys, which compares
    # equal (None == None) rather than warning.
    # (The data-contract keys -- anchor, refine_signal_map, signal_norm,
    # reverse_signal, ... -- raise above and are not repeated here.)
    critical_keys = [
        "motif_reference",
        "feature_start_resolved",
        "feature_end_resolved",
        # Which side of the focus base (if any) has its sequence-branch
        # characters blanked (leech#256). Merging a left-masked corpus with a
        # right-masked or unmasked one silently reintroduces the tRNA-body
        # identity leak this field exists to close -- not at prepare time,
        # but here, one step later.
        "mask_seq_side",
        # Which alignments each corpus used (issue #514 S8). Arrays mean the same
        # either way, but the merged sidecar carries one policy into the model.
        "strand_policy",
    ]
    first = configs[0]
    for i, cfg in enumerate(configs[1:], start=1):
        for key in critical_keys:
            if cfg.get(key) != first.get(key):
                logger.warning(
                    f"prepare_config.json mismatch on '{key}': "
                    f"input 0 has {first.get(key)!r}, input {i} has {cfg.get(key)!r}. "
                    f"Using values from first input."
                )

    # The deployment contract's data facts (issue #514 S14). A molecule
    # disagreement raises: a DNA corpus and an RNA one cannot be one model's
    # inputs. Sample rates are unioned rather than taken from input 0, so a
    # mixed-rate corpus cannot declare one rate it was only partly cut at.
    from leech.deployment import config_molecule, config_sample_rates

    molecules = {config_molecule(cfg) for cfg in contract_inputs}
    if len(molecules - {None}) > 1:
        raise ValueError(
            f"prepare_config.json mismatch on 'molecule': the inputs were prepared from "
            f"{sorted(m for m in molecules if m is not None)} -- one model cannot be trained "
            "on both. Merge corpora of one molecule."
        )
    merged_rates = sorted({r for cfg in configs for r in config_sample_rates(cfg)})

    output_dir.mkdir(parents=True, exist_ok=True)
    first = dict(first)
    if any("sample_rates" in cfg or "chemistry_verification" in cfg for cfg in configs):
        first["sample_rates"] = merged_rates
    if merged_divergence is not None:
        first["label_divergence"] = merged_divergence
    with open(output_dir / "prepare_config.json", "w") as f:
        json.dump(first, f, indent=2)
    logger.info(f"Propagated prepare_config.json to {output_dir}")


def handle_merge_and_split(
    input_chunks: tuple[str, ...],
    output_dir: Path,
    train_split: float = 0.7,
    val_split: float = 0.15,
    seed: int | None = DEFAULT_SEED,
    comparison_spec: Path | None = None,
    split_by: str | None = None,
    holdout_runs: tuple[str, ...] = (),
    allow_single_run_classes: bool = False,
    split_from: Path | None = None,
) -> dict[str, Any]:
    """
    Handle the merge-and-split command logic.

    Args:
        input_chunks: Tuple of input specifications (label=file.npz format or directories)
        output_dir: Output directory for split chunks
        train_split: Fraction of reads for training
        val_split: Fraction of reads for validation
        seed: Random seed for reproducibility
        comparison_spec: Optional TSV file with comparison specifications
        split_by: Optional NPZ field name to split by group instead of by read.
            ``run_id`` holds out whole sequencing runs as the test split.
        holdout_runs: Run ids to hold out as the test split (implies ``run_id``).
        allow_single_run_classes: Let a class with fewer than two runs fall back
            to a read-level split instead of refusing the run-held-out split.
        split_from: Directory of an earlier merge whose train/val/test read
            assignment is reproduced (reads absent from it are dropped).

    Returns:
        Dictionary with merge and split statistics
    """
    from leech.splitting import merge_and_split_chunks, process_comparison_spec
    from leech.splitting.splitter import is_run_split

    if comparison_spec and is_run_split(split_by, holdout_runs):
        raise ValueError("--comparison-spec does not support run-held-out splitting yet")

    if split_from is not None and (comparison_spec or split_by is not None or holdout_runs):
        raise ValueError(
            "--split-from cannot be combined with --comparison-spec, --split-by or --holdout-run"
        )

    # Batch processing mode with comparison spec
    if comparison_spec:
        logger.info("Processing comparisons from spec file")

        # For batch mode, input_chunks should be directories (no label= prefix)
        chunk_dirs = [Path(c) for c in input_chunks]

        result = process_comparison_spec(
            chunk_dirs=chunk_dirs,
            comparison_spec=comparison_spec,
            output_dir=output_dir,
            train_frac=train_split,
            val_frac=val_split,
            seed=seed,
        )

        # Display summary
        _display_batch_results(result, output_dir)
        return result

    # Single comparison mode with label=file syntax
    logger.info("Merging and splitting chunks at read level")

    # Parse and validate inputs
    parsed = _parse_and_validate_inputs(input_chunks)

    # Propagate prepare_config.json sidecar (extract file paths for propagation)
    _all_input_files = _extract_file_paths(parsed)
    _propagate_prepare_config(_all_input_files, output_dir)

    # Multi-class mode (N > 2 unique labels)
    if (
        isinstance(parsed, tuple)
        and len(parsed) == 2
        and isinstance(parsed[1], list)
        and isinstance(parsed[1][0], str)
    ):
        all_files, all_labels = parsed
        logger.info(f"Multi-class mode: {len(set(all_labels))} classes")
        from leech.splitting import merge_and_split_multiclass

        result = merge_and_split_multiclass(
            input_paths=all_files,
            labels=all_labels,
            output_dir=output_dir,
            train_frac=train_split,
            val_frac=val_split,
            seed=seed,
            split_by=split_by,
            holdout_runs=holdout_runs or None,
            allow_single_run_classes=allow_single_run_classes,
            split_from=split_from,
        )
        _display_single_comparison_results(result)
        console.print("[bold green]Multi-class merge and split complete![/bold green]")
        return result

    all_files, relabel_by_file, meta_labels = parsed

    logger.info(
        f"Relabeling for comparison: {meta_labels[0]} = label_int 0, {meta_labels[1]} = label_int 1"
    )

    # Merge and split at read level. relabel_by_file assigns each chunk's
    # class by which -i argument its source file was passed under -- not by
    # matching the file's own stored `labels` value -- so two files whose
    # internal labels happen to coincide still separate correctly (#323).
    split_result = merge_and_split_chunks(
        input_paths=all_files,
        output_dir=output_dir,
        train_frac=train_split,
        val_frac=val_split,
        seed=seed,
        relabel_by_file=relabel_by_file,
        split_by=split_by,
        holdout_runs=holdout_runs or None,
        allow_single_run_classes=allow_single_run_classes,
        split_from=split_from,
    )

    # Type narrowing: result is always a dict when output_dir is provided
    assert isinstance(split_result, dict)
    result = split_result

    # Display statistics
    _display_single_comparison_results(result)

    console.print("[bold green]Merge and split complete![/bold green]")

    return result


def _parse_and_validate_inputs(
    input_chunks: tuple[str, ...],
) -> _ParsedInputs:
    """
    Parse and validate input chunk specifications.

    Args:
        input_chunks: Tuple of label=file.npz specifications

    Returns:
        Tuple of (all_files, relabel_by_file, meta_labels)
        - all_files: List of file paths in order
        - relabel_by_file: ``{path: (label_int, label_str)}``, keyed by input
          file. Group membership is decided by which ``-i`` argument the file
          was passed under -- never by the file's own stored ``labels``
          value -- so two files that were internally prepared with the same
          label (e.g. both ``"Thr"``) but represent different classes of this
          comparison still separate into label_int 0 and 1 (issue #323).
        - meta_labels: Tuple of (meta_label1, meta_label2)

    Raises:
        ValueError: If input format is invalid or not exactly 2 meta-labels
        FileNotFoundError: If any input file doesn't exist
    """
    meta_to_files: dict[str, list[Path]] = {}
    meta_order = []  # Track order for label_int assignment

    for chunk_spec in input_chunks:
        if "=" not in chunk_spec:
            raise ValueError(
                f"Invalid input format: '{chunk_spec}'. "
                "Expected format: label=file.npz (e.g., Ala=ala.npz or basic=lys.npz)"
            )

        meta_label, file_path_str = chunk_spec.split("=", 1)
        meta_label = meta_label.strip()
        file_path = Path(file_path_str.strip())

        if not file_path.exists():
            raise FileNotFoundError(f"Input file not found: {file_path}")

        # Track meta-label order (first appearance)
        if meta_label not in meta_to_files:
            meta_to_files[meta_label] = []
            meta_order.append(meta_label)

        meta_to_files[meta_label].append(file_path)

    # Validate we have at least 2 groups
    if len(meta_to_files) < 2:
        raise ValueError(
            f"Expected at least 2 unique meta-labels, "
            f"got {len(meta_to_files)}: {list(meta_to_files.keys())}"
        )

    # For N > 2 groups, return multi-class format instead of pairwise
    if len(meta_to_files) > 2:
        all_files = []
        all_labels = []
        for meta_label in meta_order:
            for f in meta_to_files[meta_label]:
                all_files.append(f)
                all_labels.append(meta_label)
        return all_files, all_labels

    # Build relabel_by_file: first seen meta-label = 0, second = 1, keyed by
    # the actual file each chunk came from (provenance), not by matching a
    # label value stored inside the file.
    meta1, meta2 = meta_order[0], meta_order[1]
    relabel_by_file: dict[Path, tuple[int, str]] = {}
    for f in meta_to_files[meta1]:
        relabel_by_file[f] = (0, meta1)
    for f in meta_to_files[meta2]:
        relabel_by_file[f] = (1, meta2)

    # Collect all file paths in order
    all_files = meta_to_files[meta1] + meta_to_files[meta2]

    return all_files, relabel_by_file, (meta1, meta2)


def handle_merge_and_split_kfold(
    input_chunks: tuple[str, ...],
    output_dir: Path,
    k_fold: int,
    seed: int | None = DEFAULT_SEED,
) -> dict[str, Any]:
    """
    Handle the merge-and-split command with k-fold cross-validation.

    Args:
        input_chunks: Tuple of input specifications (label=file.npz format)
        output_dir: Output directory for fold splits
        k_fold: Number of folds for cross-validation
        seed: Random seed for reproducibility

    Returns:
        Dictionary with k-fold split statistics
    """
    from leech.splitting import merge_and_kfold_split_chunks

    logger.info(f"Merging and splitting chunks with {k_fold}-fold cross-validation")

    # Parse and validate inputs
    parsed = _parse_and_validate_inputs(input_chunks)

    # Propagate prepare_config.json sidecar
    _all_input_files = _extract_file_paths(parsed)
    _propagate_prepare_config(_all_input_files, output_dir)

    # Multi-class mode (N > 2 unique labels)
    if (
        isinstance(parsed, tuple)
        and len(parsed) == 2
        and isinstance(parsed[1], list)
        and isinstance(parsed[1][0], str)
    ):
        all_files, all_labels = parsed
        logger.info(f"Multi-class {k_fold}-fold mode: {len(set(all_labels))} classes")
        from leech.splitting import merge_and_kfold_split_multiclass

        result = merge_and_kfold_split_multiclass(
            input_paths=all_files,
            labels=all_labels,
            output_dir=output_dir,
            k_fold=k_fold,
            seed=seed,
        )
        _display_kfold_results(result)
        console.print("[bold green]Multi-class k-fold merge and split complete![/bold green]")
        return result

    all_files, relabel_by_file, meta_labels = parsed

    logger.info(
        f"Relabeling for comparison: {meta_labels[0]} = label_int 0, {meta_labels[1]} = label_int 1"
    )

    # Merge and k-fold split at read level. See handle_merge_and_split for why
    # this is provenance-based (relabel_by_file) rather than value-based.
    result = merge_and_kfold_split_chunks(
        input_paths=all_files,
        output_dir=output_dir,
        k_fold=k_fold,
        seed=seed,
        relabel_by_file=relabel_by_file,
    )

    # Display per-fold statistics
    _display_kfold_results(result)

    console.print("[bold green]K-fold merge and split complete![/bold green]")

    return result


def _display_kfold_results(result: dict[str, Any]) -> None:
    """Display results for k-fold cross-validation split."""
    table = Table(
        title=f"{result['k_fold']}-Fold Cross-Validation Split (Read-Level)",
        show_header=True,
        header_style="bold magenta",
    )
    table.add_column("Fold", style="cyan")
    table.add_column("Train", justify="right", style="green")
    table.add_column("Val", justify="right", style="yellow")
    table.add_column("Test", justify="right", style="red")

    for i, fold in enumerate(result["folds"]):
        table.add_row(
            str(i),
            str(fold["n_train"]),
            str(fold["n_val"]),
            str(fold["n_test"]),
        )

    console.print(table)


def _display_single_comparison_results(result: dict[str, Any]) -> None:
    """Display results for a single comparison."""
    table = Table(
        title="Merged Data Split (Read-Level)", show_header=True, header_style="bold magenta"
    )
    table.add_column("Split", style="cyan")
    table.add_column("Chunks", justify="right", style="green")
    table.add_column("Percentage", justify="right", style="yellow")

    n_total = result["n_total"]
    table.add_row("Train", str(result["n_train"]), f"{result['n_train'] / n_total * 100:.1f}%")
    table.add_row("Validation", str(result["n_val"]), f"{result['n_val'] / n_total * 100:.1f}%")
    table.add_row("Test", str(result["n_test"]), f"{result['n_test'] / n_total * 100:.1f}%")
    table.add_row("Total", str(n_total), "100.0%", style="bold")

    console.print(table)


def _display_batch_results(result: dict[str, Any], output_dir: Path) -> None:
    """Display results for batch processing with comparison spec."""
    console.print(f"\n[bold green]Processed {result['n_comparisons']} comparisons:[/bold green]")
    for comp_name, stats in result["comparisons"].items():
        console.print(
            f"  {comp_name}: {stats['n_train']} train, {stats['n_val']} val, {stats['n_test']} test"
        )

    console.print(f"\n[bold green]All comparisons saved to {output_dir}/[/bold green]")

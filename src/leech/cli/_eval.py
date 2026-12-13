"""The ``leech eval`` command group."""

from pathlib import Path

import rich_click as click

from leech.cli._common import WorkflowGroup, cli
from leech.constants import DEFAULT_DEVICE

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
@click.option(
    "--group-by",
    type=click.Choice(["reference_name", "source_group"]),
    default=None,
    help=(
        "Also report metrics per value of this corpus column, under "
        "'group_stratified' in the metrics JSON. Errors if the test corpus lacks "
        "the column."
    ),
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
    group_by,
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
        group_by=group_by,
    )

"""
Command-line interface for leech.

Designed for Snakemake integration with clear input/output paths.

The groups live in one private module each (``_data``, ``_model``, ``_eval``,
``_predict``) and register themselves on the root ``cli`` group in
``_common`` when imported; this module assembles them and keeps every name
that used to live in the single-file ``leech.cli`` importable from here.
"""

from leech.cli._common import DOCS_URL, WorkflowGroup, _resolve_confound_token, cli
from leech.cli._data import data, merge, prepare
from leech.cli._eval import eval, test
from leech.cli._model import (
    benchmark,
    bundle,
    bundle_info,
    calibrate,
    export,
    fetch,
    list_models,
    model,
    optimize,
    release,
    train,
    train_crf,
)
from leech.cli._predict import predict

__all__ = [
    "DOCS_URL",
    "WorkflowGroup",
    "_resolve_confound_token",
    "benchmark",
    "bundle",
    "bundle_info",
    "calibrate",
    "cli",
    "data",
    "eval",
    "export",
    "fetch",
    "list_models",
    "main",
    "merge",
    "model",
    "optimize",
    "predict",
    "prepare",
    "release",
    "test",
    "train",
    "train_crf",
]


def main():
    """Main CLI entry point."""
    cli()


if __name__ == "__main__":
    main()

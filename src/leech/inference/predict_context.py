"""The predict preamble shared by :func:`run_inference` and :func:`run_bundle_inference`.

Both entry points check the model's deployment contract against the data,
resolve one :class:`~leech.inference.helpers.InferenceSpec` from the model's
config plus the caller's arguments, log the strand policy and decide whether
standard ``MM``/``ML`` tags are written. They used to carry two near-identical
copies of that, and a copy that drifts on a default changes predictions
without raising -- so the resolution lives here once.

What legitimately differs between the two paths is passed in explicitly, with
no defaults on anything ``InferenceSpec.from_config`` would otherwise default:
each caller states every value it resolves with.
"""

import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, NamedTuple

from leech.inference.helpers import InferenceSpec, ModTagWriter

logger = logging.getLogger("leech.inference")


class PredictContext(NamedTuple):
    """What :func:`resolve_predict_context` resolves.

    ``spec`` is the single source of truth for every model-derived setting;
    callers must take ``motif``, ``motif_offset``, ``base_justify``,
    ``anchor``, ``reference_fasta`` and ``reverse_signal`` from it rather than
    from their own (CLI-default) arguments.
    """

    spec: InferenceSpec
    #: ``spec.strand_policy == "both"``: reverse-strand alignments are scored.
    include_reverse: bool
    #: The ``MM``/``ML`` writer, or ``None`` when no modification is declared.
    mod_tags: ModTagWriter | None


def check_predict_deployment(
    config: Mapping[str, Any],
    pod5_path: Path | None,
    *,
    recorded_preprocessing: tuple[Mapping[str, Any] | None, str] | None = None,
) -> None:
    """Check the deployment contract (issue #514 S14) before predicting.

    Args:
        config: The model's (or bundle's) config.
        pod5_path: The POD5 to check the model's declared molecule and sample
            rate against; ``None`` skips that check.
        recorded_preprocessing: ``(stored_block, source)`` for a bundle, whose
            stored ``preprocessing`` block must agree with its own config;
            checked first. ``None`` (a single model) skips it.
    """
    from leech.deployment import check_deployment_against_data, check_recorded_preprocessing

    if recorded_preprocessing is not None:
        recorded, source = recorded_preprocessing
        check_recorded_preprocessing(recorded, config, source=source)
    if pod5_path is not None:
        check_deployment_against_data(config, pod5_path)


def resolve_predict_context(
    config: Mapping,
    *,
    model_type: str,
    motif: str | None,
    motif_offset: int,
    base_justify: str,
    anchor: str,
    reference_fasta: Path | None,
    reverse_signal: bool,
    default_refine_scale_iters: int,
    parameter_sources: Mapping[str, bool] | None,
    model_dwell_margin: Callable[[], int],
    base_dir: Path | None,
    strict_model_type: bool = False,
    mod_tags_for: Callable[[InferenceSpec], ModTagWriter | None] = ModTagWriter.for_spec,
    mod_tags_declared_by: str = "the model",
) -> PredictContext:
    """Resolve the :class:`InferenceSpec`, strand policy and ``MM``/``ML`` writer.

    The keyword arguments up to ``base_dir`` (and ``strict_model_type``) are
    passed to :meth:`InferenceSpec.from_config` unchanged. ``mod_tags_for``
    builds the ``MM``/``ML`` writer from the resolved spec (a bundle passes
    :func:`~leech.inference.bundle.bundle_mod_tags`, which also refuses a
    bundle of different binary tasks); ``mod_tags_declared_by`` names the
    declaring party in the log line.
    """
    spec = InferenceSpec.from_config(
        config,
        model_type=model_type,
        motif=motif,
        motif_offset=motif_offset,
        base_justify=base_justify,
        anchor=anchor,
        reference_fasta=reference_fasta,
        reverse_signal=reverse_signal,
        default_refine_scale_iters=default_refine_scale_iters,
        parameter_sources=parameter_sources,
        strict_model_type=strict_model_type,
        model_dwell_margin=model_dwell_margin,
        base_dir=base_dir,
    )
    # Strand policy is the model's (issue #514 S8b): a "both" model sees
    # reverse-strand alignments, oriented into read order on every extraction
    # path; a "forward" one (and every checkpoint predating S8) never does.
    include_reverse = spec.strand_policy == "both"
    logger.info(f"Strand policy (from the model): {spec.strand_policy}")
    # Standard MM/ML only when the model declares what its positive class means
    # as a SAM modification (#514 S13, D10); the class tags are written either way.
    mod_tags = mod_tags_for(spec)
    if mod_tags is not None:
        logger.info(
            f"Writing MM/ML for {mod_tags.mod_base}+{mod_tags.mod_code} "
            f"(declared by {mod_tags_declared_by})"
        )
    return PredictContext(spec=spec, include_reverse=include_reverse, mod_tags=mod_tags)

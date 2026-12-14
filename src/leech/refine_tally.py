"""Signal-map refinement tally and its warn/raise policy, shared by prepare and predict.

Torch-free and import-light so both ``leech.preparation.parallel`` and
``leech.inference.helpers`` can use it without an import cycle (issue #514 S10).
The two commands count the same thing (reads with a focus base that reached
refinement, and how many failed) and apply the same policy; only the wording
differs, so the wording is passed in.
"""

import logging

logger = logging.getLogger("leech.refine_tally")

#: Above this fraction of individual read failures, a run raises instead of
#: finishing with a warning per failure (issue #265). A handful of indels or
#: missing signal near the motif is normal and stays well under this; a run
#: crossing it means something systematic broke (bad config, a corrupted
#: POD5, a dtype mismatch reached on every read) rather than ordinary
#: per-read dropout -- e.g. issue #185's real backend divergence moved ~1% of
#: reads and was treated as a serious bug. 50% is deliberately generous so a
#: legitimately strict motif/config never trips it by accident, while a run
#: this broken cannot masquerade as "0 chunks extracted" plus N warnings in
#: an sbatch log.
#:
#: The fraction is taken over the reads actually ATTEMPTED -- reads the POD5
#: has no signal for are excluded from both the numerator and the denominator
#: (issue #325), since a POD5 pre-filtered to a subset of the BAM is a
#: supported pairing and routinely accounts for most of the BAM.
#:
#: Re-exported as ``leech.preparation.parallel.MAX_FAILED_READ_FRACTION``.
MAX_FAILED_READ_FRACTION = 0.5


def refine_summary(requested: bool, attempted: int, failed: int) -> dict:
    """The refinement outcome dict prepare writes as ``refinement`` and predict reports."""
    return {
        "requested": requested,
        "reads_with_focus": attempted,
        "reads_refine_failed": failed,
        "refine_failed_fraction": (failed / attempted) if attempted else 0.0,
    }


def enforce_refine_policy(
    summary: dict,
    backend: str,
    *,
    command: str,
    focus_noun: str,
    raise_tail: str,
    warn_tail: str,
) -> None:
    """Warn on any refine failure; raise above ``MAX_FAILED_READ_FRACTION``.

    ``command`` ("prepare"/"predict"), ``focus_noun`` ("focus base"/"focus
    position") and the two tails are the per-command wording.
    """
    n_failed = summary["reads_refine_failed"]
    if not summary["requested"] or n_failed == 0:
        return
    total = summary["reads_with_focus"]
    fraction = summary["refine_failed_fraction"]
    if fraction > MAX_FAILED_READ_FRACTION:
        raise RuntimeError(
            f"{command} failed [{backend}]: signal-map refinement failed for {n_failed}/{total} "
            f"reads with a {focus_noun} ({100.0 * fraction:.1f}%), above the "
            f"{100.0 * MAX_FAILED_READ_FRACTION:.0f}% threshold "
            f"(leech.preparation.parallel.MAX_FAILED_READ_FRACTION). {raise_tail}"
        )
    logger.warning(
        f"Signal-map refinement failed for {n_failed}/{total} reads with a {focus_noun} "
        f"({100.0 * fraction:.2f}%) [{backend}]; {warn_tail}"
    )

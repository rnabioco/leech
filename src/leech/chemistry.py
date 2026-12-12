"""Sequencing chemistry presets for ``data prepare`` (issue #148).

Two direct-RNA assumptions used to be library defaults rather than declared
choices: the raw signal is reversed (POD5 stores direct RNA 3'->5'), and base
boundaries are refined against the bundled RNA004 9-mer level table. A DNA user
who missed both flags got reversed signal and RNA-refined boundaries, silently.

``--chemistry`` sets the pair together and makes the table explicit:

====== ================ ================ ===========================
name   reverse_signal   refine_signal    kmer table
====== ================ ================ ===========================
rna004 True             True             bundled (or ``--kmer-table``)
dna-r10 False           False            none; refinement needs ``--kmer-table``
custom as flags         as flags         ``--kmer-table`` if refining
====== ================ ================ ===========================

Omitting ``--chemistry`` keeps the historical RNA004 behaviour so existing runs
produce identical output, but warns when it is the implicit defaults being relied on.
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

CHEMISTRIES = ("rna004", "dna-r10", "custom")

#: Translocation-rate bounds in samples/base, ``(floor, ceiling)``, per chemistry
#: (issue #514, D8). ``floor`` is the fastest read the label-divergence guard
#: assumes for a sample-defined window; ``ceiling`` sizes the default
#: ``--signal-len`` of a base-defined window. RNA004 direct RNA runs ~24-36.
#: DNA is **deliberately absent**: R10.4.1 runs 4-5 kHz at ~400 bases/s, about
#: 10-12 samples/base, so RNA's floor would clear a window that does in fact
#: reach the divergence. Absent means unmeasured, and anything that needs a
#: bound then requires an explicit ``--min-samples-per-base`` /
#: ``--max-samples-per-base`` rather than inheriting RNA's.
SAMPLES_PER_BASE_BOUNDS: dict[str | None, tuple[float, int]] = {
    None: (24.0, 36),  # no --chemistry: the historical direct-RNA defaults
    "rna004": (24.0, 36),
}


def samples_per_base_bounds(chemistry: str | None) -> tuple[float, int] | None:
    """``(floor, ceiling)`` for a chemistry, or ``None`` when none is measured."""
    return SAMPLES_PER_BASE_BOUNDS.get(chemistry)


# (reverse_signal, refine_signal_map) a preset implies; None = caller's choice.
PRESETS: dict[str, tuple[bool | None, bool | None]] = {
    "rna004": (True, True),
    "dna-r10": (False, False),
    "custom": (None, None),
}


def preset_defaults(
    chemistry: str | None,
    reverse_signal: bool,
    refine_signal_map: bool,
    kmer_table: Path | None,
    *,
    reverse_explicit: bool,
    refine_explicit: bool,
) -> tuple[bool, bool]:
    """Fill ``reverse_signal`` / ``refine_signal_map`` from the preset where the
    caller did not state them. Explicit values are kept (and checked later by
    :func:`enforce_chemistry`)."""
    if chemistry is None:
        return reverse_signal, refine_signal_map
    if chemistry not in PRESETS:
        raise ValueError(f"unknown chemistry {chemistry!r}; expected one of {CHEMISTRIES}")
    p_rev, p_ref = PRESETS[chemistry]
    if p_rev is not None and not reverse_explicit:
        reverse_signal = p_rev
    if not refine_explicit:
        if p_ref is not None:
            # A supplied table is an explicit request for refinement on dna-r10.
            refine_signal_map = p_ref or kmer_table is not None
        else:
            refine_signal_map = kmer_table is not None
    return reverse_signal, refine_signal_map


def enforce_chemistry(
    chemistry: str | None,
    reverse_signal: bool,
    refine_signal_map: bool,
    kmer_table: Path | None,
) -> Path | None:
    """Check the settings against the chemistry; return the table to use.

    Raises ``ValueError`` on a contradiction, or when refinement is on and no
    table resolves for a non-RNA chemistry. Returns ``kmer_table`` unchanged
    except that the bundled RNA004 table is filled in for ``rna004`` (and for
    ``None``, with a warning).
    """
    from leech.data import get_kmer_table

    if chemistry is None:
        if refine_signal_map and kmer_table is None:
            logger.warning(
                "No --chemistry given: assuming direct RNA (RNA004) -- signal reversed "
                "and base boundaries refined against the bundled RNA004 9-mer table. "
                "For DNA pass --chemistry dna-r10; to silence this for RNA pass "
                "--chemistry rna004."
            )
            return get_kmer_table()
        if reverse_signal and not refine_signal_map:
            logger.warning(
                "No --chemistry given: signal will be reversed (direct RNA). "
                "For DNA pass --chemistry dna-r10; for RNA pass --chemistry rna004."
            )
        return kmer_table
    if chemistry not in PRESETS:
        raise ValueError(f"unknown chemistry {chemistry!r}; expected one of {CHEMISTRIES}")
    if chemistry == "rna004":
        if not reverse_signal or not refine_signal_map:
            raise ValueError(
                "--chemistry rna004 means reversed signal with refinement; "
                "drop --no-reverse-signal/--no-refine-signal-map or use --chemistry custom"
            )
        return kmer_table if kmer_table is not None else get_kmer_table()
    if chemistry == "dna-r10" and reverse_signal:
        raise ValueError(
            "--chemistry dna-r10 does not reverse the signal; "
            "drop the conflicting setting or use --chemistry custom"
        )
    if refine_signal_map and kmer_table is None:
        raise ValueError(
            f"--chemistry {chemistry} with signal-map refinement requires --kmer-table: "
            "there is no bundled level table for this chemistry (the bundled one is RNA004). "
            "Pass --kmer-table or --no-refine-signal-map."
        )
    return kmer_table

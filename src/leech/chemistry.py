"""Sequencing chemistry presets for ``data prepare`` (issue #148).

Two direct-RNA assumptions used to be library defaults rather than declared
choices: the raw signal is reversed (POD5 stores direct RNA 3'->5'), and base
boundaries are refined against the bundled RNA004 9-mer level table. A DNA user
who missed both flags got reversed signal and RNA-refined boundaries, silently.

``--chemistry`` sets the pair together and makes the table explicit:

======= ================ ================ ====================================
name    reverse_signal   refine_signal    kmer table (center index)
======= ================ ================ ====================================
rna004  True             True             bundled RNA004 (midpoint, 4)
dna-r10 False            True             bundled R10.4.1 400 bps (dominant, 6)
custom  as flags         as flags         ``--kmer-table`` if refining (dominant)
======= ================ ================ ====================================

``dna-r10`` refined nothing until escapepod v0.36.0 fixed the refinement DP
(escapepod-rs#546); since #514 S11 it refines against the bundled DNA table at
the table's dominant base, as Remora and ONT's modbase configs do (D4/D5).

Omitting ``--chemistry`` keeps the historical RNA004 behaviour so existing runs
produce identical output, but warns when it is the implicit defaults being relied
on -- unless the data says it is DNA, which raises (issue #514, D2).

The declared chemistry is then **verified against the data** (:func:`verify_chemistry`):
the POD5 run info (sequencing kit, sample rate, experiment type) and the BAM
header's basecaller model. A contradiction raises; metadata that is absent is
"unverified", logged and recorded, never guessed. The chemistry name is
provenance; the resolved values are the contract (:mod:`leech.contract`).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

CHEMISTRIES = ("rna004", "dna-r10", "custom")  # == REGISTRY plus "custom"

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
    "dna-r10": (False, True),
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
    table resolves (``custom`` has none bundled). Returns ``kmer_table``
    unchanged except that the chemistry's bundled table is filled in for
    ``rna004`` and ``dna-r10`` (and the RNA004 one for ``None``, with a
    warning). Passing one chemistry's bundled table under another raises.
    """
    from leech.data import bundled_kmer_table, bundled_table_chemistry, get_kmer_table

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
    if kmer_table is not None and chemistry in REGISTRY:
        # A bundled table under the other chemistry's name is a mix-up, not a
        # choice: levels from the wrong molecule register at r ~ 0.
        owner = bundled_table_chemistry(Path(kmer_table))
        if owner is not None and owner != chemistry:
            raise ValueError(
                f"--kmer-table {kmer_table} is the bundled {owner} level table, but "
                f"--chemistry is {chemistry}. Drop --kmer-table to use the {chemistry} table."
            )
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
        bundled = bundled_kmer_table(chemistry)
        if bundled is not None:
            return bundled
        raise ValueError(
            f"--chemistry {chemistry} with signal-map refinement requires --kmer-table: "
            "it declares no chemistry, so there is no bundled level table to assume. "
            "Pass --kmer-table or --no-refine-signal-map."
        )
    return kmer_table


def resolve_chemistry_center_idx(
    chemistry: str | None, kmer_table: Path | None, center_idx: int | None
) -> int | None:
    """The k-mer center index a run refines at, before ``resolve_center_idx``.

    An explicit ``center_idx`` always wins. Otherwise (issue #514 D4/S11):
    ``rna004`` and no ``--chemistry`` keep the midpoint (``None``) -- RNA004
    moves to its dominant base only together with a retrain; ``dna-r10`` and
    ``custom`` take the table's dominant base, as Remora does, read by
    escapepod's ``KmerTable.dominant_base`` rather than recomputed here.
    """
    if center_idx is not None and center_idx >= 0:
        return center_idx
    if chemistry not in ("dna-r10", "custom") or kmer_table is None:
        return center_idx
    import escapepod

    return int(escapepod.KmerTable.from_file(str(kmer_table)).dominant_base)


# ---------------------------------------------------------------------------
# Registry and verification against the data (issue #514, S5)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChemistrySpec:
    """What a chemistry's own run metadata looks like."""

    name: str
    molecule: str  # "rna" | "dna"
    kit_pattern: re.Pattern[str]
    experiment_types: frozenset[str]
    sample_rates: frozenset[int]
    model_pattern: re.Pattern[str]


#: Verifiable chemistries. ``custom`` is deliberately absent: it declares nothing.
REGISTRY: dict[str, ChemistrySpec] = {
    "rna004": ChemistrySpec(
        name="rna004",
        molecule="rna",
        kit_pattern=re.compile(r"^sqk-rna004"),
        experiment_types=frozenset({"rna"}),
        sample_rates=frozenset({4000}),
        model_pattern=re.compile(r"^rna004_"),
    ),
    # R10.4.1 E8.2 400 bps simplex: the 4 kHz fixture and dorado v5 (5 kHz).
    # R9.4.1, 260 bps, duplex and RNA002 are out of scope (D9).
    "dna-r10": ChemistrySpec(
        name="dna-r10",
        molecule="dna",
        kit_pattern=re.compile(r"^sqk-[a-z]+114"),
        experiment_types=frozenset({"genomic_dna", "dna", "dna_modbases"}),
        sample_rates=frozenset({4000, 5000}),
        model_pattern=re.compile(r"^dna_r10\.4\.1_"),
    ),
}

_ANY_RNA_KIT = re.compile(r"^sqk-rna")
_ANY_DNA_KIT = re.compile(r"^sqk-(?!rna)[a-z]+\d{3}")


def _molecule_evidence(run, models: set[str]) -> dict[str, str]:
    """``source -> "rna"|"dna"`` for each piece of metadata that says which."""
    evidence: dict[str, str] = {}
    for exp in run.experiment_types:
        if exp == "rna":
            evidence[f"experiment_type={exp}"] = "rna"
        elif "dna" in exp:
            evidence[f"experiment_type={exp}"] = "dna"
    for kit in run.kits:
        if _ANY_RNA_KIT.match(kit):
            evidence[f"sequencing_kit={kit}"] = "rna"
        elif _ANY_DNA_KIT.match(kit):
            evidence[f"sequencing_kit={kit}"] = "dna"
    for model in models:
        if model.startswith("rna"):
            evidence[f"basecaller_model={model}"] = "rna"
        elif model.startswith("dna"):
            evidence[f"basecaller_model={model}"] = "dna"
    return evidence


def verify_chemistry(chemistry: str | None, run, models: set[str]) -> dict:
    """Check a declared chemistry against the run's own metadata.

    Returns a record for ``prepare_config.json``::

        {"status": "verified" | "unverified" | "not_applicable",
         "evidence": {...}, "unverified": [...]}

    Raises ``ValueError`` on a contradiction: the data says the other molecule,
    a k-mer-incompatible basecaller model (R9.4.1 under ``dna-r10``), or a
    sample rate the chemistry does not run at. With no chemistry declared, data
    that says DNA raises too -- the legacy direct-RNA defaults (reversed signal,
    RNA004 table) would otherwise be applied to it without a word (the #148 hole).
    """
    evidence = _molecule_evidence(run, models)
    seen = {
        "sequencing_kit": sorted(run.kits),
        "sample_rate": sorted(run.sample_rates),
        "experiment_type": sorted(run.experiment_types),
        "basecaller_model": sorted(models),
    }
    molecules = set(evidence.values())

    if chemistry is None:
        if molecules == {"dna"}:
            raise ValueError(
                "No --chemistry given, but the data says DNA "
                f"({', '.join(sorted(evidence))}). The implicit defaults are direct RNA "
                "(reversed signal, bundled RNA004 level table); pass --chemistry dna-r10."
            )
        return {"status": "not_applicable", "evidence": seen, "unverified": []}
    if chemistry == "custom" or chemistry not in REGISTRY:
        return {"status": "not_applicable", "evidence": seen, "unverified": []}

    spec = REGISTRY[chemistry]
    wrong = {src: mol for src, mol in evidence.items() if mol != spec.molecule}
    if wrong:
        raise ValueError(
            f"--chemistry {chemistry} contradicts the data: "
            + ", ".join(f"{src} says {mol}" for src, mol in sorted(wrong.items()))
            + f" (expected {spec.molecule}). Declare the chemistry the data was sequenced "
            "with, or --chemistry custom to opt out of verification."
        )
    bad_models = sorted(m for m in models if not spec.model_pattern.match(m))
    if bad_models:
        raise ValueError(
            f"--chemistry {chemistry} contradicts the basecaller model(s) in the BAM header: "
            f"{bad_models} (expected a model matching {spec.model_pattern.pattern})."
        )
    bad_rates = sorted(r for r in run.sample_rates if r not in spec.sample_rates)
    if bad_rates:
        raise ValueError(
            f"--chemistry {chemistry} runs at {sorted(spec.sample_rates)} Hz, but the POD5 "
            f"says {bad_rates} Hz."
        )
    bad_kits = sorted(k for k in run.kits if not spec.kit_pattern.match(k))
    if bad_kits:
        raise ValueError(
            f"--chemistry {chemistry} contradicts the sequencing kit(s) in the POD5: {bad_kits}."
        )

    unverified = [name for name, vals in seen.items() if not vals]
    status = "verified" if not unverified else "unverified"
    if unverified:
        logger.info(
            "--chemistry %s is unverified against: %s (no such metadata in the POD5/BAM).",
            chemistry,
            ", ".join(unverified),
        )
    return {"status": status, "evidence": seen, "unverified": unverified}


def verify_chemistry_against_data(chemistry: str | None, pod5: Path, bam: Path) -> dict:
    """:func:`verify_chemistry` over a POD5 source and a BAM header."""
    from leech.io.run_info import read_basecaller_models, read_run_metadata

    return verify_chemistry(chemistry, read_run_metadata(pod5), read_basecaller_models(bam))


# ---------------------------------------------------------------------------
# The Snakemake pipeline's view of the same contract (issue #514, S12)
# ---------------------------------------------------------------------------

#: Pipeline config keys forwarded to every ``leech data prepare`` rule next to
#: ``chemistry``. Unset (absent or null) renders nothing, so the CLI resolves
#: the value from the chemistry exactly as it does on the command line.
PIPELINE_PREPARE_FLAGS: dict[str, str] = {
    "strand": "--strand",
    "kmer_table": "--kmer-table",
    "kmer_center_idx": "--kmer-center-idx",
    "min_samples_per_base": "--min-samples-per-base",
    "max_samples_per_base": "--max-samples-per-base",
    "focus_positions": "--focus-positions",
    "max_chunks_per_read": "--max-chunks-per-read",
}


def _model_molecule(model: str) -> str | None:
    model = model.lower()
    if model.startswith("dna"):
        return "dna"
    if model.startswith("rna"):
        return "rna"
    return None


def check_pipeline_chemistry(config) -> None:
    """Refuse, at Snakefile parse time, a config the prepare jobs would refuse.

    The pipeline basecalls its own BAMs, so ``base_calling_model`` is the
    basecaller-model evidence ``data prepare`` would later find in the BAM
    header (:func:`verify_chemistry`); checking it here turns a failure hours
    into a run (after basecalling) into one before any job is submitted. Rules:
    an unknown chemistry raises; no ``chemistry`` with a DNA model raises (the
    implicit defaults are direct RNA, D2); a declared chemistry whose pattern the
    model does not match raises; and the resolved strand policy must be one the
    rest of the config can honour (``both`` -- the ``dna-r10`` default -- needs
    ``motif_reference: bam``, since the prepare rules anchor to the reference).
    """
    chemistry = config.get("chemistry") or None
    if chemistry is not None and chemistry not in CHEMISTRIES:
        raise ValueError(
            f"config 'chemistry' must be one of {', '.join(CHEMISTRIES)}; got {chemistry!r}"
        )
    model = str(config.get("base_calling_model") or "").split(",")[0].strip()
    molecule = _model_molecule(model) if model else None
    if chemistry is None and molecule == "dna":
        raise ValueError(
            f"base_calling_model {model!r} is a DNA model but config 'chemistry' is unset, "
            "which means the direct-RNA defaults (reversed signal, RNA004 level table). "
            "Set chemistry: dna-r10."
        )
    if chemistry in REGISTRY and model and not REGISTRY[chemistry].model_pattern.match(model):
        raise ValueError(
            f"config 'chemistry: {chemistry}' contradicts base_calling_model {model!r} "
            f"(expected a model matching {REGISTRY[chemistry].model_pattern.pattern})."
        )

    from leech.io.orientation import resolve_strand_policy, validate_strand_policy

    # The prepare rules never pass --anchor, so it is the CLI default.
    anchor = "reference"
    strand = resolve_strand_policy(config.get("strand") or None, chemistry, anchor=anchor)
    validate_strand_policy(
        strand,
        anchor=anchor,
        motif_reference=config.get("motif_reference", "fasta"),
        motif=config.get("motif"),
    )


def pipeline_prepare_args(config) -> str:
    """``--chemistry`` plus every :data:`PIPELINE_PREPARE_FLAGS` key that is set."""
    parts = []
    chemistry = config.get("chemistry") or None
    if chemistry is not None:
        parts.append(f"--chemistry {chemistry}")
    for key, flag in PIPELINE_PREPARE_FLAGS.items():
        value = config.get(key)
        if value is None or value == "":
            continue
        parts.append(f"{flag} {value}")
    return " ".join(parts)


def pipeline_refiner_lookahead(config) -> int | None:
    """The k-mer lookahead the prepare jobs will run with, or ``None`` (no refiner).

    Resolved the way ``data prepare`` resolves it from what the pipeline
    forwards: the chemistry preset decides whether refinement is on and which
    table it uses (:func:`preset_defaults`, :func:`enforce_chemistry`), and
    ``kmer_center_idx`` the center. Unset, ``rna004``/no chemistry use the
    midpoint; ``dna-r10``/``custom`` use whichever of the midpoint and the
    table's dominant base gives the larger reach, which is exact once those
    chemistries default to the dominant base (#514 S11) and conservative
    before. ``data prepare`` re-checks the window it actually uses.
    """
    from leech.leakage import refiner_lookahead, table_kmer_len

    chemistry = config.get("chemistry") or None
    kmer_table = config.get("kmer_table") or None
    kmer_table = Path(kmer_table) if kmer_table is not None else None
    reverse, refine = preset_defaults(
        chemistry,
        True,
        True,
        kmer_table,
        reverse_explicit=False,
        refine_explicit=False,
    )
    if not refine:
        return None
    if chemistry is None:
        # What enforce_chemistry resolves too, without its run-time warning.
        from leech.data import get_kmer_table

        table = kmer_table if kmer_table is not None else get_kmer_table()
    else:
        table = enforce_chemistry(chemistry, reverse, refine, kmer_table)
    if table is None:
        return None
    kmer_len = table_kmer_len(table)
    center = config.get("kmer_center_idx")
    if center is not None:
        return refiner_lookahead(kmer_len, int(center))
    if chemistry in ("dna-r10", "custom"):
        # Whichever of the midpoint and the table's dominant base leaves more
        # bases to the right: the larger reach, so the pre-flight never clears
        # a window prepare would refuse.
        import escapepod

        dominant = int(escapepod.KmerTable.from_file(str(table)).dominant_base)
        return refiner_lookahead(kmer_len, min(kmer_len // 2, dominant))
    return refiner_lookahead(kmer_len, None)


def pipeline_rate_floor(config) -> float | None:
    """``min_samples_per_base`` from config, else the chemistry's measured floor."""
    value = config.get("min_samples_per_base")
    if value is not None and value != "":
        return float(value)
    bounds = samples_per_base_bounds(config.get("chemistry") or None)
    return bounds[0] if bounds is not None else None

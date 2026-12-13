"""The deployment contract: what a shipped model declares about its inputs (issue #514, S14).

A model leaves leech three ways -- a checkpoint directory, a ``leech model
bundle`` ``.pt``, and an ONNX graph whose sidecar a builder turns into an
escapepod ``waveform_model`` bundle. Each must say four things a runtime needs
before it can score a read, none of which the graph or the weights carry:

================== ============================ ===============================
key                values                       absent means (every older model)
================== ============================ ===============================
``strand_policy``  ``forward`` | ``both``       ``forward``
``molecule``       ``rna`` | ``dna``            ``rna``
``sample_rate``    integer Hz                   unrecorded, not checked
``refine_revision`` ``legacy`` | ``current``    ``legacy``
================== ============================ ===============================

These are exactly the optional keys escapepod v0.37.0 accepts in a bundle's
``waveform_model.preprocessing`` (rnabioco/escapepod-rs#551), with the same
absent-value meanings, so :func:`deployment_preprocessing` is copyable into that
block verbatim. A key escapepod does not accept there must not be added here:
its bundle schema is ``deny_unknown_fields`` and a bundle carrying it fails to
load. Chemistry name and level-table hash travel beside it, in
:func:`deployment_provenance` (names are provenance; resolved values are the
contract, D11).

Every value is **derived from the checkpoint's recorded config** -- what the
corpus was prepared with -- and never from a CLI default: a flag's default is
what the *next* run would do, not what this model saw. A value the config
cannot support is omitted (escapepod then treats it as unrecorded) and the
omission is logged; it is never guessed.

Torch-free on purpose, like :mod:`leech.contract`.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: The keys escapepod (>= 0.37.0) accepts in ``waveform_model.preprocessing``
#: that leech emits. Anything else in that block is refused by the runtime.
PREPROCESSING_KEYS: tuple[str, ...] = (
    "strand_policy",
    "molecule",
    "sample_rate",
    "refine_revision",
)

MOLECULES = ("rna", "dna")

#: What a model that records none of these means: direct RNA, forward strand,
#: legacy refinement frame -- the only configuration before #514.
LEGACY_MOLECULE = "rna"


def molecule_from_evidence(verification: Mapping[str, Any] | None) -> str | None:
    """The molecule a recorded ``chemistry_verification`` block's metadata names.

    ``None`` unless every piece of evidence (kit, experiment type, basecaller
    model) agrees on one molecule. Missing evidence is unknown, never a guess.
    """
    if not verification:
        return None
    seen = verification.get("evidence") or {}
    from leech.chemistry import _molecule_evidence
    from leech.io.run_info import RunMetadata

    run = RunMetadata(
        kits={str(k).lower() for k in seen.get("sequencing_kit") or ()},
        experiment_types={str(e).lower() for e in seen.get("experiment_type") or ()},
    )
    molecules = set(_molecule_evidence(run, set(seen.get("basecaller_model") or ())).values())
    return molecules.pop() if len(molecules) == 1 else None


def resolve_molecule(
    chemistry: str | None, verification: Mapping[str, Any] | None = None
) -> str | None:
    """The molecule a corpus was prepared from.

    A registered chemistry fixes it (``rna004`` -> ``rna``, ``dna-r10`` ->
    ``dna``). No chemistry is the legacy direct-RNA defaults, which prepare
    refuses on data that says DNA, so ``rna``. ``custom`` declares nothing: the
    run's own metadata decides when it is unanimous, otherwise ``None``.
    """
    from leech.chemistry import REGISTRY

    if chemistry is None:
        return LEGACY_MOLECULE
    if chemistry in REGISTRY:
        return REGISTRY[chemistry].molecule
    return molecule_from_evidence(verification)


def resolve_sample_rates(
    verification: Mapping[str, Any] | None,
) -> list[int]:
    """Sample rates (Hz) the POD5 run info reported, sorted; empty = unknown."""
    seen = (verification or {}).get("evidence") or {}
    return sorted({int(r) for r in seen.get("sample_rate") or () if r})


def config_molecule(config: Mapping[str, Any]) -> str | None:
    """A config's recorded ``molecule``, else derived from its chemistry."""
    if "molecule" in config:
        return config.get("molecule")
    return resolve_molecule(config.get("chemistry"), config.get("chemistry_verification"))


def config_sample_rates(config: Mapping[str, Any]) -> list[int]:
    """A config's recorded ``sample_rates``, else its verification evidence."""
    rates = config.get("sample_rates")
    if rates is None:
        return resolve_sample_rates(config.get("chemistry_verification"))
    return sorted({int(r) for r in rates})


def deployment_preprocessing(config: Mapping[str, Any]) -> dict[str, Any]:
    """The ``waveform_model.preprocessing`` keys a model declares (see module doc).

    Raises ``ValueError`` on a recorded value escapepod would refuse -- an
    unknown strand policy or molecule -- rather than shipping a bundle that
    cannot load. Omits ``molecule`` when it cannot be resolved and
    ``sample_rate`` when the corpus recorded none or more than one, logging why.
    """
    from leech.contract import contract_view
    from leech.io.orientation import STRAND_POLICIES

    out: dict[str, Any] = {}

    strand = config.get("strand_policy") or "forward"
    if strand not in STRAND_POLICIES:
        raise ValueError(
            f"model config records strand_policy={strand!r}; expected one of {STRAND_POLICIES}"
        )
    out["strand_policy"] = strand

    molecule = config_molecule(config)
    if molecule is None:
        logger.warning(
            "This model's molecule is unrecorded (chemistry %r with no unanimous run "
            "metadata); 'molecule' is omitted, which escapepod reads as 'rna'.",
            config.get("chemistry"),
        )
    elif molecule not in MOLECULES:
        raise ValueError(f"model config records molecule={molecule!r}; expected one of {MOLECULES}")
    else:
        out["molecule"] = molecule

    rates = config_sample_rates(config)
    if len(rates) == 1:
        out["sample_rate"] = rates[0]
    elif rates:
        logger.warning(
            "This model's corpus spans sample rates %s Hz; 'sample_rate' is omitted "
            "(unchecked at runtime) because a bundle declares one.",
            rates,
        )
    else:
        logger.info("This model's corpus recorded no sample rate; 'sample_rate' is omitted.")

    out["refine_revision"] = contract_view(config)["refine_revision"] or (
        config.get("refine_revision") or "legacy"
    )
    return out


def deployment_provenance(config: Mapping[str, Any]) -> dict[str, Any]:
    """What travels beside the preprocessing keys: names and hashes, not rules."""
    from leech.contract import contract_view

    view = contract_view(config)
    return {
        "chemistry": config.get("chemistry"),
        "kmer_table_sha256": view["kmer_table_sha256"],
        "refine_kmer_center_idx": view["refine_kmer_center_idx"],
        "sample_rates": config_sample_rates(config),
        "escapepod_version": config.get("escapepod_version"),
    }


def check_deployment_against_data(config: Mapping[str, Any], pod5_path: str | Path) -> dict:
    """Check a model's declared molecule and sample rate against a POD5's run info.

    The same two checks escapepod applies to a bundle (escapepod-rs#551):

    * a recorded ``sample_rate`` that differs from any run's rate raises;
    * a ``molecule`` the run's kit or experiment type positively contradicts
      raises. A model that records no chemistry and no molecule (every model
      before #514) is legacy direct RNA, *unverified*: a contradiction then
      warns instead, since nothing in the model declared otherwise.

    Metadata the POD5 lacks is reported as unverified, never guessed. Returns
    ``{"status": "verified"|"unverified", "unverified": [...]}``.
    """
    from leech.chemistry import _molecule_evidence
    from leech.io.run_info import read_run_metadata

    declared = "molecule" in config or config.get("chemistry") is not None
    prep = deployment_preprocessing(config)
    run = read_run_metadata(Path(pod5_path))
    unverified: list[str] = []

    want_rate = prep.get("sample_rate")
    if want_rate is None:
        unverified.append("sample_rate (model records none)")
    elif not run.sample_rates:
        unverified.append("sample_rate (POD5 records none)")
    else:
        bad = sorted(r for r in run.sample_rates if r != want_rate)
        if bad:
            raise ValueError(
                f"This model was trained on {want_rate} Hz data, but {pod5_path} was "
                f"sampled at {bad} Hz. Sample-defined windows and dwell features are "
                "rate-specific; refusing to score it."
            )

    molecule = prep.get("molecule")
    evidence = _molecule_evidence(run, set())
    wrong = {src: mol for src, mol in evidence.items() if mol != molecule}
    if molecule is None:
        unverified.append("molecule (model records none)")
    elif not evidence:
        unverified.append("molecule (POD5 records no kit or experiment type)")
    elif wrong:
        msg = (
            f"This model is {molecule.upper()} ("
            + ("declared" if declared else "unrecorded; legacy = direct RNA, unverified")
            + f"), but {pod5_path} says "
            + ", ".join(f"{src} -> {mol}" for src, mol in sorted(wrong.items()))
            + "."
        )
        if declared:
            raise ValueError(msg + " Refusing to score it.")
        logger.warning(msg)
        unverified.append("molecule (model records none; legacy RNA assumed)")
    elif not declared:
        unverified.append("molecule (model records none; legacy RNA assumed)")

    if unverified:
        logger.info("Model vs data is unverified for: %s", "; ".join(unverified))
    return {"status": "unverified" if unverified else "verified", "unverified": unverified}


def check_recorded_preprocessing(
    recorded: Mapping[str, Any] | None, config: Mapping[str, Any], *, source: str = "bundle"
) -> None:
    """Validate a bundle's stored ``preprocessing`` block against its own config.

    ``None`` (a bundle written before #514 S14) is legacy direct RNA, forward
    strand, legacy frame, rate unrecorded -- logged, not refused. A stored block
    with an unknown key or value, or one that disagrees with what the bundle's
    config derives, raises: the two are one statement written twice, and a
    disagreement means one of them was edited.
    """
    from leech.io.orientation import STRAND_POLICIES

    if recorded is None:
        logger.info(
            "%s records no deployment contract (written before leech #514 S14): read as "
            "legacy direct RNA, forward strand, legacy refinement frame, sample rate "
            "unverified.",
            source,
        )
        return
    unknown = sorted(set(recorded) - set(PREPROCESSING_KEYS))
    if unknown:
        raise ValueError(f"{source} preprocessing has unknown key(s) {unknown}")
    allowed = {
        "strand_policy": STRAND_POLICIES,
        "molecule": MOLECULES,
        "refine_revision": ("legacy", "current"),
    }
    for key, values in allowed.items():
        if key in recorded and recorded[key] not in values:
            raise ValueError(
                f"{source} preprocessing.{key} is {recorded[key]!r}; expected one of {values}"
            )
    rate = recorded.get("sample_rate")
    if rate is not None and (not isinstance(rate, int) or isinstance(rate, bool) or rate <= 0):
        raise ValueError(f"{source} preprocessing.sample_rate is {rate!r}; expected a rate in Hz")
    derived = deployment_preprocessing(config)
    diffs = [
        f"{k}: stored {recorded.get(k)!r}, config says {derived.get(k)!r}"
        for k in PREPROCESSING_KEYS
        if recorded.get(k) != derived.get(k)
    ]
    if diffs:
        raise ValueError(
            f"{source} preprocessing block contradicts its own config ({'; '.join(diffs)}); "
            "one of them was edited. Rebuild the bundle."
        )

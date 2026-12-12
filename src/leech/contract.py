"""The data contract: what a corpus's arrays mean, as comparable values (issue #514, S1).

A corpus is a function of how its reads were prepared. Seven of those choices
change what the numbers in every chunk *are* -- not how the run was labelled or
which reads were kept -- so two corpora that disagree on any of them cannot be
concatenated, and a checkpoint trained on one cannot score the other:

====================== =====================================================
``reverse_signal``      whether the signal was flipped (direct RNA is 3'->5')
``signal_norm``         normalisation method
``anchor``              reference vs basecall coordinates for the base map
``refine_signal_map``   whether boundaries were refined (and level channels exist)
``refine_scale_iters``  refinement rescale iterations (-1 = none)
``refine_half_bandwidth`` refinement DP band
``refine_kmer_center_idx`` which base of a k-mer window a level is attributed to
``kmer_table_sha256``   which level table
====================== =====================================================

Chemistry names (``rna004``, ``dna-r10``) are provenance; these resolved values
are the contract (D11 of #514). :func:`contract_view` is the one function that
turns a ``prepare_config.json`` / ``config.json`` mapping into the comparable
view, and :func:`check_contracts` is the one place a disagreement raises.

Torch-free on purpose: the merge step and the Snakefile import it.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

logger = logging.getLogger(__name__)

CONTRACT_KEYS: tuple[str, ...] = (
    "reverse_signal",
    "signal_norm",
    "anchor",
    "refine_signal_map",
    "refine_scale_iters",
    "refine_half_bandwidth",
    "refine_kmer_center_idx",
    "kmer_table_sha256",
)

#: Keys that only mean something when refinement is on. A corpus prepared with
#: ``--no-refine-signal-map`` has no refiner at all, so the values its sidecar
#: carries for these are defaults nobody used and must not conflict.
_REFINEMENT_ONLY = (
    "refine_scale_iters",
    "refine_half_bandwidth",
    "refine_kmer_center_idx",
    "kmer_table_sha256",
)

#: What a sidecar that predates a key meant. Direct RNA with the bundled table:
#: the only configuration that existed before ``--chemistry`` (issue #148).
_LEGACY_DEFAULTS: dict[str, Any] = {
    "reverse_signal": True,
    "signal_norm": "median_mad",
    "anchor": "reference",
    "refine_signal_map": True,
    "refine_scale_iters": 2,
    "refine_half_bandwidth": 5,
    "refine_kmer_center_idx": -1,
    "kmer_table_sha256": None,
}

#: ``refine_kmer_center_idx == -1`` is readable only from a legacy sidecar: the
#: refiner then used ``kmer_len // 2`` and every legacy table was a 9-mer.
LEGACY_MIDPOINT_CENTER = 4


def contract_view(config: Mapping[str, Any]) -> dict[str, Any]:
    """The comparable view of a sidecar / model config.

    Absent keys take the legacy value; refinement-only keys collapse to ``None``
    when refinement is off; a legacy ``-1`` center is resolved to the 9-mer
    midpoint. ``kmer_table_sha256`` stays ``None`` when unknown -- unknown is
    "unverified", never a guess (see :func:`check_contracts`).
    """
    view = {k: config.get(k, _LEGACY_DEFAULTS[k]) for k in CONTRACT_KEYS}
    # An explicit null is the writer's "not applicable" (e.g. no pa_* values).
    for k in ("reverse_signal", "signal_norm", "anchor", "refine_signal_map"):
        if view[k] is None:
            view[k] = _LEGACY_DEFAULTS[k]
    view["reverse_signal"] = bool(view["reverse_signal"])
    view["refine_signal_map"] = bool(view["refine_signal_map"])
    if not view["refine_signal_map"]:
        for k in _REFINEMENT_ONLY:
            view[k] = None
        return view
    for k in ("refine_scale_iters", "refine_half_bandwidth", "refine_kmer_center_idx"):
        view[k] = int(view[k] if view[k] is not None else _LEGACY_DEFAULTS[k])
    if view["refine_kmer_center_idx"] < 0:
        view["refine_kmer_center_idx"] = LEGACY_MIDPOINT_CENTER
    return view


def contract_mismatches(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[tuple[str, Any, Any]]:
    """``(key, a_value, b_value)`` for every contract key on which two configs
    disagree. An unknown table hash on either side is not a disagreement."""
    va, vb = contract_view(a), contract_view(b)
    out = []
    for k in CONTRACT_KEYS:
        if va[k] == vb[k]:
            continue
        if k == "kmer_table_sha256" and (va[k] is None or vb[k] is None):
            continue
        out.append((k, va[k], vb[k]))
    return out


def check_contracts(configs: Sequence[Mapping[str, Any]], *, what: str = "inputs") -> None:
    """Raise ``ValueError`` if any config disagrees with the first on a contract key.

    The message names every disagreeing key and both values: a silent merge of
    differently-prepared corpora trains, converges and scores a signal that
    means different things in different rows.
    """
    if len(configs) < 2:
        return
    first = configs[0]
    problems: list[str] = []
    for i, cfg in enumerate(configs[1:], start=1):
        for key, a, b in contract_mismatches(first, cfg):
            problems.append(f"'{key}': {what} 0 has {a!r}, {what} {i} has {b!r}")
    if problems:
        raise ValueError(
            "prepare_config.json contract mismatch -- these corpora were prepared so that "
            "their arrays mean different things and cannot be merged: "
            + "; ".join(problems)
            + ". Re-prepare every input with the same settings (chemistry names are "
            "provenance; the resolved values are the contract)."
        )


def level_channels_available(config: Mapping[str, Any]) -> bool:
    """Whether a corpus prepared with ``config`` carries level-derived channels
    (``kmer_expected``/``kmer_residual``/``kmer_residual_abs`` and the signal
    residual). They exist exactly when a level table drove refinement."""
    return bool(contract_view(config)["refine_signal_map"])


def check_level_channels(requested: Sequence[str] | None, config: Mapping[str, Any]) -> None:
    """Refuse a channel selection that needs level channels on a corpus without them.

    ``requested`` is an explicit ``--feature-channels`` selection (``None`` = the
    corpus's own list, which cannot ask for rows it does not have).
    """
    if not requested:
        return
    from leech.constants import KMER_RESIDUAL_FEATURE_CHANNELS

    needed = [c for c in requested if c in KMER_RESIDUAL_FEATURE_CHANNELS]
    if needed and not level_channels_available(config):
        raise ValueError(
            f"feature channel(s) {needed} need a k-mer level table, but this corpus was "
            "prepared without signal-map refinement (no level table: refine_signal_map is "
            "false in its prepare_config.json), so those rows do not exist. Drop them from "
            "--feature-channels, or re-prepare with a level table."
        )

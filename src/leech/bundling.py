"""Model bundling: package multiple trained models into versioned .pt files."""

import hashlib
import json
import logging
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import torch
import torch.nn as nn

import leech
from leech.model_loading import (
    _architecture_config,
    _instantiate_model,
    _migrate_state_dict_keys,
    resolve_dwell_template_path,
    strip_compile_prefix,
)

logger = logging.getLogger("leech.bundling")

# Corpus-derived stats (--standardize-features, #283) legitimately differ in
# VALUE between pairwise/one-vs-all bundle members even when every other
# architecture hyperparameter is identical: each pair trains on a different
# label-pair subset of the corpus, so its frozen feature_mean/feature_std are
# computed from different rows. _validate_arch_match below compares by length
# (present/absent + shape) instead of by value for exactly these two fields --
# that still catches a real mismatch (one model standardized, the other not,
# or a different num_features) without rejecting two models that only
# disagree on which numbers a shared layer was frozen at. The VALUES used to
# construct each model still come from ref_arch_config (needed only to get
# AffineStandardize's buffer shape right); load_state_dict always overwrites
# those buffers with the pair's own trained numbers afterward, so which
# config supplied the construction-time numbers never matters.
_CORPUS_DERIVED_ARCH_FIELDS = ("feature_mean", "feature_std")


def _arch_config_for_comparison(arch_config: dict) -> dict:
    """``arch_config`` with corpus-derived stat fields reduced to a length.

    Never used to instantiate a model -- only to compare two configs for
    architecture equality without rejecting legitimate per-corpus value
    differences. See ``_CORPUS_DERIVED_ARCH_FIELDS``.
    """
    normalized = dict(arch_config)
    for field in _CORPUS_DERIVED_ARCH_FIELDS:
        value = normalized.get(field)
        normalized[field] = len(value) if value is not None else None
    return normalized


def _load_config(model_dir: Path) -> tuple[dict, dict]:
    """Load ``config.json`` and return ``(full_config, arch_config)``."""
    config_path = Path(model_dir) / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path) as f:
        full_config = json.load(f)
    return full_config, _architecture_config(full_config)


def _load_checkpoint(model_dir: Path) -> dict:
    """Load ``model_best.pt`` from ``model_dir``."""
    checkpoint_path = Path(model_dir) / "model_best.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    return torch.load(checkpoint_path, map_location="cpu", weights_only=False)


def _clean_state_dict(checkpoint: dict) -> dict:
    """Strip ``_orig_mod.`` prefix from compile and migrate legacy keys."""
    state_dict = checkpoint["model_state_dict"]
    state_dict = strip_compile_prefix(state_dict)
    return _migrate_state_dict_keys(state_dict)


def _load_model_for_bundling(model_dir: Path, arch_config: dict) -> tuple[nn.Module, dict, dict]:
    """Instantiate a model with migrated state_dict. Returns ``(model, state_dict, checkpoint)``."""
    checkpoint = _load_checkpoint(model_dir)
    state_dict = _clean_state_dict(checkpoint)
    model = _instantiate_model(arch_config)
    model.load_state_dict(state_dict)
    return model, state_dict, checkpoint


def _reference_arch_config(
    model_dirs: dict[str, Path],
) -> tuple[list[str], dict, dict, str]:
    """Load first model's config as reference. Returns ``(sorted_pairs, ref_full, ref_arch, architecture)``."""
    if not model_dirs:
        raise ValueError("model_dirs must not be empty")
    pairs = sorted(model_dirs.keys())
    ref_full_config, ref_arch_config = _load_config(model_dirs[pairs[0]])
    return pairs, ref_full_config, ref_arch_config, ref_full_config["model_name"]


def _validate_arch_match(
    model_dir: Path, pair: str, ref_arch_config: dict, ref_full_config: dict | None = None
) -> dict:
    """Load pair's config and verify its arch config matches the reference.

    With ``ref_full_config``, the members must also agree on the data contract
    and the strand policy (issue #514, D11/S8b): a bundle is scored through one
    extraction, so a member trained on differently prepared reads would be fed
    arrays that mean something else.
    """
    pair_full_config, pair_arch_config = _load_config(model_dir)
    if ref_full_config is not None:
        from leech.contract import check_contracts

        check_contracts([ref_full_config, pair_full_config], what=f"bundle member ({pair} vs ref)")
        ref_policy = ref_full_config.get("strand_policy") or "forward"
        policy = pair_full_config.get("strand_policy") or "forward"
        if policy != ref_policy:
            raise ValueError(
                f"Bundle member {pair} was trained with strand_policy {policy!r}, the "
                f"reference member with {ref_policy!r}; a bundle applies one policy."
            )
        # The rest of the deployment contract (issue #514 S14): a bundle
        # declares one molecule, one sample rate and one refinement frame.
        from leech.deployment import deployment_preprocessing

        ref_prep = deployment_preprocessing(ref_full_config)
        prep = deployment_preprocessing(pair_full_config)
        diffs = [
            f"{k}: {prep.get(k)!r} vs {ref_prep.get(k)!r}"
            for k in sorted(set(prep) | set(ref_prep))
            if prep.get(k) != ref_prep.get(k)
        ]
        if diffs:
            raise ValueError(
                f"Bundle member {pair} disagrees with the reference member on the "
                f"deployment contract ({'; '.join(diffs)}); a bundle declares one."
            )
        # The SAM modification declaration (#514 S13): bundle predict writes
        # one MM/ML declaration, from the bundle config, so every member must
        # make the same one -- or none. Checked by name here; the generic
        # architecture comparison below would also differ, but say less.
        decl = (pair_full_config.get("mod_code"), pair_full_config.get("mod_canonical_base"))
        ref_decl = (ref_full_config.get("mod_code"), ref_full_config.get("mod_canonical_base"))
        if decl != ref_decl:

            def _show(d: tuple) -> str:
                return f"{d[1]}+{d[0]}" if any(d) else "none"

            raise ValueError(
                f"Bundle member {pair} declares modification {_show(decl)}, the reference "
                f"member {_show(ref_decl)}; a bundle writes one MM/ML declaration. "
                f"Retrain with matching --mod-code/--mod-base, or bundle them separately."
            )
    if _arch_config_for_comparison(pair_arch_config) != _arch_config_for_comparison(
        ref_arch_config
    ):
        raise ValueError(
            f"Architecture config mismatch for {pair}. "
            f"Expected {ref_arch_config}, got {pair_arch_config}"
        )
    return pair_full_config


def _pair_labels(pair: str, full_config: dict) -> list[str] | None:
    """Return ``[negative_class, positive_class]`` for a pairwise model.

    Ordered by the integer label the model was trained against, so callers never
    have to recover class names by splitting the pair string — which is ambiguous
    whenever a class name itself contains an underscore.

    Returns None when the config predates ``label_map`` or isn't binary.
    """
    label_map = full_config.get("label_map")
    if not isinstance(label_map, dict) or len(label_map) != 2:
        return None
    try:
        ordered = sorted(label_map.items(), key=lambda kv: int(kv[1]))
    except (TypeError, ValueError):
        logger.warning(f"{pair}: label_map has non-integer labels, skipping pair_labels")
        return None
    return [str(name) for name, _ in ordered]


def _collect_pair_labels(pairs: list[str], configs: dict[str, dict]) -> dict[str, list[str]]:
    """Build the ``pair_labels`` metadata map, omitting pairs we can't resolve."""
    resolved = {}
    for pair in pairs:
        labels = _pair_labels(pair, configs.get(pair, {}))
        if labels is not None:
            resolved[pair] = labels
    missing = [p for p in pairs if p not in resolved]
    if missing:
        logger.warning(
            f"No label_map for {len(missing)} of {len(pairs)} models "
            f"(e.g. {missing[0]}); aggregation will fall back to splitting the "
            "pair name on '_' for those."
        )
    return resolved


def _atomic_save(obj: object, output_path: Path) -> Path:
    """Save ``obj`` to ``output_path`` atomically via a sibling temp file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path_str = tempfile.mkstemp(dir=output_path.parent, suffix=".pt.tmp")
    tmp_path = Path(tmp_path_str)
    # BaseException so KeyboardInterrupt/SystemExit also clean up the temp file.
    success = False
    try:
        os.close(fd)
        torch.save(obj, tmp_path)
        tmp_path.replace(output_path)
        success = True
    finally:
        if not success:
            tmp_path.unlink(missing_ok=True)
    return output_path


def _load_dwell_template_bytes(config: dict, base_dir: Path) -> tuple[bytes | None, str | None]:
    """Read the dwell-template TSV a bundle's source checkpoint depends on.

    Resolves the config's recorded ``dwell_template_table`` against the
    source checkpoint directory via
    :func:`leech.model_loading.resolve_dwell_template_path`, so the bundle
    can embed its own copy (issue #369) instead of depending on that
    checkpoint directory -- or the CWD -- still existing at inference time.

    Returns ``(None, None)`` when the config has no ``dwell_template_table``.
    Propagates ``FileNotFoundError`` when it has one but the file can't be
    found: a checkpoint that depends on a dwell template and a bundle that
    silently ships without it is exactly the kind of gap this issue exists
    to close, so this fails loudly rather than producing a bundle that will
    only fail later, at inference, with a channel-count mismatch that names
    neither the checkpoint nor the missing table.
    """
    if not config.get("dwell_template_table"):
        return None, None
    table_path = resolve_dwell_template_path(config, base_dir)
    if table_path is None:
        return None, None
    data = table_path.read_bytes()
    return data, hashlib.sha256(data).hexdigest()


def _bundle_metadata_base(architecture: str, version: str, full_config: dict) -> dict:
    """Common metadata keys shared across every bundle format.

    Includes the deployment contract (issue #514 S14) from the reference
    member's recorded config: ``preprocessing`` (the keys escapepod accepts in
    ``waveform_model.preprocessing``) and ``deployment_provenance``. Members
    already agree on it (:func:`_validate_arch_match`). A bundle written before
    S14 carries neither and is read as legacy direct RNA. ``escpod_blockers``
    lists the settings that make these models not deployable to escapepod
    (issue #561); ``leech predict`` supports them, so the bundle is still written.
    """
    from leech.deployment import (
        deployment_preprocessing,
        deployment_provenance,
        escpod_blockers,
        warn_escpod_blockers,
    )

    blockers = escpod_blockers(full_config)
    warn_escpod_blockers(blockers, what="This bundle")
    return {
        "bundle_version": version,
        "architecture": architecture,
        "created_at": datetime.now(UTC).isoformat(),
        "leech_version": leech.__version__,
        "git_commit": leech._get_git_revision(),
        "preprocessing": deployment_preprocessing(full_config),
        "deployment_provenance": deployment_provenance(full_config),
        "escpod_blockers": blockers,
    }


def create_bundle(
    model_dirs: dict[str, Path],
    output_path: Path,
    comparison_type: str,
    version: str,
) -> Path:
    """
    Bundle multiple trained models into a single versioned file.

    Args:
        model_dirs: Mapping of pair name -> model directory (with config.json and model_best.pt)
        output_path: Output .pt file path
        comparison_type: "pairwise" or "one_vs_all"
        version: Semantic version string (e.g., "0.1.0-alpha.1")

    Returns:
        Path to the saved bundle file

    Raises:
        FileNotFoundError: If config.json or model_best.pt missing in any dir
        ValueError: If architecture configs don't match across models
    """
    pairs, ref_full_config, ref_arch_config, architecture = _reference_arch_config(model_dirs)

    models_dict: dict[str, dict] = {}
    pair_configs: dict[str, dict] = {}
    for pair in pairs:
        model_dir = Path(model_dirs[pair])
        pair_configs[pair] = _validate_arch_match(model_dir, pair, ref_arch_config, ref_full_config)
        checkpoint = _load_checkpoint(model_dir)

        model_entry = {
            "state_dict": checkpoint["model_state_dict"],
            "best_val_acc": checkpoint.get("best_val_acc"),
            "best_epoch": checkpoint.get("best_epoch"),
        }

        platt_path = model_dir / "platt.json"
        if platt_path.exists():
            with open(platt_path) as f:
                platt_data = json.load(f)
            model_entry["platt_a"] = platt_data["platt_a"]
            model_entry["platt_b"] = platt_data["platt_b"]
            logger.info(
                f"{pair}: platt a={platt_data['platt_a']:.4f}, b={platt_data['platt_b']:.4f}"
            )

        models_dict[pair] = model_entry

    dwell_template_table_bytes, dwell_template_table_sha256 = _load_dwell_template_bytes(
        ref_arch_config, Path(model_dirs[pairs[0]])
    )

    bundle = {
        "metadata": {
            "format_version": 1,
            **_bundle_metadata_base(architecture, version, ref_full_config),
            "comparison_type": comparison_type,
            "num_models": len(models_dict),
            "pairs": pairs,
            "pair_labels": _collect_pair_labels(pairs, pair_configs),
            **(
                {"dwell_template_table_sha256": dwell_template_table_sha256}
                if dwell_template_table_bytes is not None
                else {}
            ),
        },
        "config": ref_arch_config,
        "models": models_dict,
    }
    if dwell_template_table_bytes is not None:
        bundle["dwell_template_table_bytes"] = dwell_template_table_bytes

    output_path = _atomic_save(bundle, output_path)
    logger.info(f"Bundle saved to {output_path} ({len(models_dict)} models, version {version})")
    return output_path


def create_multiclass_bundle(
    model_dir: Path,
    output_path: Path,
    version: str,
) -> Path:
    """Bundle a single multiclass model into a versioned .pt file.

    Args:
        model_dir: Directory with config.json and model_best.pt
        output_path: Output .pt file path
        version: Semantic version string

    Returns:
        Path to the saved bundle file
    """
    model_dir = Path(model_dir)
    full_config, arch_config = _load_config(model_dir)
    architecture = full_config["model_name"]
    label_map = full_config.get("label_map", {})
    num_classes = full_config.get("num_out", len(label_map))

    checkpoint = _load_checkpoint(model_dir)

    model_entry: dict = {
        "state_dict": checkpoint["model_state_dict"],
        "best_val_acc": checkpoint.get("best_val_acc"),
        "best_epoch": checkpoint.get("best_epoch"),
    }

    # Include CL regression head if present
    if checkpoint.get("cl_regression_head_state_dict") is not None:
        model_entry["cl_regression_head_state_dict"] = checkpoint["cl_regression_head_state_dict"]
        logger.info("CL regression head included in multiclass bundle")

    # Include calibration only if it improved ECE
    from leech.calibration import load_calibration

    cal_params = load_calibration(model_dir)
    if cal_params is not None:
        ece_before = cal_params.get("ece_before", 1.0)
        ece_after = cal_params.get("ece_after", 0.0)
        if ece_after < ece_before:
            model_entry["calibration"] = cal_params
            cal_method = cal_params.get("method", "unknown")
            logger.info(f"Calibration ({cal_method}): ECE {ece_before:.4f} -> {ece_after:.4f}")
        else:
            cal_method = cal_params.get("method", "unknown")
            logger.info(
                f"Skipping calibration ({cal_method}, ECE {ece_before:.4f} -> {ece_after:.4f}, no improvement)"
            )

    dwell_template_table_bytes, dwell_template_table_sha256 = _load_dwell_template_bytes(
        arch_config, model_dir
    )

    bundle = {
        "metadata": {
            "format_version": 1,
            **_bundle_metadata_base(architecture, version, full_config),
            "comparison_type": "multiclass",
            "num_models": 1,
            "num_classes": num_classes,
            "label_map": label_map,
            "pairs": sorted(label_map.keys()),
            "cl_regression": full_config.get("cl_regression", False),
            **(
                {"dwell_template_table_sha256": dwell_template_table_sha256}
                if dwell_template_table_bytes is not None
                else {}
            ),
        },
        "config": arch_config,
        "model": model_entry,
    }
    if dwell_template_table_bytes is not None:
        bundle["dwell_template_table_bytes"] = dwell_template_table_bytes

    output_path = _atomic_save(bundle, output_path)
    logger.info(
        f"Multiclass bundle saved to {output_path} ({num_classes} classes, version {version})"
    )
    return output_path


def load_model_from_multiclass_bundle(
    bundle_path: Path,
    device: str = "cuda",
    bundle_data: dict | None = None,
) -> tuple[nn.Module, dict]:
    """Load the multiclass model from a bundle file.

    Args:
        bundle_path: Path to multiclass bundle .pt file
        device: Device to load model on
        bundle_data: Pre-loaded bundle dict (avoids double torch.load)

    Returns:
        Tuple of (model, config_dict) with label_map/num_out merged into config
    """
    bundle = bundle_data or torch.load(bundle_path, map_location="cpu", weights_only=False)
    config = bundle["config"]
    metadata = bundle["metadata"]
    model_data = bundle["model"]

    # Merge multiclass metadata into config for run_inference
    config["label_map"] = metadata.get("label_map", {})
    config["num_out"] = metadata.get("num_classes", len(config["label_map"]))

    # Extract calibration params
    if "calibration" in model_data:
        config["calibration"] = model_data["calibration"]

    model = _instantiate_model(config)
    state_dict = model_data["state_dict"]
    state_dict = strip_compile_prefix(state_dict)
    state_dict = _migrate_state_dict_keys(state_dict)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    # Pass CL regression head state dict through config for inference setup
    if model_data.get("cl_regression_head_state_dict") is not None:
        config["cl_regression"] = True
        config["cl_regression_head_state_dict"] = model_data["cl_regression_head_state_dict"]

    return model, config


def create_torchscript_bundle(
    model_dirs: dict[str, Path],
    output_path: Path,
    comparison_type: str,
    version: str,
) -> Path:
    """Bundle multiple trained models as TorchScript into a single versioned file.

    Like :func:`create_bundle` but stores traced model bytes instead of raw
    state dicts.  The resulting bundle is loadable without the leech model
    registry — each pair is a self-contained TorchScript graph.

    Args:
        model_dirs: Mapping of pair name -> model directory
        output_path: Output .pt file path
        comparison_type: "pairwise" or "one_vs_all"
        version: Semantic version string

    Returns:
        Path to the saved bundle file
    """
    from leech.model_export import export_model, serialize_exported_model
    from leech.models import requires_features as _requires_features

    pairs, ref_full_config, ref_arch_config, architecture = _reference_arch_config(model_dirs)
    requires_features = _requires_features(architecture)

    models_dict: dict[str, dict] = {}
    pair_configs: dict[str, dict] = {}
    for pair in pairs:
        model_dir = Path(model_dirs[pair])
        pair_configs[pair] = _validate_arch_match(model_dir, pair, ref_arch_config, ref_full_config)
        model, _, checkpoint = _load_model_for_bundling(model_dir, ref_arch_config)

        ep = export_model(model, ref_arch_config)
        models_dict[pair] = {
            "exported_bytes": serialize_exported_model(ep),
            "best_val_acc": checkpoint.get("best_val_acc"),
            "best_epoch": checkpoint.get("best_epoch"),
        }

    dwell_template_table_bytes, dwell_template_table_sha256 = _load_dwell_template_bytes(
        ref_arch_config, Path(model_dirs[pairs[0]])
    )

    bundle = {
        "metadata": {
            "format_version": 3,
            **_bundle_metadata_base(architecture, version, ref_full_config),
            "comparison_type": comparison_type,
            "num_models": len(models_dict),
            "pairs": pairs,
            "pair_labels": _collect_pair_labels(pairs, pair_configs),
            "torchscript": True,
            "requires_features": requires_features,
            **(
                {"dwell_template_table_sha256": dwell_template_table_sha256}
                if dwell_template_table_bytes is not None
                else {}
            ),
        },
        "config": ref_arch_config,
        "models": models_dict,
    }
    if dwell_template_table_bytes is not None:
        bundle["dwell_template_table_bytes"] = dwell_template_table_bytes

    output_path = _atomic_save(bundle, output_path)
    logger.info(
        f"TorchScript bundle saved to {output_path} ({len(models_dict)} models, version {version})"
    )
    return output_path


def create_vmap_bundle(
    model_dirs: dict[str, Path],
    output_path: Path,
    comparison_type: str,
    version: str,
) -> Path:
    """Bundle multiple trained models with pre-stacked parameters for vectorized inference.

    Uses ``torch.func.stack_module_state`` to stack all model parameters into
    tensors with a leading model dimension, enabling ``torch.vmap`` to run all
    N models in a single vectorized forward pass.

    Requires a vmap-compatible architecture (no ``nn.LSTM``, no ``nn.BatchNorm1d``).
    TCN variants with GroupNorm or LayerNorm are fully compatible.

    Args:
        model_dirs: Mapping of pair name -> model directory
        output_path: Output .pt file path
        comparison_type: "pairwise" or "one_vs_all"
        version: Semantic version string

    Returns:
        Path to the saved bundle file

    Raises:
        ValueError: If architecture is vmap-incompatible or configs don't match
    """
    from leech.models import is_vmap_compatible
    from leech.models import requires_features as _requires_features

    pairs, ref_full_config, ref_arch_config, architecture = _reference_arch_config(model_dirs)
    requires_features = _requires_features(architecture)

    # Structural, from the architecture alone (a fresh, randomly-initialised
    # instance from ref_arch_config) — checked before any of model_dirs'
    # checkpoints are loaded from disk, so an incompatible architecture fails
    # fast rather than after the first (wasted) weight load.
    if not is_vmap_compatible(_instantiate_model(ref_arch_config)):
        raise ValueError(
            f"Architecture '{architecture}' is not vmap-compatible "
            f"(contains nn.LSTM or nn.BatchNorm1d). "
            f"Use create_bundle() or create_torchscript_bundle() instead, "
            f"or switch to a TCN variant with GroupNorm/LayerNorm."
        )

    models_list: list[nn.Module] = []
    platt_a_list: list[float] = []
    platt_b_list: list[float] = []
    pair_configs: dict[str, dict] = {}

    for pair in pairs:
        model_dir = Path(model_dirs[pair])
        pair_configs[pair] = _validate_arch_match(model_dir, pair, ref_arch_config, ref_full_config)
        model, _, _ = _load_model_for_bundling(model_dir, ref_arch_config)
        model.eval()
        models_list.append(model)

        platt_path = model_dir / "platt.json"
        if platt_path.exists():
            with open(platt_path) as f:
                platt_data = json.load(f)
            platt_a_list.append(platt_data["platt_a"])
            platt_b_list.append(platt_data["platt_b"])
            logger.info(
                f"{pair}: platt a={platt_data['platt_a']:.4f}, b={platt_data['platt_b']:.4f}"
            )
        else:
            platt_a_list.append(1.0)
            platt_b_list.append(0.0)

    stacked_params, stacked_buffers = torch.func.stack_module_state(models_list)

    dwell_template_table_bytes, dwell_template_table_sha256 = _load_dwell_template_bytes(
        ref_arch_config, Path(model_dirs[pairs[0]])
    )

    bundle = {
        "metadata": {
            "format_version": 4,
            **_bundle_metadata_base(architecture, version, ref_full_config),
            "comparison_type": comparison_type,
            "num_models": len(pairs),
            "pairs": pairs,
            "pair_labels": _collect_pair_labels(pairs, pair_configs),
            "vmap": True,
            "requires_features": requires_features,
            **(
                {"dwell_template_table_sha256": dwell_template_table_sha256}
                if dwell_template_table_bytes is not None
                else {}
            ),
        },
        "config": ref_arch_config,
        "stacked_params": stacked_params,
        "stacked_buffers": stacked_buffers,
        "platt_a": torch.tensor(platt_a_list, dtype=torch.float32),
        "platt_b": torch.tensor(platt_b_list, dtype=torch.float32),
    }
    if dwell_template_table_bytes is not None:
        bundle["dwell_template_table_bytes"] = dwell_template_table_bytes

    output_path = _atomic_save(bundle, output_path)
    logger.info(f"vmap bundle saved to {output_path} ({len(pairs)} models, version {version})")
    return output_path


def load_model_from_bundle(
    bundle_path: Path,
    pair: str,
    device: str = "cuda",
) -> tuple[nn.Module, dict]:
    """
    Load a single model from a bundle file.

    Supports both format_version 1 (state_dict) and format_version 2
    (TorchScript) bundles transparently.

    Args:
        bundle_path: Path to bundle .pt file
        pair: Pair name to load (e.g., "Asn_Gln")
        device: Device to load model on

    Returns:
        Tuple of (model, config_dict) — same interface as load_model_from_checkpoint

    Raises:
        KeyError: If pair not found in bundle
    """
    from leech.model_export import deserialize_exported_model, deserialize_traced_model

    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    config = bundle["config"]
    metadata = bundle.get("metadata", {})
    format_version = metadata.get("format_version", 1)

    if format_version == 4:
        # vmap bundle: extract single model from stacked params
        pairs = metadata["pairs"]
        if pair not in pairs:
            available = ", ".join(sorted(pairs))
            raise KeyError(f"Pair '{pair}' not in bundle. Available: {available}")
        pair_idx = pairs.index(pair)
        model = _instantiate_model(config)
        # Extract this pair's params from the stacked tensors
        single_params = {k: v[pair_idx] for k, v in bundle["stacked_params"].items()}
        single_buffers = {k: v[pair_idx] for k, v in bundle["stacked_buffers"].items()}
        model.load_state_dict({**single_params, **single_buffers})
        model = model.to(device)
        model.eval()
    else:
        models = bundle["models"]
        if pair not in models:
            available = ", ".join(sorted(models.keys()))
            raise KeyError(f"Pair '{pair}' not in bundle. Available: {available}")

        if format_version >= 3:
            # torch.export bundle (format_version 3+)
            model = deserialize_exported_model(models[pair]["exported_bytes"], device=device)
        elif metadata.get("torchscript", False):
            # Legacy TorchScript bundle (format_version 2)
            model = deserialize_traced_model(models[pair]["traced_bytes"], device=device)
            model.eval()
        else:
            # Legacy state_dict bundle (format_version 1)
            model = _instantiate_model(config)
            state_dict = _migrate_state_dict_keys(models[pair]["state_dict"])
            model.load_state_dict(state_dict)
            model = model.to(device)
            model.eval()

    return model, config


class LogitAverageEnsemble(nn.Module):
    """Mean of the members' raw outputs (logits), same call signature as one member."""

    def __init__(self, members: list[nn.Module]):
        super().__init__()
        if not members:
            raise ValueError("an ensemble needs at least one member")
        self.members = nn.ModuleList(members)

    def forward(self, *args, **kwargs) -> torch.Tensor:
        return torch.stack([m(*args, **kwargs) for m in self.members]).mean(dim=0)


def _seed_member_name(index: int) -> str:
    return f"seed{index:04d}"


def create_seed_ensemble_bundle(
    model_dirs: list[Path],
    output_path: Path,
    version: str,
) -> Path:
    """Bundle N same-task models trained with different seeds (#405).

    Members must share the architecture config (checked by ``create_bundle``)
    and the same ``label_map``, i.e. the same task and class orientation:
    averaging logits of models that disagree on which class is 1 is silently
    wrong. Per-member Platt files are carried but not applied; calibrate the
    ensemble's averaged logit instead. Written as a regular ``create_bundle``
    bundle with ``comparison_type="seed_ensemble"``.
    """
    model_dirs = [Path(d) for d in model_dirs]
    if len(model_dirs) < 2:
        raise ValueError("a seed ensemble needs at least 2 model directories")
    label_maps = []
    for d in model_dirs:
        full, _ = _load_config(d)
        label_maps.append(full.get("label_map"))
    if any(lm != label_maps[0] for lm in label_maps[1:]):
        raise ValueError(
            f"seed-ensemble members must be the same task; label_maps differ: {label_maps}"
        )
    named = {_seed_member_name(i): d for i, d in enumerate(model_dirs)}
    return create_bundle(named, output_path, "seed_ensemble", version)


def load_seed_ensemble(
    bundle_path: Path, device: str = "cuda"
) -> tuple[LogitAverageEnsemble, dict]:
    """Load a ``seed_ensemble`` bundle as one logit-averaging module.

    Returns ``(ensemble, config_dict)``.
    """
    meta = list_bundle_models(bundle_path)
    if meta.get("comparison_type") != "seed_ensemble":
        raise ValueError(
            f"{bundle_path} is a '{meta.get('comparison_type')}' bundle, not a seed_ensemble"
        )
    members, config = [], {}
    for name in meta["pairs"]:
        model, config = load_model_from_bundle(bundle_path, name, device=device)
        members.append(model)
    ensemble = LogitAverageEnsemble(members).to(device)
    ensemble.eval()
    return ensemble, config


def list_bundle_models(bundle_path: Path) -> dict:
    """
    List metadata from a bundle file.

    Args:
        bundle_path: Path to bundle .pt file

    Returns:
        Metadata dict with keys: format_version, bundle_version, architecture,
        comparison_type, num_models, pairs, created_at
    """
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    return bundle["metadata"]

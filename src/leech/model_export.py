"""Model export and serialization (torch.export, ONNX, and legacy TorchScript).

The ONNX path exists because `torch.export` makes a model loadable by
anything with PyTorch and by nothing else — a runtime consuming ONNX cannot
load one at all. See :mod:`leech.onnx_export` for the exporter and, in
particular, for why the legacy `dynamo=False` path is not an option here.
"""

import io
import json
import logging
from pathlib import Path

import torch
import torch.nn as nn

from leech.constants import DEFAULT_SEQ_ENCODING_FALLBACK

logger = logging.getLogger("leech.model_export")


def _build_example_inputs(
    model: nn.Module, config: dict, batch_size: int = 1
) -> tuple[torch.Tensor, ...]:
    """Build example input tensors for model export/tracing.

    Args:
        model: The live model being exported. Used to resolve whether it
            needs a features input / the full dwell margin when its
            ``model_name`` isn't (or is no longer) a registry name — the
            same instance-signature fallback ``ModelInferenceWrapper`` uses.
        config: Model config dict with signal_len, kmer_len, etc.
        batch_size: Batch size for example inputs (use 2 for torch.export with
            dynamic batch dims to avoid specialization to batch=1)

    Returns:
        Tuple of example input tensors
    """
    from leech.constants import DEFAULT_DWELL_MARGIN
    from leech.models.inference_wrapper import (
        _resolve_requires_features,
        resolve_wide_features,
    )

    signal_len = config["signal_len"]
    kmer_len = config["kmer_len"]
    seq_encoding = config.get("seq_encoding", DEFAULT_SEQ_ENCODING_FALLBACK)
    signal_kmer_context = config.get("signal_kmer_context", [4, 4])

    if seq_encoding == "signal_kmer":
        seq_channels = sum(signal_kmer_context) * 4 + 4
        seq_len = signal_len
    else:
        seq_channels = 4
        seq_len = kmer_len

    signal_in_channels = config.get("signal_in_channels", 1)
    if signal_in_channels > 1:
        signal = torch.randn(batch_size, signal_in_channels, signal_len)
    else:
        signal = torch.randn(batch_size, signal_len)
    sequence = torch.randn(batch_size, seq_channels, seq_len)

    model_name = config.get("model_name", "")
    needs_features = _resolve_requires_features(model, model_name)

    if needs_features:
        num_features = config.get("num_features", 5)
        if resolve_wide_features(model, model_name):
            # Compute feature width from config (feature_end - feature_start + 1)
            _fs = config.get("feature_start")
            _fe = config.get("feature_end")
            if _fs is not None and _fe is not None:
                feat_len = _fe - _fs + 1
            else:
                # Fallback for old configs predating feature_start/feature_end
                # (#189): every model was always constructed with the default
                # margin (dwell_margin was never CLI-overridable), so this is
                # the value the removed `model.dwell_margin` attribute would
                # have held (see leech#274).
                feat_len = kmer_len + 2 * DEFAULT_DWELL_MARGIN
        else:
            feat_len = kmer_len
        features = torch.randn(batch_size, num_features, feat_len)
        return (signal, sequence, features)

    return (signal, sequence)


def export_model(model: nn.Module, config: dict) -> "torch.export.ExportedProgram":
    """Export a leech model using torch.export (PyTorch 2+ export API).

    The batch dimension is marked dynamic so the exported model accepts
    any batch size at inference time.

    Args:
        model: PyTorch model (will be set to eval mode)
        config: Model config dict with signal_len, kmer_len, etc.

    Returns:
        ExportedProgram
    """
    model.eval()
    # Use batch_size=2 to avoid torch.export specializing batch dim to 1
    example_inputs = _build_example_inputs(model, config, batch_size=2)

    # Mark batch dimension (dim 0) as dynamic for all inputs
    batch_dim = torch.export.Dim("batch", min=1, max=2**15)
    dynamic_shapes = tuple({0: batch_dim} for _ in example_inputs)

    with torch.no_grad():
        ep = torch.export.export(model, example_inputs, dynamic_shapes=dynamic_shapes)

    return ep


def serialize_exported_model(ep: "torch.export.ExportedProgram") -> bytes:
    """Serialize an exported model to bytes."""
    buf = io.BytesIO()
    torch.export.save(ep, buf)
    return buf.getvalue()


def deserialize_exported_model(data: bytes, device: str = "cpu") -> nn.Module:
    """Deserialize an exported model from bytes.

    Returns the underlying nn.Module (moved to device), not the ExportedProgram.
    """
    buf = io.BytesIO(data)
    ep = torch.export.load(buf)
    return ep.module().to(device)


def deserialize_traced_model(data: bytes, device: str = "cpu") -> torch.jit.ScriptModule:
    """Deserialize a traced TorchScript model from bytes.

    .. deprecated::
        Use :func:`deserialize_exported_model` instead.
    """
    buf = io.BytesIO(data)
    return torch.jit.load(buf, map_location=device)  # ty: ignore[missing-attribute]


def export_single_model(model_dir: Path, output_path: Path) -> Path:
    """Export a single trained model as a standalone .pt file.

    Uses ``torch.export`` (PyTorch 2+ API).  The exported file is loadable
    with ``torch.export.load()`` — no leech required.  Model config is
    embedded via ``extra_files``.

    Args:
        model_dir: Directory with config.json and model_best.pt
        output_path: Where to write the exported .pt file

    Returns:
        Path to the saved file
    """
    from leech.model_loading import load_model_from_checkpoint

    model, config = load_model_from_checkpoint(model_dir, device="cpu")
    ep = export_model(model, config)

    meta = json.dumps(config)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.export.save(ep, str(output_path), extra_files={"leech_meta.txt": meta})

    logger.info(f"Exported model to {output_path}")
    return output_path


def export_single_model_onnx(
    model_dir: Path, output_path: Path, *, verify: bool = True, opset: int | None = None
) -> Path:
    """Export a trained arm to ONNX, with the contract a consumer needs beside it.

    Writes ``output_path`` and ``output_path.with_suffix(".json")``. The sidecar
    is not decoration: which input is which, and what the output means, are
    both invisible in the graph and wrong-by-default if guessed. The output
    block is derived from the checkpoint's ``num_out`` (single BCE logit for
    ``num_out <= 1``, an ``num_out``-way softmax otherwise) — see
    :func:`leech.onnx_export.describe_output` — and the graph's actual output
    width is checked against ``num_out`` before the contract is trusted and
    written.

    Args:
        model_dir: directory with ``config.json`` and ``model_best.pt``.
        output_path: where to write the ``.onnx``.
        verify: run the graph against torch and record the difference.
        opset: defaults to :data:`leech.onnx_export.OPSET`.
    """
    from leech.model_loading import load_model_from_checkpoint
    from leech.onnx_export import (
        OPSET,
        contract,
        describe_inputs,
        describe_output,
        export_onnx,
        graph_output_width,
        verify_onnx,
    )

    opset = opset or OPSET
    model_dir = Path(model_dir)
    model, config = load_model_from_checkpoint(model_dir, device="cpu")
    example = _build_example_inputs(model, config, batch_size=2)
    specs = describe_inputs(config, example)
    names = [spec.name for spec in specs]

    num_out = int(config.get("num_out", 1))
    contract_config = config
    if num_out > 1 and "calibration" not in config:
        # config.json (loaded above) never carries calibration -- only a
        # *bundle*'s in-memory config does (leech.bundling merges it there
        # from the bundle's own "model" entry). A checkpoint directory keeps
        # it beside config.json instead, as calibration.json, written by
        # `leech model calibrate` -- so look for it the same way
        # inference/helpers.py's `config.get("calibration") if num_out > 1`
        # expects it to already be there.
        from leech.calibration import load_calibration

        cal_params = load_calibration(model_dir)
        if cal_params is not None:
            contract_config = {**config, "calibration": cal_params}

    output_path = Path(output_path)
    export_onnx(
        model, example, output_path, input_names=names, output_names=["logits"], opset=opset
    )

    expected_width = 1 if num_out <= 1 else num_out
    actual_width = graph_output_width(output_path, "logits")
    if actual_width != expected_width:
        raise ValueError(
            f"exported graph's output width ({actual_width}) does not match "
            f"num_out={num_out} from {model_dir / 'config.json'} -- refusing to "
            "write a .json contract describing a shape the graph does not have."
        )

    max_diff = verify_onnx(output_path, model, example, input_names=names) if verify else None
    # The deployment contract (issue #514 S14), from the checkpoint's own
    # recorded config: `preprocessing` holds only keys escapepod's
    # `waveform_model.preprocessing` accepts, so a bundle builder copies it
    # verbatim; names and hashes ride beside it in `provenance`. `geometry` and
    # `channels` are the windows and rows this graph's inputs hold, resolved
    # here so a builder does not re-derive them (issue #561).
    from leech.deployment import (
        deployment_channels,
        deployment_geometry,
        deployment_preprocessing,
        deployment_provenance,
        escpod_blockers,
        warn_escpod_blockers,
    )
    from leech.models.inference_wrapper import _resolve_requires_features, resolve_wide_features

    model_name = config.get("model_name", "")
    requires_features = _resolve_requires_features(model, model_name)
    blockers = escpod_blockers(config)
    warn_escpod_blockers(blockers, what=str(output_path))

    meta = contract(
        specs,
        [describe_output(contract_config, num_out)],
        opset=opset,
        extra={
            "model_name": config.get("model_name"),
            "escpod_blockers": blockers,
            "preprocessing": deployment_preprocessing(config),
            "geometry": deployment_geometry(
                config,
                requires_features=requires_features,
                wide_features=resolve_wide_features(model, model_name),
            ),
            "channels": deployment_channels(config, requires_features=requires_features),
            "provenance": deployment_provenance(config),
            "leech_config": config,
        },
    )
    if max_diff is not None:
        meta["verification"] = {
            "onnxruntime_vs_torch_max_abs_diff": max_diff,
            "float32_eps": 1.1920929e-07,
        }
    output_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    logger.info("Exported ONNX model to %s (+ .json contract)", output_path)
    return output_path

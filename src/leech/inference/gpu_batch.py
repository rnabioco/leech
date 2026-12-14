"""GPU batching: ``GpuBatchRunner``, ``BatchAccumulator``, pinned-staging transfer and the batch scorers."""

import threading
from collections.abc import Callable, Hashable
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np
import torch

from leech.inference.errors import InferenceConfigError
from leech.models.inference_wrapper import ModelInferenceWrapper, TracedModelWrapper
from leech.models.remora_compat import RemoraModelWrapper


class GpuBatchRunner:
    """Double-buffered, single-worker async submission of one scoring function.

    The pattern ``run_inference``'s and ``run_bundle_inference``'s serial
    paths each hand-rolled: a dedicated single-thread executor runs
    ``score_fn`` on one batch while the caller's extraction loop keeps filling
    the next one. Submitting a new batch waits for the previous one to finish
    first, so at most one is ever in flight — the ``max_workers=1`` GPU
    executor invariant PR #253 established, preserved here rather than
    reintroduced independently on the bundle path (issue #268).

    ``score_fn(signals, sequences, features, meta)`` is the same shape
    :class:`BatchAccumulator`'s flush callback expects, so a bound
    :meth:`submit` is a drop-in ``flush_fn``::

        runner = GpuBatchRunner(score_fn)
        accumulator = BatchAccumulator(batch_size, runner.submit)
        ...
        accumulator.flush()
        runner.drain()
        runner.shutdown()
    """

    __slots__ = ("_executor", "_future", "score_fn")

    def __init__(self, score_fn: Callable[[list, list, list, list], None]):
        self.score_fn = score_fn
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._future: Future | None = None

    def submit(self, signals: list, sequences: list, features: list, meta: list) -> None:
        """Wait for any in-flight batch, then submit this one (non-blocking)."""
        if self._future is not None:
            self._future.result()
        self._future = self._executor.submit(self.score_fn, signals, sequences, features, meta)

    def drain(self) -> None:
        """Block until the most recently submitted batch has finished."""
        if self._future is not None:
            self._future.result()
            self._future = None

    def shutdown(self) -> None:
        """Wait for the executor's thread to exit.

        Always call after :meth:`drain` — every batch is done by then, so
        this costs nothing, but a caller that goes on to fork (an ``mp.Pool``
        on the parallel path) must not leave the thread alive across it: a
        fork inherits a running thread's memory but not the thread itself, so
        any lock it held never releases (see ``run_inference``'s own note on
        this at its ``_extract_pool.shutdown(wait=True)`` call).
        """
        self._executor.shutdown(wait=True)


class BatchAccumulator:
    """Four parallel chunk buffers, a size check, and a flush — in one place.

    Every extraction path in :mod:`leech.inference` produces the same four
    parallel streams (signal, sequence, feature, per-chunk metadata) and turns
    them into fixed-size model batches. That state machine used to be written
    out three times — twice in ``single.py`` (multiprocessing workers, threaded
    Rust) and once in ``bundle.py`` — so the paths differed in more than the
    only thing that actually differs between them: what produces the chunks.

    ``flush_fn`` is handed the four buffers *after* they have been detached
    from the accumulator, so it is free to keep them. The sequential path in
    ``single.py`` relies on that: it submits them to a single-worker GPU thread
    and keeps filling the next batch while that runs.

    Element types are whatever the caller appends — ``single.py`` accumulates
    numpy arrays for :func:`_run_batch`, ``bundle.py`` accumulates torch
    tensors for its own multi-model flush.
    """

    __slots__ = ("batch_size", "features", "flush_fn", "meta", "sequences", "signals")

    def __init__(self, batch_size: int, flush_fn: Callable[[list, list, list, list], None]):
        self.batch_size = batch_size
        self.flush_fn = flush_fn
        self.signals: list = []
        self.sequences: list = []
        self.features: list = []
        self.meta: list = []

    def __len__(self) -> int:
        return len(self.signals)

    def take(self) -> tuple[list, list, list, list]:
        """Detach and return the current buffers, leaving the accumulator empty."""
        buffers = (self.signals, self.sequences, self.features, self.meta)
        self.signals = []
        self.sequences = []
        self.features = []
        self.meta = []
        return buffers

    def flush(self) -> None:
        """Run ``flush_fn`` on the buffered chunks. No-op when empty."""
        if not self.signals:
            return
        self.flush_fn(*self.take())

    def add(self, signal, sequence, feature, meta) -> None:
        """Append one chunk, flushing once the batch is full."""
        self.signals.append(signal)
        self.sequences.append(sequence)
        self.features.append(feature)
        self.meta.append(meta)
        if len(self.signals) >= self.batch_size:
            self.flush()


def prepare_signal_channels(chunk: dict, signal_len: int, n_channels: int = 1) -> np.ndarray:
    """Pad/crop a chunk's signal to ``signal_len`` and stack the residual channel.

    Returns ``(signal_len,)`` for a single-channel model (``n_channels == 1``),
    or ``(2, signal_len)`` for a two-channel one. The residual is stacked
    because the *model* asks for it, never merely because the chunk carries
    one: a chunk carries a residual whenever features were computed, which a
    1-channel model with a feature branch also needs (issue #456).

    Raises:
        InferenceConfigError: ``n_channels`` is not 1 or 2, or a 2-channel
            model is given a chunk with no residual.
    """
    if n_channels not in (1, 2):
        raise InferenceConfigError(
            f"Model declares signal_in_channels={n_channels}; only 1 (signal) or "
            f"2 (signal + signal_residual) are supported."
        )
    signal_array = chunk["signal"]
    sig = signal_array.astype(np.float32)
    sig_residual = chunk.get("signal_residual")
    if len(sig) < signal_len:
        sig = np.pad(sig, (0, signal_len - len(sig)), mode="constant")
        if sig_residual is not None:
            sig_residual = np.pad(
                sig_residual.astype(np.float32),
                (0, signal_len - len(sig_residual)),
                mode="constant",
            )
    elif len(sig) > signal_len:
        start = (len(sig) - signal_len) // 2
        sig = sig[start : start + signal_len]
        if sig_residual is not None:
            sig_residual = sig_residual.astype(np.float32)[start : start + signal_len]
    if n_channels == 1:
        return sig
    if sig_residual is None:
        raise InferenceConfigError(
            "Model declares signal_in_channels=2 (signal + signal_residual) but the "
            "chunk carries only 1 channel: no signal_residual was computed. Check that "
            "signal-map refinement is enabled and a k-mer level table is available."
        )
    return np.stack([sig, sig_residual.astype(np.float32)], axis=0)


# Per-thread pinned staging buffers for host->device batch copies.
#
# `torch.from_numpy(np.stack(x)).to(device)` copies out of pageable memory: the
# driver has to stage it through a pinned bounce buffer of its own, and the copy
# is synchronous, so the calling thread blocks for its full duration. On the
# sequential inference path that thread is the dedicated GPU worker, and the
# extraction threads feeding it sit idle meanwhile. Staging into a pinned buffer
# we own lets `np.stack` write straight into page-locked memory and the copy be
# issued with `non_blocking=True`.
#
# Reuse is only safe while no copy out of the buffer is still in flight. Every
# caller here happens to end its batch with a `.cpu()` on the same stream, which
# synchronizes -- but that is an invariant a future caller could quietly break,
# so each buffer carries a CUDA event recorded after its copy and waits on it
# before being overwritten. In the normal case the event is long since complete
# and the wait returns immediately. Buffers are thread-local on top of that, so
# two threads never share one.
_pinned_staging = threading.local()


def _stack_to_device(arrays: list[np.ndarray], device: str, slot: Hashable) -> torch.Tensor:
    """Stack ``arrays`` into one tensor on ``device``.

    On CUDA the stack lands in a per-thread pinned staging buffer (keyed by
    ``slot`` plus row shape and dtype) and the copy is issued asynchronously.
    Everywhere else this is exactly ``torch.from_numpy(np.stack(arrays)).to(device)``.

    ``slot`` names the input the batch belongs to ("signal", "sequence",
    "features"); two inputs must not share a buffer. Every row is expected to
    have the row shape and dtype of ``arrays[0]`` — which is what every caller
    produces (float32 throughout) and what plain ``np.stack`` requires for the
    shape anyway.
    """
    if not device.startswith("cuda"):
        return torch.from_numpy(np.stack(arrays)).to(device)

    first = arrays[0]
    n = len(arrays)
    key = (slot, first.shape, first.dtype.str)
    cache = getattr(_pinned_staging, "buffers", None)
    if cache is None:
        cache = {}
        _pinned_staging.buffers = cache
    entry = cache.get(key)
    if entry is None or entry[0].shape[0] < n:
        entry = (
            torch.empty(
                (n,) + first.shape,
                dtype=torch.from_numpy(first).dtype,
                pin_memory=True,
            ),
            torch.cuda.Event(),
        )
        cache[key] = entry
    else:
        # Do not overwrite a buffer whose last copy is still in flight.
        entry[1].synchronize()
    buf, copied = entry
    view = buf[:n]
    np.stack(arrays, out=view.numpy())
    out = view.to(device, non_blocking=True)
    copied.record()
    return out


def _run_batch_multiclass(
    signals: list[np.ndarray],
    sequences: list[np.ndarray],
    features: list[np.ndarray | None],
    meta: list[tuple[str, int, int, bool]],
    model_wrapper: ModelInferenceWrapper | TracedModelWrapper | RemoraModelWrapper,
    requires_features: bool,
    device: str,
    pending: dict[str, list[tuple[int, int, float, list[float], float | None, int, bool]]],
    calibration: dict | None = None,
    cl_regression_head: "torch.nn.Module | None" = None,
) -> None:
    """Run a multi-class batch: store (base_idx, class_idx, confidence, all_probs,
    cl_pred, junction_indel, junction_mapped) per read. The last two pass
    through unchanged from ``meta`` -- see issue #282."""
    signal_t = _stack_to_device(signals, device, "signal")
    seq_t = _stack_to_device(sequences, device, "sequence")
    batch = {"signal": signal_t, "sequence": seq_t}

    if requires_features:
        valid_feats = [f for f in features if f is not None]
        if valid_feats:
            batch["features"] = _stack_to_device(valid_feats, device, "features")

    with torch.inference_mode():
        logits = model_wrapper.forward_batch(batch, device)
        if calibration is not None:
            from leech.calibration import apply_calibration

            logits = apply_calibration(logits, calibration)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        class_indices = np.argmax(probs, axis=-1)
        confidences = probs.max(axis=-1)

        # CL regression prediction from captured representation
        cl_preds: np.ndarray | None = None
        if (
            cl_regression_head is not None
            and isinstance(model_wrapper, ModelInferenceWrapper)
            and model_wrapper.captured_repr is not None
        ):
            cl_preds = cl_regression_head(model_wrapper.captured_repr).cpu().numpy()

    # One `tolist()` for the whole batch, not `float(p)` per class per chunk.
    # numpy promotes float32 -> Python float identically either way.
    prob_lists = probs.tolist()
    for i, ((read_id, base_idx, junction_indel, junction_mapped), cls_idx, conf) in enumerate(
        zip(meta, class_indices.flatten(), confidences.flatten(), strict=True)
    ):
        cl_val = float(cl_preds[i]) if cl_preds is not None else None
        if read_id not in pending:
            pending[read_id] = []
        pending[read_id].append(
            (
                base_idx,
                int(cls_idx),
                float(conf),
                prob_lists[i],
                cl_val,
                junction_indel,
                junction_mapped,
            )
        )


def _run_batch(
    signals: list[np.ndarray],
    sequences: list[np.ndarray],
    features: list[np.ndarray | None],
    meta: list[tuple[str, int, int, bool]],
    model_wrapper: ModelInferenceWrapper | RemoraModelWrapper,
    requires_features: bool,
    device: str,
    pending: dict[str, list[tuple[int, float]]],
) -> None:
    """Run a batch through the model and accumulate results into pending.

    ``meta``'s junction fields are unused here -- the binary (pairwise) BAM
    tag path (``MP``/``ML``) has no BELOW_THRESHOLD_LABEL-style abstention
    for issue #282's rule to plug into. See ``_run_batch_multiclass``.
    """
    signal_t = _stack_to_device(signals, device, "signal")
    seq_t = _stack_to_device(sequences, device, "sequence")
    batch = {"signal": signal_t, "sequence": seq_t}

    if requires_features:
        valid_feats = [f for f in features if f is not None]
        if valid_feats:
            batch["features"] = _stack_to_device(valid_feats, device, "features")

    with torch.inference_mode():
        logits = model_wrapper.forward_batch(batch, device)
        probs = torch.sigmoid(logits).cpu().numpy().flatten()

    for meta_entry, prob in zip(meta, probs.tolist(), strict=True):
        read_id, base_idx = meta_entry[0], meta_entry[1]
        if read_id not in pending:
            pending[read_id] = []
        pending[read_id].append((base_idx, prob))

"""CPU tests for predict's torch.compile policy (#495)."""

from unittest.mock import patch

import pytest
import torch
from torch import nn

from leech.constants import PREDICT_COMPILE_MIN_SAMPLES, TORCH_COMPILE_MIN_SAMPLES
from leech.inference.single import _maybe_compile_for_predict, _PadToBatch
from leech.models.inference_wrapper import ModelInferenceWrapper


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Sequential(nn.Linear(4, 1))
        self.seen: list[int] = []

    def forward(self, signal, sequence):
        self.seen.append(signal.shape[0])
        return self.classifier(signal)


def _wrapper(hook=False):
    w = ModelInferenceWrapper(_Tiny().eval(), model_type="tiny")
    if hook:
        w.enable_repr_capture()
    return w


def test_predict_threshold_is_separate_and_higher():
    assert PREDICT_COMPILE_MIN_SAMPLES == 2_000_000
    assert PREDICT_COMPILE_MIN_SAMPLES > TORCH_COMPILE_MIN_SAMPLES


def test_pad_to_batch_fixed_shape_and_sliced_output():
    m = _Tiny().eval()
    pad = _PadToBatch(m, 8)
    x = torch.randn(3, 4)
    out = pad(x, torch.zeros(3, 1))
    assert out.shape == (3, 1)
    assert m.seen == [8]
    torch.testing.assert_close(out, m.classifier(x))
    pad(torch.randn(8, 4), torch.zeros(8, 1))
    pad(torch.randn(11, 4), torch.zeros(11, 1))
    assert m.seen == [8, 8, 11]


def test_pad_to_batch_pads_dim0_of_3d_input():
    seen = []

    def inner(a, b):
        seen.append((a.shape, b.shape))
        return a.sum(dim=(1, 2))

    out = _PadToBatch(inner, 5)(torch.ones(2, 3, 6), torch.ones(2, 7))
    assert seen == [((5, 3, 6), (5, 7))]
    assert out.shape == (2,)


@pytest.mark.parametrize("n_reads", [0, TORCH_COMPILE_MIN_SAMPLES, PREDICT_COMPILE_MIN_SAMPLES - 1])
def test_below_predict_threshold_skips(n_reads):
    w = _wrapper()
    with patch("torch.compile") as c:
        assert not _maybe_compile_for_predict(
            w, device="cuda", n_total_reads=n_reads, batch_size=8, no_compile=False
        )
    c.assert_not_called()


def test_no_compile_and_cpu_skip():
    with patch("torch.compile") as c:
        w = _wrapper()
        n = PREDICT_COMPILE_MIN_SAMPLES
        assert not _maybe_compile_for_predict(
            w, device="cuda", n_total_reads=n, batch_size=8, no_compile=True
        )
        assert not _maybe_compile_for_predict(
            w, device="cpu", n_total_reads=n, batch_size=8, no_compile=False
        )
    c.assert_not_called()


@pytest.mark.parametrize(("hook", "mode"), [(False, "reduce-overhead"), (True, "default")])
def test_compiles_with_mode_and_padding(hook, mode):
    w = _wrapper(hook)
    with patch("torch.compile", side_effect=lambda m, mode: m) as c:
        assert _maybe_compile_for_predict(
            w,
            device="cuda",
            n_total_reads=PREDICT_COMPILE_MIN_SAMPLES,
            batch_size=8,
            no_compile=False,
        )
    assert c.call_args.kwargs["mode"] == mode
    assert isinstance(w.forward_module, _PadToBatch)
    assert w.forward_module.pad_to == 8

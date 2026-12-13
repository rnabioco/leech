"""fp16 resident signal tensor behind ``signal_dtype`` (issue #448, ADR 0006 s2).

What is and is not covered: these tests pin that ``signal_dtype="float16"``
changes the *stored* dtype and bytes and nothing else -- the post-gather signal
is float32 and equals the fp16-rounded original. Whether fp16 rounding moves
model accuracy (paired seeds on the production corpus) is a GPU measurement and
is not tested here.
"""

import pytest
import torch
from test_dataset_streaming import (
    ASYM_OPTIONS,
    BASE_OPTIONS,
    KMER_OPTIONS,
    forced_row_fill,
    make_chunks,
)

from leech.chunking import save_chunks
from leech.dataset import LeechDataset, collate_fn
from leech.training import _recipe_snapshot, train_model

# Scale up so fp16 rounding is actually visible (|x| ~ 1 has ~5e-4 abs error).
OPTIONS = [
    pytest.param(BASE_OPTIONS, id="base_onehot"),
    pytest.param(KMER_OPTIONS, id="signal_kmer"),
    pytest.param(ASYM_OPTIONS, id="asymmetric_crop"),
    pytest.param({**BASE_OPTIONS, "signal_mode": "residual"}, id="residual_only"),
    pytest.param({**BASE_OPTIONS, "signal_mode": "signal"}, id="signal_only"),
]


@pytest.fixture
def corpus(tmp_path):
    path = tmp_path / "corpus.npz"
    save_chunks(make_chunks(16), path)
    return path


def _batch(ds, n=16):
    return ds.__getitems__(list(range(n)))


@pytest.mark.parametrize("options", OPTIONS)
@pytest.mark.parametrize("row_fill", [False, True], ids=["block", "row"])
def test_fp16_signal_resident_dtype_and_nbytes(corpus, options, row_fill, monkeypatch):
    def build(dtype):
        if row_fill:
            with forced_row_fill(monkeypatch):
                return LeechDataset(chunk_path=corpus, signal_dtype=dtype, **options)
        return LeechDataset(chunk_path=corpus, signal_dtype=dtype, **options)

    ds32, ds16 = build("float32"), build("float16")
    assert ds32._signals_tensor.dtype == torch.float32
    assert ds16._signals_tensor.dtype == torch.float16
    assert ds16._signals_tensor.shape == ds32._signals_tensor.shape
    t32, t16 = ds32._signals_tensor, ds16._signals_tensor
    assert t16.numel() * t16.element_size() * 2 == t32.numel() * t32.element_size()


@pytest.mark.parametrize("options", OPTIONS)
def test_fp16_getitems_returns_float32(corpus, options):
    ds32 = LeechDataset(chunk_path=corpus, **options)
    ds16 = LeechDataset(chunk_path=corpus, signal_dtype="float16", **options)
    b32, b16 = _batch(ds32), _batch(ds16)

    assert b16["signal"].dtype == torch.float32
    assert b16["signal"].shape == b32["signal"].shape
    # Post-gather fp32 values are exactly the fp16-rounded originals.
    expected = b32["signal"].to(torch.float16).to(torch.float32)
    assert torch.equal(b16["signal"], expected)
    assert not torch.equal(b32["signal"], b16["signal"])  # rounding really happened
    # Nothing else moved.
    for key in b32:
        if key != "signal":
            assert torch.equal(b32[key], b16[key]), key
    # Per-sample path agrees with the batched one, also in float32.
    single = ds16[3]["signal"]
    assert single.dtype == torch.float32
    assert torch.equal(single, b16["signal"][3])
    # collate_fn path (what the DataLoader runs) stays float32.
    assert collate_fn([ds16[i] for i in range(4)])["signal"].dtype == torch.float32


def test_fp16_eager_chunks_match_streamed(corpus):
    from leech.chunking import load_chunks

    streamed = LeechDataset(chunk_path=corpus, signal_dtype="float16", **BASE_OPTIONS)
    eager = LeechDataset(chunks=load_chunks(corpus), signal_dtype="float16", **BASE_OPTIONS)
    assert eager._signals_tensor.dtype == torch.float16
    assert torch.equal(streamed._signals_tensor, eager._signals_tensor)


def test_fp16_with_time_stretch_and_augmentation_sees_float32(corpus):
    ds = LeechDataset(
        chunk_path=corpus,
        signal_dtype="float16",
        time_stretch_range=(0.9, 1.1),
        augmentation={"jitter": 0.01, "scale_range": (0.95, 1.05)},
        **BASE_OPTIONS,
    )
    batch = _batch(ds)
    assert ds._signals_tensor.dtype == torch.float16
    assert batch["signal"].dtype == torch.float32
    assert torch.isfinite(batch["signal"]).all()


def test_fp32_default_unchanged(corpus):
    default = LeechDataset(chunk_path=corpus, **BASE_OPTIONS)
    explicit = LeechDataset(chunk_path=corpus, signal_dtype="float32", **BASE_OPTIONS)
    assert default.signal_dtype == "float32"
    assert default._signals_tensor.dtype == torch.float32
    assert torch.equal(default._signals_tensor, explicit._signals_tensor)
    a, b = _batch(default), _batch(explicit)
    for key in a:
        assert torch.equal(a[key], b[key]), key
    assert a["signal"].dtype == torch.float32


def test_invalid_signal_dtype_raises(corpus):
    with pytest.raises(ValueError, match="signal_dtype"):
        LeechDataset(chunk_path=corpus, signal_dtype="bfloat16", **BASE_OPTIONS)


def test_recipe_snapshot_records_signal_dtype():
    from leech.configs import TrainConfig

    base = _recipe_snapshot(TrainConfig(), "ConvLSTMDwell")
    half = _recipe_snapshot(TrainConfig(signal_dtype="float16"), "ConvLSTMDwell")
    assert base["signal_dtype"] == "float32"
    assert half["signal_dtype"] == "float16"
    assert base != half


class TestResumeAcrossSignalDtype:
    def _train(self, data, out, **kw):
        return train_model(
            train_data_path=data,
            val_data_path=data,
            model_name="ConvLSTMDwell",
            output_dir=out,
            epochs=kw.pop("epochs", 1),
            batch_size=2,
            device="cpu",
            motif="CCAGGC",
            seed=42,
            **kw,
        )

    def test_config_json_records_dtype(self, temp_chunks_file, tmp_path):
        import json

        out = tmp_path / "run16"
        self._train(temp_chunks_file, out, signal_dtype="float16")
        assert json.loads((out / "config.json").read_text())["signal_dtype"] == "float16"
        out32 = tmp_path / "run32"
        self._train(temp_chunks_file, out32)
        assert json.loads((out32 / "config.json").read_text())["signal_dtype"] == "float32"

    def test_resume_refuses_dtype_change(self, temp_chunks_file, tmp_path):
        out = tmp_path / "training"
        self._train(temp_chunks_file, out)
        with pytest.raises(RuntimeError, match="recipe changed"):
            self._train(
                temp_chunks_file,
                out,
                epochs=2,
                signal_dtype="float16",
                resume_from=out / "model_last.pt",
            )

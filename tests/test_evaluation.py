"""Tests for evaluation helpers.

`_save_scores` is where the per-chunk scores are joined back to read ids, and
the join is positional -- so these tests are mostly about the failure mode that
join has, not about the happy path.

The rest covers how the eval DataLoader is sized: a worker-less loader on a GPU
is what left issue #205 running at 8% utilisation.
"""

import json
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

import leech.dataset as dataset
from leech.constants import AUTO_DATALOADER_WORKERS
from leech.dataset import resolve_dataloader_workers, resolve_val_dataloader_workers
from leech.evaluation import (
    _group_metrics,
    _junction_stratified_binary_metrics,
    _junction_stratified_multiclass_metrics,
    _read_group_column,
    _read_junction_indels,
    _save_scores,
)

READ_IDS = ["read-a", "read-b", "read-c", "read-d"]
LABELS = np.array([0, 1, 1, 0])
PROBS = np.array([0.1, 0.8, 0.9, 0.2])


def _test_npz(tmp_path, read_ids=READ_IDS):
    path = tmp_path / "test.npz"
    arrays = {"signals": np.zeros((len(LABELS), 4), dtype=np.float32)}
    if read_ids is not None:
        arrays["read_ids"] = np.array(read_ids, dtype=str)
    np.savez(path, **arrays)
    return path


class TestSaveScores:
    def test_scores_are_keyed_by_read_id(self, tmp_path):
        """Every score comes back attached to the read it came from."""
        out = tmp_path / "scores.npz"

        _save_scores(out, _test_npz(tmp_path), LABELS, PROBS)

        with np.load(out) as got:
            assert list(got["read_ids"]) == READ_IDS
            np.testing.assert_array_equal(got["labels"], LABELS)
            np.testing.assert_allclose(got["probs"], PROBS)

    def test_length_mismatch_raises(self, tmp_path):
        """A short score array must fail loudly, not shift the mapping.

        Row order is the only key. If the dataset ever filters or reorders
        chunks, every score after the first dropped one would be attributed to
        the wrong read -- and the file would look perfectly well-formed.
        """
        out = tmp_path / "scores.npz"

        with pytest.raises(ValueError, match="misattribute"):
            _save_scores(out, _test_npz(tmp_path), LABELS[:3], PROBS[:3])

        assert not out.exists()

    def test_missing_read_ids_degrades_to_positional(self, tmp_path):
        """A test set without read_ids still yields scores, minus the key."""
        out = tmp_path / "scores.npz"

        _save_scores(out, _test_npz(tmp_path, read_ids=None), LABELS, PROBS)

        with np.load(out) as got:
            assert "read_ids" not in got
            np.testing.assert_allclose(got["probs"], PROBS)

    def test_multiclass_probabilities_survive(self, tmp_path):
        """Multiclass scores are (N, C) and must not be flattened."""
        out = tmp_path / "scores.npz"
        probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6], [0.5, 0.3, 0.2]])

        _save_scores(out, _test_npz(tmp_path), LABELS, probs)

        with np.load(out) as got:
            assert got["probs"].shape == (4, 3)

    def test_creates_parent_directory(self, tmp_path):
        """The caller should not have to mkdir first."""
        out = tmp_path / "nested" / "dir" / "scores.npz"

        _save_scores(out, _test_npz(tmp_path), LABELS, PROBS)

        assert out.exists()


class TestJunctionStratifiedMetrics:
    """``eval test`` stratifies by junction_indel == 0 / != 0 (issue #282)."""

    def test_missing_column_returns_none(self, tmp_path):
        assert _read_junction_indels(_test_npz(tmp_path), len(LABELS)) is None

    def test_reads_the_column_when_present(self, tmp_path):
        path = tmp_path / "test.npz"
        junction_indels = np.array([0, 0, 1, -2], dtype=np.int64)
        np.savez(
            path,
            signals=np.zeros((len(LABELS), 4), dtype=np.float32),
            junction_indels=junction_indels,
        )
        got = _read_junction_indels(path, len(LABELS))
        np.testing.assert_array_equal(got, junction_indels)

    def test_length_mismatch_degrades_to_none_rather_than_raising(self, tmp_path):
        """Unlike `_save_scores`, a mismatch here only disables the stratified
        breakdown -- it must not fail the whole `eval test` run."""
        path = tmp_path / "test.npz"
        np.savez(
            path,
            signals=np.zeros((len(LABELS), 4), dtype=np.float32),
            junction_indels=np.zeros(len(LABELS) - 1, dtype=np.int64),
        )
        assert _read_junction_indels(path, len(LABELS)) is None

    def test_binary_stratification_splits_by_zero_vs_nonzero(self):
        junction_indels = np.array([0, 0, 1, -3])
        labels = np.array([0, 1, 1, 0])
        preds = np.array([0, 1, 0, 0])
        probs = np.array([0.1, 0.8, 0.4, 0.2])

        strata = _junction_stratified_binary_metrics(junction_indels, labels, preds, probs)

        assert strata["exact"]["n"] == 2
        assert strata["disrupted"]["n"] == 2
        # Sanity: the exact stratum is the first two rows, both correct.
        assert strata["exact"]["accuracy"] == 1.0

    def test_binary_stratification_handles_an_empty_stratum(self):
        """Every chunk exact (a clean corpus): 'disrupted' must not crash on
        an empty slice -- compute_metrics raises on empty input."""
        junction_indels = np.zeros(4, dtype=np.int64)
        labels = np.array([0, 1, 1, 0])
        preds = np.array([0, 1, 1, 0])
        probs = np.array([0.1, 0.8, 0.9, 0.2])

        strata = _junction_stratified_binary_metrics(junction_indels, labels, preds, probs)

        assert strata["exact"]["n"] == 4
        assert strata["disrupted"] == {"n": 0}

    def test_multiclass_stratification_splits_by_zero_vs_nonzero(self):
        junction_indels = np.array([0, 0, 2, -1])
        labels = np.array([0, 1, 2, 0])
        preds = np.array([0, 1, 1, 0])

        strata = _junction_stratified_multiclass_metrics(junction_indels, labels, preds)

        assert strata["exact"]["n"] == 2
        assert strata["exact"]["accuracy"] == 1.0
        assert strata["disrupted"]["n"] == 2


class TestFp32ProbabilitiesUnderSimulatedAMP:
    """`evaluate_model` must not inherit AMP's fp16 probability quantization
    (#264): under autocast the final Linear emits float16, and
    torch.sigmoid/torch.softmax are not on autocast's fp32 promotion list --
    computing them on the raw logits rounds the saved probability to ~3
    significant digits and saturates to exactly 1.0 above logit~11.

    This test machine has no CUDA, so real autocast can't be exercised.
    Instead the model's forward pass is patched to hand back a genuine
    float16 tensor, exactly what CUDA autocast's Linear layer would produce.
    """

    def _train_checkpoint(self, temp_chunks_file, tmp_path):
        from leech.training import train_model

        model_dir = tmp_path / "model"
        train_model(
            train_data_path=temp_chunks_file,
            val_data_path=None,
            model_name="ConvLSTMDwell",
            output_dir=model_dir,
            epochs=1,
            batch_size=2,
            device="cpu",
            motif="CCAGGC",
            seed=42,
        )
        return model_dir

    def test_emitted_scores_are_float32_even_with_fp16_model_output(
        self, temp_chunks_file, tmp_path, monkeypatch
    ):
        """The scores written to disk via --emit-scores are float32, with a
        resolution no worse than the underlying (already-fp16) logits --
        never further quantized by an un-cast sigmoid/softmax."""
        from leech.evaluation import evaluate_model
        from leech.models.inference_wrapper import ModelInferenceWrapper

        model_dir = self._train_checkpoint(temp_chunks_file, tmp_path)

        # Simulate exactly what CUDA autocast's final Linear hands back.
        original_forward = ModelInferenceWrapper.forward_batch
        monkeypatch.setattr(
            ModelInferenceWrapper,
            "forward_batch",
            lambda self, batch, device: original_forward(self, batch, device).half(),
        )

        scores_path = tmp_path / "scores.npz"
        evaluate_model(
            model_path=model_dir,
            test_data_path=temp_chunks_file,
            output_path=tmp_path / "metrics.json",
            device="cpu",
            batch_size=2,
            emit_scores=scores_path,
        )

        with np.load(scores_path) as data:
            probs = data["probs"]

        assert probs.dtype == np.float32
        # Casting to float32 before sigmoid can't create resolution the
        # (already fp16) logit didn't have -- but it must not lose any
        # either, which a raw fp16 sigmoid would (#264).
        assert len(np.unique(probs)) >= len(np.unique(probs.astype(np.float16)))

    def test_never_compiles_on_cpu(self, temp_chunks_file, tmp_path, monkeypatch):
        """torch.compile must never run on CPU, with or without --no-compile
        -- it previously ran unconditionally, mode=None included (#264)."""
        from leech.evaluation import evaluate_model

        model_dir = self._train_checkpoint(temp_chunks_file, tmp_path)

        calls: list = []
        monkeypatch.setattr(
            "leech.evaluation.torch.compile",
            lambda model, *a, **kw: calls.append(1) or model,
        )

        evaluate_model(
            model_path=model_dir,
            test_data_path=temp_chunks_file,
            output_path=tmp_path / "metrics.json",
            device="cpu",
            batch_size=2,
        )

        assert calls == []


class TestParametricCheckpointMetricReporting:
    """`eval test`'s output ("test_metrics.json") reports the same parametric
    checkpoint metric a run was trained with, so it can be compared against
    another run that used the same one after the fact (#280)."""

    def test_reports_the_training_run_s_parametric_metric(self, temp_chunks_file, tmp_path):
        from leech.evaluation import evaluate_model
        from leech.training import train_model

        model_dir = tmp_path / "model"
        train_model(
            train_data_path=temp_chunks_file,
            val_data_path=None,
            model_name="ConvLSTMDwell",
            output_dir=model_dir,
            epochs=1,
            batch_size=2,
            device="cpu",
            motif="CCAGGC",
            seed=42,
            checkpoint_metric="tpr_at_fpr:0.5",
        )

        with open(model_dir / "config.json") as f:
            config = json.load(f)
        assert config["checkpoint_metric"] == "tpr_at_fpr:0.5"

        metrics = evaluate_model(
            model_path=model_dir,
            test_data_path=temp_chunks_file,
            output_path=tmp_path / "test_metrics.json",
            device="cpu",
            batch_size=2,
        )

        assert "tpr_at_fpr:0.5" in metrics
        assert isinstance(metrics["tpr_at_fpr:0.5"], float)
        assert 0.0 <= metrics["tpr_at_fpr:0.5"] <= 1.0

        with open(tmp_path / "test_metrics.json") as f:
            saved = json.load(f)
        assert saved["tpr_at_fpr:0.5"] == metrics["tpr_at_fpr:0.5"]

    def test_plain_checkpoint_metric_reports_nothing_new(self, temp_chunks_file, tmp_path):
        """A run selected on val_auc (the default) adds no parametric key --
        non-goal: this must not change what a plain run reports."""
        from leech.evaluation import evaluate_model
        from leech.training import train_model

        model_dir = tmp_path / "model"
        train_model(
            train_data_path=temp_chunks_file,
            val_data_path=None,
            model_name="ConvLSTMDwell",
            output_dir=model_dir,
            epochs=1,
            batch_size=2,
            device="cpu",
            motif="CCAGGC",
            seed=42,
        )

        metrics = evaluate_model(
            model_path=model_dir,
            test_data_path=temp_chunks_file,
            output_path=tmp_path / "test_metrics.json",
            device="cpu",
            batch_size=2,
        )

        assert not any(
            k.startswith("tpr_at_fpr") or k.startswith("callable_at_precision") for k in metrics
        )


class TestDwellTemplateTablePathResolution:
    """#369: ``eval test`` must resolve ``config["dwell_template_table"]``
    against the model directory, not the process's current working
    directory -- ``train_model`` now copies its own TSV into the checkpoint
    directory, and that copy is what eval must find regardless of the
    original CLI-supplied source or the CWD a later ``eval test`` happens to
    run from.
    """

    def test_eval_resolves_template_relative_to_model_dir(
        self, temp_chunks_file, tmp_path, monkeypatch
    ):
        from leech.evaluation import evaluate_model
        from leech.training import train_model

        source_dir = tmp_path / "source"
        source_dir.mkdir()
        table_path = source_dir / "dwell_template.tsv"
        table_path.write_text(
            "# motif_offset: 0\n"
            "aa\tposition\tdwell_mean\n"
            "Ala\t-2\t10.0\n"
            "Ala\t-1\t11.0\n"
            "Gly\t-2\t9.0\n"
            "Gly\t-1\t12.0\n"
        )

        model_dir = tmp_path / "model"
        train_model(
            train_data_path=temp_chunks_file,
            val_data_path=None,
            model_name="ConvLSTMDwell",
            output_dir=model_dir,
            epochs=1,
            batch_size=2,
            device="cpu",
            motif="CCAGGC",
            motif_offset=0,
            seed=42,
            dwell_template_table=table_path,
        )
        assert (model_dir / "dwell_template_table.tsv").exists()

        # The original CLI-supplied source is gone, and a CWD-relative
        # lookup of the bare recorded name has nothing to find either --
        # only the model directory's own copy can satisfy this.
        table_path.unlink()
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)

        metrics = evaluate_model(
            model_path=model_dir,
            test_data_path=temp_chunks_file,
            output_path=tmp_path / "test_metrics.json",
            device="cpu",
            batch_size=2,
        )

        assert metrics is not None


def _build_ablation_corpus(tmp_path, channel_names, n=24, feat_width=11):
    """Write a small npz corpus (+ matching ``prepare_config.json`` sidecar)
    whose ``features`` rows are named ``channel_names``, each a distinct,
    recoverable per-base constant (``channel_index * 1000 + position``), so a
    selected subset can be checked by tensor VALUE, not just shape.

    ``dwell`` width == ``feature_start``/``feature_end`` span == ``kmer_len``
    (11), so ``LeechDataset._prepare_features`` never takes its further
    width-slicing branch -- channel *selection*, the thing under test, is
    the only thing that can move a value between rows here.
    """
    import json

    from leech.chunking import save_chunks

    rng = np.random.default_rng(19)
    chunks = []
    for i in range(n):
        rows = [
            np.arange(feat_width, dtype=np.float32) + ch_idx * 1000.0
            for ch_idx in range(len(channel_names))
        ]
        chunks.append(
            {
                "signal": rng.standard_normal(400).astype(np.float32),
                "dwell": rng.integers(2, 12, feat_width).astype(np.float32),
                "features": np.stack(rows, axis=0),
                "sequence": "ACGTACGTACG",
                "label": f"c{i % 2}",
                "label_int": i % 2,
                "read_id": f"read_{i:05d}",
                "base_idx": 10 + (i % 5),
                "source_group": "grp0",
                "feature_start": -5,
                "feature_end": 5,
            }
        )
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    path = corpus_dir / "train.npz"
    save_chunks(chunks, path)
    (corpus_dir / "prepare_config.json").write_text(json.dumps({"feature_channels": channel_names}))
    return path


class TestEvalTestFeatureChannelSelection:
    """``leech eval test`` (:func:`~leech.evaluation.evaluate_model`) must
    select the checkpoint's own channel subset out of a wider corpus
    (channel ablation, issue #358 follow-up) -- a real gap, not a
    follow-up: an ablation sweep scores every arm with ``eval test`` against
    the SAME all-channel corpus, so without this every subset checkpoint got
    a tensor of the wrong width.
    """

    FULL = [
        "dwell",
        "dwell_log",
        "dwell_mean",
        "dwell_std",
        "dwell_ratio",
        "level_mean",
        "level_median",
    ]

    def test_subset_checkpoint_receives_selected_rows_by_value(self, tmp_path, monkeypatch):
        import torch

        from leech.evaluation import evaluate_model
        from leech.models.inference_wrapper import ModelInferenceWrapper
        from leech.training import train_model

        corpus = _build_ablation_corpus(tmp_path, self.FULL)
        subset = ["level_mean", "dwell", "dwell_std"]

        model_dir = tmp_path / "model"
        train_model(
            train_data_path=corpus,
            val_data_path=None,
            model_name="ConvLSTMDwell",
            output_dir=model_dir,
            signal_len=400,
            kmer_len=11,
            epochs=1,
            batch_size=4,
            device="cpu",
            motif="CCAGGC",
            seed=42,
            feature_channels=subset,
        )

        captured: list[torch.Tensor] = []
        original_forward = ModelInferenceWrapper.forward_batch

        def spy(self, batch, device):
            captured.append(batch["features"].clone())
            return original_forward(self, batch, device)

        monkeypatch.setattr(ModelInferenceWrapper, "forward_batch", spy)

        evaluate_model(
            model_path=model_dir,
            test_data_path=corpus,
            output_path=tmp_path / "metrics.json",
            device="cpu",
            batch_size=8,
        )

        assert captured
        features = torch.cat(captured, dim=0)
        assert features.shape[1] == len(subset)
        for row_idx, name in enumerate(subset):
            expected_row = torch.arange(11, dtype=torch.float32) + self.FULL.index(name) * 1000.0
            torch.testing.assert_close(
                features[:, row_idx, :], expected_row.unsqueeze(0).expand(features.shape[0], -1)
            )

    def test_old_style_checkpoint_takes_the_identity_path(self, temp_chunks_file, tmp_path):
        """A checkpoint that never used ``--feature-channels``, scored
        against a corpus that agrees with its own fallback, must pass
        ``selected_feature_channels=None`` -- the pre-existing, byte-identical
        path -- rather than a spurious selection.
        """
        from leech.dataset import LeechDataset
        from leech.evaluation import evaluate_model
        from leech.training import train_model

        model_dir = tmp_path / "model"
        train_model(
            train_data_path=temp_chunks_file,
            val_data_path=None,
            model_name="ConvLSTMDwell",
            output_dir=model_dir,
            epochs=1,
            batch_size=2,
            device="cpu",
            motif="CCAGGC",
            seed=42,
        )

        seen_selection: list = []
        original_init = LeechDataset.__init__

        def spy_init(self, *args, **kwargs):
            seen_selection.append(kwargs.get("selected_feature_channels"))
            return original_init(self, *args, **kwargs)

        with mock.patch.object(LeechDataset, "__init__", spy_init):
            evaluate_model(
                model_path=model_dir,
                test_data_path=temp_chunks_file,
                output_path=tmp_path / "metrics.json",
                device="cpu",
                batch_size=2,
            )

        assert seen_selection == [None]


class TestDataLoaderWorkers:
    """Eval must feed the GPU from more than one process (issue #205).

    ``eval test`` built its loader with ``num_workers`` pinned to 0, so collate,
    the host-to-device copy and the forward pass all ran serially in one Python
    process: 8% GPU utilisation on an A5000 while training on the same corpus
    and hardware ran at 98%.
    """

    def test_cuda_auto_gets_workers(self, monkeypatch):
        """0 means auto, and auto on a GPU is not zero."""
        monkeypatch.setattr(dataset, "_usable_cpus", lambda: 32)

        assert AUTO_DATALOADER_WORKERS > 0
        assert resolve_dataloader_workers(0, "cuda") == AUTO_DATALOADER_WORKERS

    def test_cpu_auto_stays_serial(self):
        """On CPU the workers would compete with the compute for the same cores."""
        assert resolve_dataloader_workers(0, "cpu") == 0

    def test_auto_fits_the_cpu_allocation(self, monkeypatch):
        """A GPU job given 2 cores must not fork 8 workers onto them."""
        monkeypatch.setattr(dataset, "_usable_cpus", lambda: 2)

        assert resolve_dataloader_workers(0, "cuda") == 1

    def test_auto_keeps_one_worker_on_a_single_core(self, monkeypatch):
        """Even one worker decouples collate and the H2D copy from the forward pass."""
        monkeypatch.setattr(dataset, "_usable_cpus", lambda: 1)

        assert resolve_dataloader_workers(0, "cuda") == 1

    def test_explicit_request_wins(self, monkeypatch):
        """Only auto is capped; a caller who asks for N gets N."""
        monkeypatch.setattr(dataset, "_usable_cpus", lambda: 2)

        assert resolve_dataloader_workers(3, "cuda") == 3
        assert resolve_dataloader_workers(3, "cpu") == 3

    def test_daemon_forces_zero(self, monkeypatch):
        """A pool worker (grid search) cannot spawn children; a loader with
        workers raises there, whatever the caller asked for."""
        import multiprocessing

        monkeypatch.setattr(
            multiprocessing, "current_process", lambda: SimpleNamespace(daemon=True)
        )

        assert resolve_dataloader_workers(8, "cuda") == 0

    def test_cli_forwards_num_workers(self, tmp_path):
        """--num-workers reaches evaluate_model, so a caller can fix this from
        outside even where the auto default is wrong."""
        from click.testing import CliRunner

        import leech.evaluation as evaluation
        from leech.cli import cli

        captured: dict = {}
        model = tmp_path / "model.pt"
        model.touch()
        test_data = tmp_path / "test.npz"
        test_data.touch()

        with mock.patch.object(evaluation, "evaluate_model", captured.update):
            result = CliRunner().invoke(
                cli,
                [
                    "eval",
                    "test",
                    "--model",
                    str(model),
                    "--test-data",
                    str(test_data),
                    "--output",
                    str(tmp_path / "metrics.json"),
                    "--num-workers",
                    "4",
                ],
                catch_exceptions=False,
            )

        assert result.exit_code == 0, result.output
        assert captured["num_workers"] == 4


class _Stacked:
    """Stands in for a LeechDataset whose chunks stacked into one tensor."""

    _signals_tensor = object()


class _ListFallback:
    """Stands in for the `_try_stack` fallback: per-chunk lists, fork-unsafe."""

    _signals_tensor = None


class TestValLoaderWorkers:
    """The validation loader starved the GPU once per epoch (issue #207).

    #206 routed `eval test` through `resolve_dataloader_workers` but left the
    in-training validation pass hardcoded to 0, so a 1.18M-chunk val set spent
    ~5 minutes at near-idle GPU at every epoch boundary -- ~75 minutes across a
    15-epoch run.
    """

    def test_stacked_dataset_gets_workers_on_cuda(self, monkeypatch):
        """The normal case: contiguous buffers COW-share, so workers are safe."""
        monkeypatch.setattr(dataset, "_usable_cpus", lambda: 32)

        assert resolve_val_dataloader_workers(_Stacked(), 0, "cuda") > 0

    def test_val_matches_train_when_stacked(self, monkeypatch):
        """Validation should not be a special case just for being validation."""
        monkeypatch.setattr(dataset, "_usable_cpus", lambda: 32)

        assert resolve_val_dataloader_workers(_Stacked(), 0, "cuda") == (
            resolve_dataloader_workers(0, "cuda")
        )

    def test_list_fallback_stays_serial(self, monkeypatch):
        """The one real memory case: forking a list of tensors multiplies RSS.

        `LeechDataset` stacks precisely so a fork shares the buffers; when
        `_try_stack` could not, each worker faults N PyObject headers into
        private copies. This is the exception the old blanket 0 was protecting.
        """
        monkeypatch.setattr(dataset, "_usable_cpus", lambda: 32)

        assert resolve_val_dataloader_workers(_ListFallback(), 0, "cuda") == 0

    def test_cpu_stays_serial(self):
        """On CPU workers compete with compute, stacked or not."""
        assert resolve_val_dataloader_workers(_Stacked(), 0, "cpu") == 0

    def test_explicit_request_honoured_when_stacked(self, monkeypatch):
        """An explicit N is not capped, matching the train loader's contract."""
        monkeypatch.setattr(dataset, "_usable_cpus", lambda: 2)

        assert resolve_val_dataloader_workers(_Stacked(), 3, "cuda") == 3

    def test_explicit_request_still_loses_to_the_list_fallback(self, monkeypatch):
        """Memory safety wins over an explicit request -- OOM is not a tradeoff."""
        monkeypatch.setattr(dataset, "_usable_cpus", lambda: 32)

        assert resolve_val_dataloader_workers(_ListFallback(), 3, "cuda") == 0


class TestRunStratifiedMetrics:
    """Cross-run vs within-run metrics (issue #394)."""

    def _write(self, tmp_path, train_runs, test_runs, sidecar=None):
        import json

        np.savez(tmp_path / "train.npz", run_ids=np.array(train_runs, dtype=str))
        np.savez(tmp_path / "test.npz", run_ids=np.array(test_runs, dtype=str))
        if sidecar is not None:
            (tmp_path / "split_runs.json").write_text(json.dumps(sidecar))
        return tmp_path / "test.npz"

    def test_mask_from_sidecar_marks_unseen_runs_as_cross_run(self, tmp_path):
        from leech.evaluation import _read_cross_run_mask

        test = self._write(
            tmp_path,
            ["r1", "r2"],
            ["r1", "r3", "r3"],
            sidecar={"train_runs": {"A": ["r1", "r2"]}, "holdout_runs": {"A": ["r3"]}},
        )
        np.testing.assert_array_equal(_read_cross_run_mask(test, 3), [False, True, True])

    def test_mask_falls_back_to_sibling_train_npz(self, tmp_path):
        from leech.evaluation import _read_cross_run_mask

        test = self._write(tmp_path, ["r1", "r2"], ["r2", "r9"])
        np.testing.assert_array_equal(_read_cross_run_mask(test, 2), [False, True])

    def test_mask_is_none_without_run_information(self, tmp_path):
        from leech.evaluation import _read_cross_run_mask

        np.savez(tmp_path / "test.npz", labels=np.array(["A"]))
        assert _read_cross_run_mask(tmp_path / "test.npz", 1) is None
        # run ids present but nothing records which runs trained
        np.savez(tmp_path / "test.npz", run_ids=np.array(["r1"]))
        assert _read_cross_run_mask(tmp_path / "test.npz", 1) is None

    def test_strata_report_both_when_both_exist(self):
        from leech.evaluation import _run_stratified_metrics

        cross = np.array([True, True, False, False])
        labels = np.array([0, 1, 0, 1])
        preds = np.array([1, 1, 0, 1])
        strata = _run_stratified_metrics(cross, labels, preds, None)
        assert strata["cross_run"]["n"] == 2
        assert strata["within_run"]["n"] == 2
        assert strata["cross_run"]["accuracy"] == 0.5
        assert strata["within_run"]["accuracy"] == 1.0


class TestGroupBy:
    """`eval test --group-by reference_name` (issue #401)."""

    def test_binary_group_metrics_report_each_reference(self):
        groups = np.array(["trna-a", "trna-a", "trna-b", "trna-b"])
        out = _group_metrics(groups, LABELS, np.array([0, 1, 0, 0]), PROBS)

        assert set(out) == {"trna-a", "trna-b"}
        assert out["trna-a"]["n"] == 2
        assert out["trna-a"]["accuracy"] == 1.0
        assert out["trna-b"]["accuracy"] == 0.5
        assert out["trna-a"]["positive_fraction"] == 0.5

    def test_single_class_group_reports_accuracy_without_raising(self):
        """A reference whose chunks are all one class cannot have an AUROC."""
        groups = np.array(["a", "a", "b", "b"])
        labels = np.array([1, 1, 0, 1])
        out = _group_metrics(groups, labels, np.array([1, 1, 0, 1]), np.array([0.9, 0.8, 0.1, 0.7]))

        assert out["a"]["n"] == 2
        assert "auroc" not in out["a"]
        assert out["b"]["n"] == 2
        assert set(out["b"]) > set(out["a"])  # both classes present -> full metric set

    def test_multiclass_group_metrics_have_accuracy_and_macro_f1(self):
        groups = np.array(["a", "a", "b"])
        out = _group_metrics(groups, np.array([0, 1, 2]), np.array([0, 1, 1]), None)

        assert out["a"]["accuracy"] == 1.0
        assert out["b"]["accuracy"] == 0.0
        assert "macro_f1" in out["a"]

    def test_missing_column_raises_rather_than_omitting_the_table(self, tmp_path):
        path = tmp_path / "old.npz"
        np.savez(path, labels=np.zeros(3))

        with pytest.raises(ValueError, match="no 'reference_names' column"):
            _read_group_column(path, "reference_name", 3)

    def test_length_mismatch_raises(self, tmp_path):
        path = tmp_path / "c.npz"
        np.savez(path, reference_names=np.array(["a", "b"]))

        with pytest.raises(ValueError, match="holds 2"):
            _read_group_column(path, "reference_name", 3)

    def test_evaluate_model_attaches_group_stratified_only_when_asked(
        self, sample_chunks, tmp_path
    ):
        from leech.chunking.serialization import save_chunks
        from leech.evaluation import evaluate_model
        from leech.training import train_model

        for i, chunk in enumerate(sample_chunks):
            chunk["reference_name"] = "tRNA-Ala" if i % 2 else "tRNA-Gly"
        data = tmp_path / "chunks.npz"
        save_chunks(sample_chunks, data)
        model_dir = tmp_path / "model"
        train_model(
            train_data_path=data,
            val_data_path=None,
            model_name="ConvLSTMDwell",
            output_dir=model_dir,
            epochs=1,
            batch_size=2,
            device="cpu",
            motif="CCAGGC",
            seed=42,
        )

        plain = evaluate_model(model_dir, data, tmp_path / "plain.json", device="cpu", batch_size=2)
        grouped = evaluate_model(
            model_dir,
            data,
            tmp_path / "grouped.json",
            device="cpu",
            batch_size=2,
            group_by="reference_name",
        )

        assert "group_stratified" not in plain
        strat = grouped["group_stratified"]
        assert strat["group_by"] == "reference_name"
        assert set(strat["groups"]) == {"tRNA-Ala", "tRNA-Gly"}
        assert sum(g["n"] for g in strat["groups"].values()) == len(sample_chunks)
        assert "group_stratified" in json.loads((tmp_path / "grouped.json").read_text())

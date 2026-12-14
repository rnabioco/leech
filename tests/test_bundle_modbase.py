"""Standard MM/ML from bundle predict (issue #514, the S13 follow-up).

S13 wrote ``MM``/``ML``/``MN`` for a single binary model that declares a mod
code; ``leech predict --bundle --all`` wrote its ``aa``/``ac``/``pp`` vote
only. A bundle now writes them too when its members declare one modification
and are one binary task, and says why not otherwise. The SAM side is read back
with pysam's own parser, and the bundle's tags are held equal to the
single-model path's on the same member.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pysam
import pytest
import torch
from conftest import TRNA_BAM, TRNA_FIXTURES_AVAILABLE, TRNA_POD5, TRNA_REF

from leech.inference.bundle import _write_bundle_mega_batch, bundle_mod_tags
from leech.inference.helpers import InferenceSpec
from leech.modbase import ml_value

HEADER = {"HD": {"VN": "1.6"}, "SQ": [{"SN": "c", "LN": 1000}]}

#: tRNA fixture motif; its focus base (offset 2) is A, so the declaration is 6mA.
MOTIF, MOTIF_OFFSET = "CCAGGC", 2
DECL = {"mod_code": "a", "mod_canonical_base": "A"}


def _spec(**config) -> InferenceSpec:
    base = {"signal_len": 400, "kmer_len": 11, "motif": MOTIF, "motif_offset": MOTIF_OFFSET}
    return InferenceSpec.from_config({**base, **config}, motif=MOTIF, anchor="reference")


# ---------------------------------------------------------------------------
# Which bundles may write MM/ML
# ---------------------------------------------------------------------------


class TestBundleModTags:
    def test_undeclared_bundle_writes_none(self):
        assert bundle_mod_tags(_spec(), ["u_m"], {"u_m": ["u", "m"]}) is None

    def test_single_member_bundle_gets_a_writer(self):
        writer = bundle_mod_tags(_spec(**DECL), ["u_m"], {"u_m": ["u", "m"]})
        assert writer is not None
        assert (writer.mod_base, writer.mod_code) == ("A", "a")

    def test_replicate_members_of_one_task_get_a_writer(self):
        labels = {"seed1": ["u", "m"], "seed2": ["u", "m"]}
        assert bundle_mod_tags(_spec(**DECL), list(labels), labels) is not None

    def test_members_of_different_tasks_are_refused(self):
        labels = {"A_B": ["A", "B"], "A_C": ["A", "C"], "B_C": ["B", "C"]}
        with pytest.raises(ValueError, match="3 different binary tasks.*--pair"):
            bundle_mod_tags(_spec(**DECL), list(labels), labels)

    def test_a_declaration_the_motif_cannot_carry_is_refused(self):
        with pytest.raises(ValueError, match="cannot be the focus base"):
            bundle_mod_tags(
                _spec(mod_code="m", mod_canonical_base="C"), ["u_m"], {"u_m": ["u", "m"]}
            )


def _aln(seq: str) -> pysam.AlignedSegment:
    aln = pysam.AlignedSegment(pysam.AlignmentHeader.from_dict(HEADER))
    aln.query_name = "r"
    aln.query_sequence = seq
    aln.flag = 0
    aln.reference_id = 0
    aln.reference_start = 100
    aln.cigartuples = [(0, len(seq))]
    aln.query_qualities = pysam.qualitystring_to_array("I" * len(seq))
    return aln


def test_writer_averages_the_members_positive_probabilities(tmp_path):
    """Two replicate members: each site's ML is the mean of their two
    probabilities, and ``positions_per_read`` applies to MM/ML as to ``aa``."""
    labels = {"seed1": ["u", "m"], "seed2": ["u", "m"]}
    pairs = list(labels)
    writer = bundle_mod_tags(_spec(**DECL), pairs, labels)
    aln = _aln("CCAGGCTTCCAGGC")  # focus A at 2 and 10
    read_probs = {
        "r": {2: np.array([0.9, 0.7], dtype=np.float32), 10: np.array([0.1, 0.3])},
    }
    from leech.inference.aggregation import aggregate_pairwise

    with pysam.AlignmentFile(str(tmp_path / "o.bam"), "wb", header=HEADER) as out:
        n = _write_bundle_mega_batch(
            [aln], read_probs, pairs, {p: i for i, p in enumerate(pairs)},
            lambda ps, pr: aggregate_pairwise(ps, pr, pair_labels=labels),
            ",".join(pairs), out, False, 0, 0, None, mod_tags=writer,
        )  # fmt: skip
    assert n == 1
    calls = dict(aln.modified_bases_forward[("A", 0, "a")])
    assert calls == {2: ml_value(0.8), 10: ml_value(0.2)}
    assert aln.get_tag("MN") == len("CCAGGCTTCCAGGC")
    assert aln.has_tag("aa")  # the vote is written as before

    capped = _aln("CCAGGCTTCCAGGC")
    with pysam.AlignmentFile(str(tmp_path / "c.bam"), "wb", header=HEADER) as out:
        _write_bundle_mega_batch(
            [capped], read_probs, pairs, {p: i for i, p in enumerate(pairs)},
            lambda ps, pr: aggregate_pairwise(ps, pr, pair_labels=labels),
            ",".join(pairs), out, False, 0, 0, 1, mod_tags=writer,
        )  # fmt: skip
    assert dict(capped.modified_bases_forward[("A", 0, "a")]) == {2: ml_value(0.8)}


# ---------------------------------------------------------------------------
# Bundling refuses members that disagree
# ---------------------------------------------------------------------------


def _member_dir(tmp_path: Path, name: str, **overrides) -> Path:
    from test_inference import _ARCH_CONFIG, _model_kwargs

    from leech.models import get_model

    config = {
        "model_name": "ConvLSTMDwell",
        **_ARCH_CONFIG,
        "motif": MOTIF,
        "motif_offset": MOTIF_OFFSET,
        "label_map": {"unmod": 0, "mod": 1},
        **overrides,
    }
    directory = tmp_path / "members" / name
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(json.dumps(config))
    torch.manual_seed(0)
    model = get_model("ConvLSTMDwell", **_model_kwargs())
    torch.save({"model_state_dict": model.state_dict()}, directory / "model_best.pt")
    return directory


@pytest.mark.parametrize(
    ("first", "second", "shown"),
    [
        (DECL, {}, "none"),
        (DECL, {"mod_code": "17596", "mod_canonical_base": "A"}, "A\\+17596"),
    ],
)
def test_bundling_refuses_members_that_disagree_on_the_declaration(tmp_path, first, second, shown):
    from leech.bundling import create_bundle

    dirs = {
        "a_first": _member_dir(tmp_path, "a_first", **first),
        "b_second": _member_dir(tmp_path, "b_second", **second),
    }
    with pytest.raises(ValueError, match=f"declares modification {shown}.*one MM/ML"):
        create_bundle(dirs, tmp_path / "bundle.pt", "pairwise", "0.1.0")


# ---------------------------------------------------------------------------
# End to end: the bundle writes what the single-model path writes
# ---------------------------------------------------------------------------


def _mod_calls(path: Path) -> dict[str, dict[int, int]]:
    with pysam.AlignmentFile(str(path), "rb", check_sq=False) as bam:
        return {
            r.query_name: dict(r.modified_bases_forward.get(("A", 0, "a"), []))
            for r in bam
            if r.has_tag("MM")
        }


@pytest.mark.skipif(not TRNA_FIXTURES_AVAILABLE, reason="tRNA fixtures not available")
def test_single_member_bundle_matches_the_single_model_path(tmp_path):
    from leech.bundling import create_bundle, load_model_from_bundle
    from leech.inference import run_bundle_inference, run_inference

    bundle_path = create_bundle(
        {"unmod_mod": _member_dir(tmp_path, "unmod_mod", **DECL)},
        tmp_path / "bundle.pt",
        "pairwise",
        "0.1.0",
    )
    common = {
        "pod5_path": TRNA_POD5,
        "bam_path": TRNA_BAM,
        "device": "cpu",
        "batch_size": 16,
        "reverse_signal": True,
        "reference_fasta": TRNA_REF,
        "backend": "python",
        "min_mapq": 0,
    }
    run_bundle_inference(bundle_path=bundle_path, output_path=tmp_path / "b.bam", **common)
    model, config = load_model_from_bundle(bundle_path, "unmod_mod", device="cpu")
    run_inference(model_and_config=(model, config), output_path=tmp_path / "s.bam", **common)

    from_bundle = _mod_calls(tmp_path / "b.bam")
    assert from_bundle, "the bundle wrote no MM/ML"
    assert from_bundle == _mod_calls(tmp_path / "s.bam")


@pytest.mark.skipif(not TRNA_FIXTURES_AVAILABLE, reason="tRNA fixtures not available")
def test_undeclared_bundle_output_has_no_mm(tmp_path):
    from leech.bundling import create_bundle
    from leech.inference import run_bundle_inference

    bundle_path = create_bundle(
        {"unmod_mod": _member_dir(tmp_path, "unmod_mod")},
        tmp_path / "bundle.pt",
        "pairwise",
        "0.1.0",
    )
    out = tmp_path / "b.bam"
    run_bundle_inference(
        bundle_path=bundle_path,
        pod5_path=TRNA_POD5,
        bam_path=TRNA_BAM,
        output_path=out,
        device="cpu",
        batch_size=16,
        reverse_signal=True,
        reference_fasta=TRNA_REF,
        backend="python",
    )

    def mm_by_read(path):
        with pysam.AlignmentFile(str(path), "rb", check_sq=False) as bam:
            return {r.query_name: r.get_tag("MM") if r.has_tag("MM") else None for r in bam}

    with pysam.AlignmentFile(str(out), "rb", check_sq=False) as bam:
        assert any(r.has_tag("aa") for r in bam)
    # Whatever MM the basecaller wrote passes through untouched.
    out_mm = mm_by_read(out)
    in_mm = mm_by_read(TRNA_BAM)
    assert out_mm == {rid: in_mm[rid] for rid in out_mm}

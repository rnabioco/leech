"""Orientation at predict, and prediction-tag hygiene (issue #514, S8b).

Prepare orients reverse-strand reads (S8a); a model trained on such a corpus
records ``strand_policy: "both"`` and predict must apply the same orientation on
every extraction path, taking the policy from the model -- there is no CLI flag.
"""

from __future__ import annotations

import pysam
import pytest
import torch
from conftest import CAN_BAM, CAN_FIXTURES_AVAILABLE, CAN_POD5
from legacy_bam_helpers import collect_read_infos

from leech.configs import ChunkConfig, LabelConfig, MotifConfig, PrepareConfig, SignalConfig
from leech.inference.helpers import (
    InferenceSpec,
    _write_multisite_tags,
    collect_bam_metadata_for_rust,
)
from leech.io.motif_search import get_motif_searcher
from leech.io.orientation import (
    orient_read_info,
    output_bam_header,
    predict_motif_mode,
    reverse_complement,
)

pytestmark = pytest.mark.skipif(not CAN_FIXTURES_AVAILABLE, reason="DNA fixtures not available")

N_REVERSE = 4


# ---------------------------------------------------------------------------
# Tag hygiene
# ---------------------------------------------------------------------------


def _record():
    aln = pysam.AlignedSegment()
    aln.query_name = "r"
    aln.query_sequence = "ACGT"
    return aln


def test_multisite_positions_do_not_use_dorados_split_read_tag():
    """dorado writes ``sp`` on split reads; leech's per-site positions are ``lp``."""
    aln = _record()
    _write_multisite_tags(aln, [3, 7], ["A", "B"], [0.9, 0.8], raw=False)
    assert list(aln.get_tag("lp")) == [3, 7]
    assert not aln.has_tag("sp")


def test_binary_path_never_writes_a_lone_ml(tmp_path):
    """ML without MM is not a valid modified-base record; the binary scores are ``lm``."""
    from leech.inference.helpers import _write_mega_batch_predictions

    aln = _record()
    header = {"HD": {"VN": "1.6"}, "SQ": [{"SN": "c", "LN": 10}]}
    with pysam.AlignmentFile(str(tmp_path / "o.bam"), "wb", header=header) as out:
        n = _write_mega_batch_predictions(
            [aln],
            {"r": [(2, 0.75)]},
            out,
            is_multiclass=False,
            int_to_label=None,
            class_names_str=None,
            raw=False,
            min_confidence=0,
            min_margin=0,
        )
    assert n == 1
    assert list(aln.get_tag("MP")) == [2]
    assert list(aln.get_tag("lm")) == [round(0.75 * 255)]
    assert not aln.has_tag("ML") and not aln.has_tag("MM")


# ---------------------------------------------------------------------------
# The policy comes from the model
# ---------------------------------------------------------------------------


def _spec(config, anchor="reference"):
    return InferenceSpec.from_config(
        {"signal_len": 400, "kmer_len": 11, "motif": "CG", **config},
        motif="CG",
        anchor=anchor,
        reverse_signal=config.get("reverse_signal", True),
    )


def test_spec_reads_the_models_strand_policy():
    assert _spec({"strand_policy": "both", "reverse_signal": False}).strand_policy == "both"
    # A checkpoint from before S8 never saw a reverse-strand read.
    assert _spec({}).strand_policy == "forward"


def test_spec_refuses_an_unknown_or_unservable_policy():
    with pytest.raises(ValueError, match="strand_policy"):
        _spec({"strand_policy": "minus"})
    with pytest.raises(ValueError, match="anchor=reference"):
        _spec({"strand_policy": "both", "anchor": "basecall"}, anchor="basecall")


def test_predict_searches_the_oriented_sequence_under_both():
    refs = {"chr": "ACGT"}
    assert predict_motif_mode(refs, "both") == "bam"
    assert predict_motif_mode(refs, "forward") == "fasta"
    assert predict_motif_mode(None, "forward") == "bam"


def test_output_header_states_the_policy():
    with pysam.AlignmentFile(str(CAN_BAM), "rb") as bam:
        header = output_bam_header(bam, "both")
    assert any("strand_policy=both" in co for co in header["CO"])


def test_bundle_members_must_agree_on_strand_policy(tmp_path):
    import json

    from leech.bundling import _validate_arch_match

    ref = {"model_name": "ConvLSTMDwell", "strand_policy": "both"}
    member = tmp_path / "m"
    member.mkdir()
    (member / "config.json").write_text(json.dumps({**ref, "strand_policy": "forward"}))
    from leech.bundling import _load_config

    _, ref_arch = _load_config(member)
    with pytest.raises(ValueError, match="strand_policy"):
        _validate_arch_match(member, "a_b", ref_arch, ref)


# ---------------------------------------------------------------------------
# Prepare and predict see the same oriented read
# ---------------------------------------------------------------------------


def test_rust_metadata_collector_orients_reverse_reads_like_prepare():
    """``collect_bam_metadata_for_rust`` (both Rust predict paths) hands Rust the
    same read-order sequence, CIGAR, reference and focus positions that prepare
    builds from the same alignment."""
    from leech.preparation.parallel import _find_motif_positions

    with pysam.AlignmentFile(str(CAN_BAM), "rb") as bam:
        alns = [a for a in bam if a.is_reverse]
    assert len(alns) == N_REVERSE
    searcher = get_motif_searcher("bam", anchor="reference")
    rids, seqs, _, _, _, _, positions, cigars, refs, _ = collect_bam_metadata_for_rust(
        alns,
        motif="CG",
        motif_offset=0,
        motif_searcher=searcher,
        anchor="reference",
        reference_sequences=None,
    )
    assert rids
    prep_cfg = PrepareConfig(
        pod5_path=CAN_POD5,
        signal=SignalConfig(reverse_signal=False, refine_signal_map=False, signal_refiner=None),
        motif=MotifConfig(motif="CG", motif_offset=0, motif_reference="bam"),
        chunk=ChunkConfig(),
        labeling=LabelConfig(),
        strand="both",
    )
    by_id = {a.query_name: a for a in alns}
    oriented = {ri.read_id: orient_read_info(ri) for ri in collect_read_infos(CAN_BAM)}
    for rid, seq, pos, cigar, ref in zip(rids, seqs, positions, cigars, refs, strict=True):
        aln = by_id[rid]
        assert seq == reverse_complement(aln.query_sequence)
        assert cigar == list(aln.cigartuples)[::-1]
        assert ref == reverse_complement(aln.get_reference_sequence())
        ri = oriented[rid]
        assert (seq, cigar, ref) == (ri.sequence, ri.cigar_tuples, ri.reference_sequence)
        assert pos == [m.position for m in _find_motif_positions(ri, searcher, prep_cfg)]


# ---------------------------------------------------------------------------
# End to end: a strand_policy "both" model scores minus-strand reads
# ---------------------------------------------------------------------------


def _model_and_config(strand_policy):
    from leech.models import get_model

    arch = {
        "signal_len": 400,
        "kmer_len": 11,
        "num_features": 9,
        "conv_channels": [4, 16, 64],
        "lstm_hidden": 32,
        "dropout": 0.0,
    }
    torch.manual_seed(0)
    model = get_model("ConvLSTMDwell", num_out=2, **arch)
    model.eval()
    config = {
        "model_name": "ConvLSTMDwell",
        **arch,
        "num_out": 2,
        "label_map": {"a": 0, "b": 1},
        "motif": "CG",
        "motif_offset": 0,
        "motif_reference": "bam",
        "anchor": "reference",
        "reverse_signal": False,
        "refine_signal_map": False,
        "seq_encoding": "base_onehot",
        "chemistry": "dna-r10",
        "strand_policy": strand_policy,
    }
    return model, config


def _write_reference_from_md(path):
    """A FASTA for the DNA fixture, built from its reads' MD-derived slices
    (N elsewhere): enough for a forward-policy model's reference-mode search,
    and for "both" to resolve each read from it one indexed slice at a time."""
    with pysam.AlignmentFile(str(CAN_BAM), "rb") as bam:
        contigs = {
            name: ["N"] * length for name, length in zip(bam.references, bam.lengths, strict=True)
        }
        for aln in bam:
            if aln.is_unmapped:
                continue
            ref = aln.get_reference_sequence().upper()
            contigs[aln.reference_name][aln.reference_start : aln.reference_end] = list(ref)
    with open(path, "w") as fh:
        for name, bases in contigs.items():
            fh.write(f">{name}\n{''.join(bases)}\n")
    pysam.faidx(str(path))


def _predict(tmp_path, strand_policy, backend):
    from leech.inference import run_inference

    out = tmp_path / f"{strand_policy}_{backend}.bam"
    bam = tmp_path / "can.bam"  # predict counts reads from the index; the fixture has none
    fasta = tmp_path / "can_ref.fa"
    if not bam.exists():
        import shutil

        shutil.copy(CAN_BAM, bam)
        pysam.index(str(bam))
        _write_reference_from_md(fasta)
    run_inference(
        model_and_config=_model_and_config(strand_policy),
        pod5_path=CAN_POD5,
        bam_path=bam,
        output_path=out,
        device="cpu",
        batch_size=16,
        reverse_signal=False,
        raw=True,
        backend=backend,
        reference_fasta=fasta,
    )
    with pysam.AlignmentFile(str(out), "rb") as bam:
        cos = bam.header.to_dict().get("CO", [])
        scored = {
            r.query_name: (r.is_reverse, [float(x) for x in r.get_tag("pp")])
            for r in bam
            if r.has_tag("pp")
        }
    return scored, cos


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_both_model_scores_minus_strand_reads(tmp_path, backend):
    if backend == "rust":
        pytest.importorskip("leech_core")
    scored, cos = _predict(tmp_path, "both", backend)
    assert any(is_rev for is_rev, _ in scored.values()), "no minus-strand read was scored"
    assert any("strand_policy=both" in c for c in cos)
    fwd, _ = _predict(tmp_path, "forward", backend)
    assert fwd and not any(is_rev for is_rev, _ in fwd.values())


def test_minus_strand_scores_agree_across_backends(tmp_path):
    pytest.importorskip("leech_core")
    py, _ = _predict(tmp_path, "both", "python")
    rs, _ = _predict(tmp_path, "both", "rust")
    minus = {k for k, (rev, _) in py.items() if rev}
    assert minus and minus == {k for k, (rev, _) in rs.items() if rev}
    for k in minus:
        assert py[k][1] == pytest.approx(rs[k][1], abs=1e-3)

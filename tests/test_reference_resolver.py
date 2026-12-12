"""One per-read reference resolver, no silent re-anchoring (issue #514, S4).

A read with no MD tag used to fall back to basecall anchoring without a word,
while FASTA-mode motif search still returned reference-relative positions. Now:
MD first, FASTA second, compared when both exist; a read with neither (or whose
two disagree) is skipped and counted; none resolving raises naming the fix.
"""

from __future__ import annotations

import pysam
import pytest
from conftest import TRNA_BAM, TRNA_FIXTURES_AVAILABLE, TRNA_POD5, TRNA_REF

from leech.configs import ChunkConfig, LabelConfig, MotifConfig, PrepareConfig, SignalConfig
from leech.io import get_reference_sequences
from leech.io.reference import (
    ReferenceUnresolvedError,
    raise_if_no_reference_resolved,
    resolve_alignment_reference,
    resolve_reference,
)
from leech.preparation.parallel import prepare_training_data_parallel

pytestmark = pytest.mark.skipif(not TRNA_FIXTURES_AVAILABLE, reason="tRNA fixtures not available")


# --- the pure rule --------------------------------------------------------


@pytest.mark.parametrize(
    ("md", "fasta", "expected"),
    [
        ("ACGT", None, ("ACGT", "md")),
        (None, "ACGT", ("ACGT", "fasta")),
        ("ACGT", "ACGT", ("ACGT", "md+fasta")),
        ("ACGT", "acgt", ("ACGT", "md+fasta")),  # soft-masked FASTA
        ("ACNT", "ACGT", ("ACNT", "md+fasta")),  # N matches anything
        ("ACGT", "ACGA", (None, "mismatch")),
        ("ACGT", "ACG", (None, "mismatch")),
        (None, None, (None, "none")),
    ],
)
def test_resolve_reference(md, fasta, expected):
    assert resolve_reference(md, fasta) == expected


# --- prepare --------------------------------------------------------------


@pytest.fixture
def rust_backend():
    pytest.importorskip("leech_core")
    from leech._rust_accel import HAS_RUST, _rs_extract_training_chunks

    if not HAS_RUST or _rs_extract_training_chunks is None:
        pytest.skip("leech_core Rust acceleration not available")


def _strip_md(tmp_path, keep_md_for=0):
    """tRNA BAM with the MD tag removed from all but the first ``keep_md_for`` reads."""
    out = tmp_path / "no_md.bam"
    with pysam.AlignmentFile(str(TRNA_BAM), "rb") as src:
        with pysam.AlignmentFile(str(out), "wb", header=src.header) as dst:
            for i, aln in enumerate(src):
                if i >= keep_md_for:
                    aln.set_tag("MD", None)
                dst.write(aln)
    return out


def _config(*, fasta=True, refs=None, fasta_path=None):
    """``fasta``: FASTA-mode motif search over a loaded dict; ``fasta_path``: an
    indexed FASTA on disk the resolver may slice (default: follows ``fasta``)."""
    fasta_path = fasta if fasta_path is None else fasta_path
    refs = refs if refs is not None else get_reference_sequences(TRNA_BAM, TRNA_REF)
    return PrepareConfig(
        pod5_path=TRNA_POD5,
        signal=SignalConfig(
            reverse_signal=True,
            anchor="reference",
            refine_signal_map=False,
            signal_refiner=None,
        ),
        motif=MotifConfig(
            motif="CCAGGC",
            motif_offset=2,
            motif_reference="fasta" if fasta else "bam",
            reference_sequences=refs if fasta else None,
        ),
        chunk=ChunkConfig(signal_context=(200, 200)),
        labeling=LabelConfig(label="Ala", label_int=1),
        reference_fasta=TRNA_REF if fasta_path else None,
    )


def _run(bam, config):
    return prepare_training_data_parallel(
        bam, config, num_workers=1, chunk_size=7, backend_choice="rust"
    )


def test_md_only_resolves_from_md(rust_backend):
    chunks, stats = _run(TRNA_BAM, _config(fasta=False))
    assert stats["reference_source"] == {"md": 20}
    assert stats["reads_unresolved_reference"] == 0
    assert chunks or stats["total_chunks"] > 0


def test_md_and_fasta_agree(rust_backend):
    _, stats = _run(TRNA_BAM, _config(fasta=True))
    assert stats["reference_source"] == {"md+fasta": 20}


def test_fasta_resolves_a_bam_without_md_and_matches_the_md_run(rust_backend, tmp_path):
    _, with_md = _run(TRNA_BAM, _config(fasta=True))
    _, without_md = _run(_strip_md(tmp_path), _config(fasta=True))
    assert without_md["reference_source"] == {"fasta": 20}
    assert without_md["total_chunks"] == with_md["total_chunks"]


def test_an_indexed_fasta_path_resolves_without_loading_it(rust_backend, tmp_path):
    """``--reference-fasta`` with basecall-mode motif search: no dict, the
    resolver slices the indexed file."""
    _, stats = _run(_strip_md(tmp_path), _config(fasta=False, fasta_path=True))
    assert stats["reference_source"] == {"fasta": 20}


def test_reads_with_no_reference_are_skipped_and_counted_not_reanchored(rust_backend, tmp_path):
    bam = _strip_md(tmp_path, keep_md_for=8)
    _, stats = _run(bam, _config(fasta=False))
    assert stats["reference_source"] == {"md": 8, "none": 12}
    assert stats["reads_unresolved_reference"] == 12
    assert stats["attrition"]["Ala"]["lost"]["no_reference"] == 12
    # Not folded into "no motif": the yield line must be able to tell them apart.
    assert stats["reads_without_motif"] <= 8


def test_none_resolving_raises_naming_the_fix(rust_backend, tmp_path):
    with pytest.raises(
        RuntimeError, match=r"none of the 20 reads.*minimap2 --MD.*--reference-fasta"
    ):
        _run(_strip_md(tmp_path), _config(fasta=False))


def test_a_fasta_that_disagrees_with_md_is_not_trusted(rust_backend):
    refs = {k: v[::-1] for k, v in get_reference_sequences(TRNA_BAM, TRNA_REF).items()}
    with pytest.raises(RuntimeError, match="disagreed with the FASTA"):
        _run(TRNA_BAM, _config(fasta=True, refs=refs))


# --- predict --------------------------------------------------------------


def _alignments(bam):
    with pysam.AlignmentFile(str(bam), "rb") as f:
        return list(f)


def test_predict_resolver_uses_md_then_fasta_and_refuses_neither(tmp_path):
    refs = get_reference_sequences(TRNA_BAM, TRNA_REF)
    with_md = _alignments(TRNA_BAM)[0]
    seq, source = resolve_alignment_reference(with_md, refs)
    assert source == "md+fasta"
    assert seq == with_md.get_reference_sequence()

    no_md = _alignments(_strip_md(tmp_path))[0]
    assert resolve_alignment_reference(no_md, refs)[1] == "fasta"
    with pytest.raises(ReferenceUnresolvedError, match="no MD tag"):
        resolve_alignment_reference(no_md, None)


def test_predict_raises_when_no_read_resolved():
    raise_if_no_reference_resolved({"md": 3}, anchor="reference")
    raise_if_no_reference_resolved({"none": 3}, anchor="basecall")
    raise_if_no_reference_resolved({}, anchor="reference")
    with pytest.raises(ReferenceUnresolvedError, match="minimap2 --MD"):
        raise_if_no_reference_resolved({"none": 3, "mismatch": 1}, anchor="reference")

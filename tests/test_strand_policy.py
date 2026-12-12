"""Reverse-strand alignments and split reads are excluded and counted (issue #514, S3).

BAM SEQ/CIGAR/MD are reference-forward while ``mv``/``ts``/``ns`` are in read
order, so a reverse-strand alignment processed as forward is registered against
the wrong bases (``test_reverse_strand_reads_do_not_register_unoriented``). Until
orientation lands (S8) they are excluded, in a named counter, on every path.
"""

from __future__ import annotations

import pysam
import pytest
from conftest import CAN_BAM, CAN_POD5

from leech.configs import (
    ChunkConfig,
    LabelConfig,
    MotifConfig,
    PrepareConfig,
    SignalConfig,
)
from leech.io.bam_reader import (
    BamFilterStats,
    iter_bam_alignments,
    iter_read_info_batches,
    raise_if_strand_excluded_everything,
)
from leech.preparation.parallel import prepare_training_data_parallel

N_FORWARD, N_REVERSE = 10, 4  # the can_* fixture


def _write_bam(path, records, tag=None):
    with pysam.AlignmentFile(str(CAN_BAM), "rb") as src:
        with pysam.AlignmentFile(str(path), "wb", header=src.header) as out:
            for aln in records(src):
                if tag is not None:
                    aln.set_tag(*tag)
                out.write(aln)
    return path


@pytest.fixture
def rust_backend():
    """Prepare runs through the Rust backend (threads) here: the Python backend's
    ``mp.Pool`` forks, and forking a process that has already touched rayon can
    hang (see CLAUDE.md, "A test that exercises the real ``mp.Pool``...")."""
    pytest.importorskip("leech_core")
    from leech._rust_accel import HAS_RUST, _rs_extract_training_chunks

    if not HAS_RUST or _rs_extract_training_chunks is None:
        pytest.skip("leech_core Rust acceleration not available")


def _config():
    return PrepareConfig(
        pod5_path=CAN_POD5,
        signal=SignalConfig(
            reverse_signal=False,
            anchor="basecall",
            refine_signal_map=False,
            signal_refiner=None,
        ),
        motif=MotifConfig(motif="CG", motif_offset=0, motif_reference="bam"),
        chunk=ChunkConfig(signal_context=(200, 200)),
        labeling=LabelConfig(label="dna", label_int=1),
    )


def test_reverse_strand_alignments_are_excluded_and_counted():
    stats = BamFilterStats()
    kept = list(iter_bam_alignments(CAN_BAM, stats=stats))
    assert len(kept) == N_FORWARD
    assert not any(a.is_reverse for a in kept)
    assert stats.reverse_strand == N_REVERSE
    assert stats.total_dropped == N_REVERSE
    assert "reverse-strand alignments=4" in stats.summary()


def test_reverse_strand_can_be_requested_explicitly():
    assert len(list(iter_bam_alignments(CAN_BAM, include_reverse=True))) == N_FORWARD + N_REVERSE


def test_split_reads_have_their_own_bucket(tmp_path):
    bam = _write_bam(
        tmp_path / "split.bam",
        lambda src: [a for a in src if not a.is_reverse][:3],
        tag=("pi", "0123abcd-parent"),
    )
    stats = BamFilterStats()
    assert list(iter_bam_alignments(bam, stats=stats)) == []
    assert stats.split_reads == 3
    assert stats.reverse_strand == 0
    assert len(list(iter_bam_alignments(bam, include_split=True))) == 3


def test_read_info_batches_report_the_counters():
    stats = BamFilterStats()
    n = sum(len(b) for b in iter_read_info_batches(CAN_BAM, stats=stats))
    assert n == N_FORWARD
    assert stats.reverse_strand == N_REVERSE


def test_prepare_counts_them_and_records_the_policy(rust_backend):
    _, stats = prepare_training_data_parallel(
        CAN_BAM, _config(), num_workers=1, chunk_size=5, backend_choice="rust"
    )
    assert stats["total_reads"] == N_FORWARD
    assert stats["bam_filter"]["reverse_strand"] == N_REVERSE
    assert _config().to_dict()["strand_policy"] == "forward"


def test_prepare_raises_when_nothing_but_reverse_strand_remains(tmp_path, rust_backend):
    bam = _write_bam(tmp_path / "rev.bam", lambda src: [a for a in src if a.is_reverse])
    with pytest.raises(RuntimeError, match=r"No reads remain.*4 reverse-strand"):
        prepare_training_data_parallel(
            bam, _config(), num_workers=1, chunk_size=5, backend_choice="rust"
        )


def test_the_helper_is_silent_unless_exclusion_emptied_the_run():
    raise_if_strand_excluded_everything(BamFilterStats(reverse_strand=3), n_reads=5)
    raise_if_strand_excluded_everything(BamFilterStats(), n_reads=0)
    with pytest.raises(RuntimeError, match="reverse-strand"):
        raise_if_strand_excluded_everything(BamFilterStats(reverse_strand=3), n_reads=0)

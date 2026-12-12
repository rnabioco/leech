"""BamFilterStats counts records dropped at read time."""

import pysam

from leech.io.bam_reader import BamFilterStats, iter_bam_alignments, iter_bam_batches


def _make_bam(path):
    header = {"HD": {"VN": "1.6"}, "SQ": [{"SN": "ref", "LN": 100}]}
    with pysam.AlignmentFile(str(path), "wb", header=header) as out:

        def rec(name, flag=0, mapq=60, tags=True):
            a = pysam.AlignedSegment(out.header)
            a.query_name = name
            a.query_sequence = "ACGT"
            a.flag = flag
            a.reference_id = 0 if not flag & 4 else -1
            a.reference_start = 0
            a.mapping_quality = mapq
            a.cigarstring = "4M" if not flag & 4 else None
            if tags:
                a.set_tag("mv", [5, 1, 0, 1, 1])
                a.set_tag("ns", 20)
            out.write(a)

        rec("ok")
        rec("unmapped", flag=4)
        rec("secondary", flag=256)
        rec("supp", flag=2048)
        rec("lowq", mapq=1)
        rec("notags", tags=False)


def test_drop_counts(tmp_path):
    bam = tmp_path / "a.bam"
    _make_bam(bam)
    stats = BamFilterStats()
    kept = list(iter_bam_alignments(bam, min_mapq=10, stats=stats))
    assert [a.query_name for a in kept] == ["ok"]
    assert stats.unmapped == 1
    assert stats.secondary == 1
    assert stats.supplementary == 1
    assert stats.below_min_mapq == 1
    assert stats.missing_tags == 1
    assert stats.total_dropped == 5
    assert "5 BAM records dropped" in stats.summary()


def test_batches_forward_stats(tmp_path):
    bam = tmp_path / "a.bam"
    _make_bam(bam)
    stats = BamFilterStats()
    batches = list(iter_bam_batches(bam, min_mapq=10, stats=stats))
    assert sum(len(b) for b in batches) == 1
    assert stats.total_dropped == 5

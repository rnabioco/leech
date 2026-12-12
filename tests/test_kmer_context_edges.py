"""kmer_context must reach the focus-base edge guards (issues #151, #288)."""

import numpy as np
import pytest

from leech.chunking import find_focus_bases
from leech.chunking.extractor import extract_training_chunks
from leech.configs import ChunkConfig, LabelConfig, MotifConfig


@pytest.mark.parametrize("k", [2, 5, 10])
def test_all_bases_fallback_skips_k_bases_each_edge(k):
    seq = "A" * 40
    got = [
        m.position for m in find_focus_bases("r", seq, None, MotifConfig(), None, kmer_context=k)
    ]
    assert got == list(range(k, len(seq) - k))


def test_default_matches_historical_five():
    seq = "A" * 40
    got = [m.position for m in find_focus_bases("r", seq, None, MotifConfig(), None)]
    assert got == list(range(5, 35))


class _StubRead:
    read_id = "r1"
    num_bases = 40
    metadata: dict = {}
    seq_to_sig_map = np.arange(41) * 10

    def __init__(self):
        self.positions = []

    def get_chunk(self, pos, config=None):
        self.positions.append(pos)
        return {"label": 1}


@pytest.mark.parametrize(
    ("k", "anchor", "expected"),
    [(2, 0, 2), (2, 399, 37), (10, 0, 10), (10, 399, 29), (5, 0, 5), (5, 399, 34)],
)
def test_focus_map_clips_with_kmer_context(k, anchor, expected):
    read = _StubRead()
    cfg = ChunkConfig(kmer_context=k)
    extract_training_chunks(read, MotifConfig(), cfg, LabelConfig(focus_map={"r1": (1, anchor)}))
    assert read.positions == [expected]

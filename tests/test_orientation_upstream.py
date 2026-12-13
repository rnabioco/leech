"""leech's orientation against escapepod's exported one (escapepod-rs#550).

escapepod v0.37.0 exports ``escapepod.orient_alignment``. leech keeps its own
:func:`leech.io.orientation.orient_alignment` anyway, because the two are not
the same function on every input, and deferring would change leech's output
on exactly the inputs where they differ:

* ``U`` -- leech complements it to ``A`` (a direct-RNA reference may spell
  uracil); escapepod passes it through, so that orienting twice returns the
  input, which ``U -> A -> T`` would not.
* IUPAC ambiguity codes -- escapepod complements them (``R <-> Y``,
  ``K <-> M``, ``B <-> V``, ``D <-> H``); leech leaves every code but ``N`` as
  it is.

On ``ACGTN`` (either case) the two must agree exactly, for every CIGAR. This
file pins both halves: the agreement, so leech's copy cannot drift from the
upstream rule where they share one, and the divergence, so whichever side
changes first turns a test red and the deferral can be reconsidered.
``escapepod`` exports no Python ``reverse_complement`` or
``reference_position``, so those stay local regardless.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

escapepod = pytest.importorskip("escapepod")
if not hasattr(escapepod, "orient_alignment"):
    pytest.skip("escapepod < 0.37.0 exports no orient_alignment", allow_module_level=True)

from leech.io.orientation import orient_alignment  # noqa: E402

#: pysam's integer CIGAR op codes, in order (BAM_CMATCH = 0 ... BAM_CDIFF = 8).
_OPS = "MIDNSHP=X"


def _upstream(seq: str, cigar, reference: str, is_reverse: bool):
    s, c, r = escapepod.orient_alignment(
        seq.encode(), [(_OPS[op], n) for op, n in cigar], reference.encode(), is_reverse
    )
    return bytes(s).decode(), [(_OPS.index(op), n) for op, n in c], bytes(r).decode()


def _leech(seq: str, cigar, reference: str, is_reverse: bool):
    s, c, r, _ = orient_alignment(seq, cigar, reference, is_reverse)
    return s, c, r


def _random_alignment(rng: random.Random):
    alphabet = "ACGTNacgtn"
    seq = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 60)))
    reference = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 60)))
    cigar = [(rng.randrange(len(_OPS)), rng.randint(1, 20)) for _ in range(rng.randint(1, 8))]
    return seq, cigar, reference


@pytest.mark.parametrize("is_reverse", [False, True])
@pytest.mark.parametrize("seed", range(25))
def test_orient_alignment_agrees_with_upstream_on_acgtn(seed, is_reverse):
    seq, cigar, reference = _random_alignment(random.Random(seed))
    assert _leech(seq, cigar, reference, is_reverse) == _upstream(seq, cigar, reference, is_reverse)


def test_per_base_arrays_turn_with_the_sequence():
    """The leech-only half: per-base arrays (qualities) reverse with SEQ."""
    qual = np.arange(5)
    seq, _, _, (q,) = orient_alignment("ACGTT", [(0, 5)], "ACGTT", True, per_base=[qual])
    assert seq == "AACGT"
    assert q.tolist() == [4, 3, 2, 1, 0]


def test_uracil_is_where_the_two_differ():
    """leech: U -> A. escapepod: U unchanged, to keep orientation an involution."""
    assert _leech("AU", [(0, 2)], "UU", True)[0] == "AT"
    assert _upstream("AU", [(0, 2)], "UU", True)[0] == "UT"


def test_iupac_codes_are_where_the_two_differ():
    """leech leaves R/Y/K/M/B/V/D/H as they are; escapepod complements them."""
    assert _leech("ARK", [(0, 3)], "B", True)[0] == "KRT"
    assert _upstream("ARK", [(0, 3)], "B", True)[0] == "MYT"
    assert _leech("A", [(0, 1)], "DB", True)[2] == "BD"
    assert _upstream("A", [(0, 1)], "DB", True)[2] == "VH"

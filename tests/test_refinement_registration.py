"""Registration of the base-to-signal map against a level table (issue #514, S0).

"Registration" is the Pearson r between each base's mean signal level under a
base-to-signal map and the level table's expected level for that base. It is a
measurement of whether the map and the table agree about where bases are, and
it is the only check in this repository that does not compare leech with
leech: ``tests/test_backend_parity.py`` holds the two backends equal, but both
call the same upstream refinement, so a defect in it is invisible there.

What these tests pin (numbers measured on the 14 DNA / 20 tRNA fixture reads):

- DNA R10.4.1 levels register at the table's dominant base (center 6, r ~ 0.57
  unrefined) and do **not** at the midpoint (center 4, r ~ 0).
- A reverse-strand alignment registers once oriented into read order (r ~ 0.58)
  and not as the BAM stores it (r ~ 0.007): S8 of #514 inverted the S0 test.
- Signal-map refinement must *keep* registration. Under escapepod < 0.36.0 it
  lost it (DNA 0.57 -> 0.02, RNA004 0.25 -> 0.00; rnabioco/escapepod-rs#546),
  where an independent port of Remora's DP reaches 0.97 / 0.90. Fixed in
  0.36.0; the two refinement tests below are now ordinary assertions.

The assertions use medians over reads and wide margins; they exist to separate
~0.5-0.9 from ~0, not to pin a third decimal.
"""

from __future__ import annotations

import numpy as np
import pytest
import reference_signal_refine as refsr
from conftest import (
    CAN_BAM,
    CAN_FIXTURES_AVAILABLE,
    CAN_POD5,
    LEVELS_FILE,
    TRNA_BAM,
    TRNA_FIXTURES_AVAILABLE,
    TRNA_POD5,
)
from legacy_bam_helpers import collect_read_infos

from leech.configs import SignalConfig
from leech.io import read_pod5_signal
from leech.io.orientation import orient_read_info
from leech.preparation.reader import build_leech_read
from leech.signal_refine import SigMapRefiner, extract_levels

#: The DNA table's dominant base (what ``escapepod.KmerTable.dominant_base``
#: returns for it; asserted in ``test_dominant_base_is_what_the_tests_assume``).
DNA_DOMINANT = 6
#: RNA004's dominant base. leech still uses the midpoint (4) for RNA004 -- D4 of
#: issue #514 -- so registration is measured at 3, where the table says the
#: signal lives, and not at what prepare currently does.
RNA_DOMINANT = 3

pytestmark = pytest.mark.skipif(
    not (CAN_FIXTURES_AVAILABLE and TRNA_FIXTURES_AVAILABLE), reason="fixtures not available"
)


def registration(signal, seq_to_sig_map, sequence, refiner, center_idx) -> float:
    """Pearson r of per-base mean signal against the table's expected level."""
    n = len(seq_to_sig_map) - 1
    expected = extract_levels(sequence, refiner.kmer_to_level, refiner.kmer_len, center_idx)[:n]
    means = np.array(
        [
            signal[seq_to_sig_map[i] : seq_to_sig_map[i + 1]].mean()
            if seq_to_sig_map[i + 1] > seq_to_sig_map[i]
            else np.nan
            for i in range(n)
        ]
    )
    ok = ~np.isnan(means) & (expected != 0)
    return float(np.corrcoef(means[ok], expected[ok])[0, 1])


def _read_registrations(
    bam,
    pod5,
    table,
    center_idx,
    *,
    reverse_signal,
    anchor,
    scale_iters=-1,
    oracle=False,
    strand=None,
    orient=True,
):
    """Registration per read, for reads of the requested strand.

    ``scale_iters=-1`` leaves the move-table map untouched (no refinement);
    ``oracle=True`` runs the frozen Remora port in ``tests/reference_signal_refine.py``
    over that untouched map instead of escapepod. ``orient=False`` processes a
    reverse-strand record as the BAM stores it (reference-forward), the
    pre-S8 behaviour, as a negative control.
    """
    out = []
    for ri in collect_read_infos(bam):
        if strand == "forward" and ri.is_reverse:
            continue
        if strand == "reverse" and not ri.is_reverse:
            continue
        if orient:
            ri = orient_read_info(ri)
        refiner = SigMapRefiner.from_table(table, scale_iters=scale_iters, center_idx=center_idx)
        refine = scale_iters >= 0
        config = SignalConfig(
            reverse_signal=reverse_signal,
            anchor=anchor,
            norm_method="median_mad",
            refine_signal_map=refine,
            refine_scale_iters=scale_iters,
            signal_refiner=refiner if refine else None,
        )
        raw, meta = read_pod5_signal(pod5, ri.read_id)
        read = build_leech_read(
            ri.read_id,
            ri.sequence,
            raw,
            ri.to_move_table(),
            config,
            metadata={},
            reference_sequence=ri.reference_sequence,
            cigar_tuples=ri.cigar_tuples,
            cal_offset=meta.get("calibration_offset"),
            cal_scale=meta.get("calibration_scale"),
        )
        seq_to_sig = read.seq_to_sig_map
        if oracle:
            levels = extract_levels(
                read.sequence, refiner.kmer_to_level, refiner.kmer_len, center_idx
            )
            seq_to_sig = refsr.refine_signal_mapping(
                read.signal.astype(np.float32),
                seq_to_sig.astype(np.int64),
                levels.astype(np.float64),
            )
        out.append(registration(read.signal, seq_to_sig, read.sequence, refiner, center_idx))
    assert out, "no reads selected"
    return out


def _dna(center_idx, **kw):
    return float(
        np.median(
            _read_registrations(
                CAN_BAM, CAN_POD5, LEVELS_FILE, center_idx, reverse_signal=False, **kw
            )
        )
    )


def _rna(center_idx, **kw):
    from leech.data import get_kmer_table

    return float(
        np.median(
            _read_registrations(
                TRNA_BAM, TRNA_POD5, get_kmer_table(), center_idx, reverse_signal=True, **kw
            )
        )
    )


def test_dominant_base_is_what_the_tests_assume():
    """The centers above are the tables' own, not a number these tests made up."""
    escapepod = pytest.importorskip("escapepod")
    from leech.data import get_kmer_table

    assert escapepod.KmerTable.from_file(str(LEVELS_FILE)).dominant_base == DNA_DOMINANT
    assert escapepod.KmerTable.from_file(str(get_kmer_table())).dominant_base == RNA_DOMINANT


@pytest.mark.parametrize("anchor", ["basecall", "reference"])
def test_dna_levels_register_at_dominant_center(anchor):
    r = _dna(DNA_DOMINANT, anchor=anchor, strand="forward")
    assert r >= 0.45, f"DNA levels register at r={r:.3f} at center {DNA_DOMINANT}"


@pytest.mark.parametrize("anchor", ["basecall", "reference"])
def test_dna_levels_do_not_register_at_midpoint(anchor):
    """The hard-coded midpoint (4 for a 9-mer) silently mis-attributes DNA levels."""
    r = _dna(4, anchor=anchor, strand="forward")
    assert abs(r) <= 0.15, f"DNA levels register at r={r:.3f} at the midpoint; expected ~0"


def test_reverse_strand_reads_register_after_orientation():
    """S8 of #514 inverted ``test_reverse_strand_reads_do_not_register_unoriented``.

    SEQ/CIGAR/MD are reference-forward while ``mv`` is in read order, so a
    reverse-strand record processed as stored does not register (the negative
    control); oriented by :func:`leech.io.orientation.orient_read_info` it
    registers like a forward read (~0.58 unrefined, measured).
    """
    unoriented = _dna(DNA_DOMINANT, anchor="reference", strand="reverse", orient=False)
    assert abs(unoriented) <= 0.15, f"unoriented reverse reads register at r={unoriented:.3f}"
    oriented = _dna(DNA_DOMINANT, anchor="reference", strand="reverse")
    assert oriented >= 0.45, f"oriented reverse-strand reads register at r={oriented:.3f}"


def test_reverse_strand_refined_registration():
    """Orientation and refinement together: the fixed DP keeps an oriented
    minus-strand read registered."""
    r = _dna(DNA_DOMINANT, anchor="reference", strand="reverse", scale_iters=2)
    assert r >= 0.9, f"refined oriented reverse-strand reads register at r={r:.3f}"


def test_reference_oracle_registers_dna():
    """An independent port of Remora's DP registers DNA, so the table, the
    center and the signal are right and it is refinement that loses it."""
    r = _dna(DNA_DOMINANT, anchor="basecall", strand="forward", oracle=True)
    assert r >= 0.9, f"Remora-port refinement registers DNA at r={r:.3f}"


def test_refinement_preserves_registration_dna():
    before = _dna(DNA_DOMINANT, anchor="reference", strand="forward")
    after = _dna(DNA_DOMINANT, anchor="reference", strand="forward", scale_iters=2)
    assert after >= before - 0.05, f"refinement moved DNA registration {before:.3f} -> {after:.3f}"
    # Measured on escapepod 0.36.0: 0.563 -> 0.982 (0.02 under the #546 defect).
    assert after >= 0.9, f"refined DNA registers at r={after:.3f}"


def test_refinement_preserves_registration_rna():
    before = _rna(RNA_DOMINANT, anchor="reference")
    after = _rna(RNA_DOMINANT, anchor="reference", scale_iters=2)
    assert after >= before - 0.05, f"refinement moved RNA registration {before:.3f} -> {after:.3f}"
    # Measured on escapepod 0.36.0: 0.245 -> 0.939 (0.00 under the #546 defect).
    assert after >= 0.8, f"refined RNA registers at r={after:.3f}"

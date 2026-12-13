"""Standard SAM ``MM``/``ML`` modified-base tags for binary predictions (#514 S13).

leech is a per-site classifier with class-name labels (#514 D10). It invents no
base alphabet. A model emits standard tags only when it *declares* what its
positive class means as a modification: a SAM mod code (a single letter such as
``m``, or a ChEBI number such as ``76792``) and the canonical base it modifies.
Without a declaration predict writes only leech's own ``MP``/``lm`` pair, as
before.

The rules this module enforces, all from the SAM tags specification
(SAMtags.pdf, section 1.7):

* ``MM`` and ``ML`` are written as a pair, never one alone.
* Positions are in the read's **original** orientation, the order the
  basecaller emitted. For a reverse-strand alignment that is the reverse
  complement of the stored SEQ. leech's oriented frame (``io.orientation``)
  is already read order, so a focus base needs no further turning, only
  mapping from the reference slice to the read under reference anchoring.
* The skip counts in ``MM`` count occurrences of the canonical base, not
  bases. ``?`` mode says nothing about the skipped occurrences: they were
  not called, and are not asserted unmodified.
* ``ML`` is uint8, the probability scaled to 256 bins (``floor(p * 256)``,
  capped at 255).
* ``MN`` records the SEQ length the positions refer to, so a downstream tool
  can detect a record whose SEQ was later changed under them.

A site is left out of the tags rather than guessed when it cannot be
represented: a deleted reference base, a read base that is not the canonical
base (a mismatch at the site), or a record with hard clips (its stored SEQ is
not the whole read). The counts are reported.
"""

from __future__ import annotations

import array
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

CANONICAL_BASES = ("A", "C", "G", "T", "U")

#: A single-letter SAM mod code, or a ChEBI identifier.
_MOD_CODE = re.compile(r"^(?:[a-zA-Z]|\d+)$")

_IUPAC = {
    "A": "A",
    "C": "C",
    "G": "G",
    "T": "TU",
    "U": "TU",
    "R": "AG",
    "Y": "CTU",
    "S": "CG",
    "W": "ATU",
    "K": "GTU",
    "M": "AC",
    "B": "CGTU",
    "D": "AGTU",
    "H": "ACTU",
    "V": "ACG",
    "N": "ACGTU",
}

_COMPLEMENT = str.maketrans("ACGTUNacgtun", "TGCAANtgcaan")

_M, _I, _D, _N, _S, _H, _P, _EQ, _X = range(9)


def _same_base(a: str, b: str) -> bool:
    a, b = a.upper(), b.upper()
    return a == b or {a, b} == {"T", "U"}


def validate_mod_declaration(
    mod_code: str | None,
    mod_base: str | None,
    *,
    motif: str | None = None,
    motif_offset: int = 0,
    num_out: int | None = None,
) -> tuple[str, str] | None:
    """``(mod_code, mod_base)`` normalised, or ``None`` when nothing is declared.

    Refuses half a declaration, a code or base the SAM spec cannot carry, a
    multiclass model (``MM``/``ML`` here is one probability per site, the
    positive class of a binary model), and a canonical base the motif's focus
    base cannot be.
    """
    if mod_code is None and mod_base is None:
        return None
    if mod_code is None or mod_base is None:
        raise ValueError(
            "--mod-code and --mod-base go together: a modification is a code AND the "
            "canonical base it modifies (e.g. --mod-code m --mod-base C for 5mC)."
        )
    mod_code = str(mod_code).strip()
    mod_base = str(mod_base).strip().upper()
    if not _MOD_CODE.match(mod_code):
        raise ValueError(
            f"--mod-code {mod_code!r} is not a SAM modification code: use one letter "
            "(m, h, a, ...) or a ChEBI number."
        )
    if mod_base not in CANONICAL_BASES:
        raise ValueError(
            f"--mod-base must be one of {', '.join(CANONICAL_BASES)}; got {mod_base!r}"
        )
    if num_out is not None and num_out > 1:
        raise ValueError(
            f"--mod-code declares one modification per site, but this model has {num_out} "
            "outputs (multiclass). MM/ML are written only for binary models."
        )
    if motif:
        if not 0 <= motif_offset < len(motif):
            raise ValueError(f"motif_offset {motif_offset} is outside motif {motif!r}")
        focus = motif[motif_offset].upper()
        allowed = _IUPAC.get(focus, "")
        if not any(_same_base(mod_base, b) for b in allowed):
            raise ValueError(
                f"--mod-base {mod_base} cannot be the focus base of motif {motif!r} at "
                f"offset {motif_offset} ({focus!r})."
            )
    return mod_code, mod_base


def ml_value(prob: float) -> int:
    """A probability as an ``ML`` byte: 256 equal bins, ``floor(p * 256)``."""
    if not math.isfinite(prob):
        raise ValueError(f"probability {prob!r} is not finite")
    return min(255, max(0, int(prob * 256)))


def read_order_sequence(seq: str, is_reverse: bool) -> str:
    """The stored SEQ in original read orientation."""
    return seq.translate(_COMPLEMENT)[::-1] if is_reverse else seq


def focus_to_read_position(
    base_idx: int,
    *,
    anchor: str,
    cigar: Sequence[tuple[int, int]] | None,
    is_reverse: bool,
    read_length: int,
) -> int | None:
    """Read-order index of a focus base, or ``None`` when no read base sits there.

    ``base_idx`` is in leech's oriented frame: an index into the read-order
    basecall under basecall anchoring, or into the read-order aligned reference
    slice under reference anchoring (``io.orientation.reference_position``).
    The latter walks the read-order CIGAR. A deleted or skipped reference base
    has no read base and gives ``None``.
    """
    if base_idx < 0:
        return None
    if anchor != "reference":
        return base_idx if base_idx < read_length else None
    if not cigar:
        return None
    ops = list(cigar)[::-1] if is_reverse else list(cigar)
    ref = query = 0
    for op, length in ops:
        if op in (_M, _EQ, _X):
            if ref <= base_idx < ref + length:
                return query + (base_idx - ref)
            ref += length
            query += length
        elif op in (_I, _S):
            query += length
        elif op in (_D, _N):
            if ref <= base_idx < ref + length:
                return None
            ref += length
    return None


@dataclass
class ModTagCounts:
    """Sites and records the writer could not represent, by reason."""

    sites_written: int = 0
    sites_deleted: int = 0
    sites_not_canonical: int = 0
    records_hard_clipped: int = 0
    records_written: int = 0
    replaced_existing: int = 0

    def summary(self) -> str:
        return (
            f"MM/ML: {self.sites_written} sites on {self.records_written} reads; "
            f"skipped {self.sites_deleted} at deleted reference bases, "
            f"{self.sites_not_canonical} where the read base is not the canonical base, "
            f"and {self.records_hard_clipped} hard-clipped records"
        )


def build_mm_ml(
    read_seq: str,
    positions: Sequence[int],
    probs: Sequence[float],
    mod_base: str,
    mod_code: str,
) -> tuple[str, list[int], int]:
    """``(MM entry, ML values, n_not_canonical)`` for sites in ``read_seq`` (read order).

    ``positions`` and ``probs`` are parallel. Sites are sorted; duplicate
    positions keep their first probability; a site whose read base is not
    ``mod_base`` is dropped and counted.
    """
    occurrences: dict[int, int] = {}
    k = 0
    for i, b in enumerate(read_seq):
        if _same_base(b, mod_base):
            occurrences[i] = k
            k += 1
    chosen: dict[int, float] = {}
    n_bad = 0
    for pos, prob in zip(positions, probs, strict=True):
        if pos in chosen:
            continue
        if pos not in occurrences:
            n_bad += 1
            continue
        chosen[pos] = prob
    skips: list[int] = []
    values: list[int] = []
    prev = -1
    for pos in sorted(chosen):
        idx = occurrences[pos]
        skips.append(idx - prev - 1)
        values.append(ml_value(chosen[pos]))
        prev = idx
    # The base letter in MM is as the basecaller reports it: T for DNA, and the
    # SAM spec has no U (RNA reads are stored with T).
    letter = "T" if mod_base == "U" else mod_base
    entry = f"{letter}+{mod_code}?" + "".join(f",{s}" for s in skips) + ";"
    return entry, values, n_bad


def _split_existing(mm: str, ml: Sequence[int]) -> list[tuple[str, list[int]]]:
    """An existing ``MM`` string and ``ML`` array as ``[(entry, values), ...]``."""
    out: list[tuple[str, list[int]]] = []
    i = 0
    values = list(ml)
    for entry in (e for e in mm.split(";") if e):
        n = entry.count(",")
        out.append((entry + ";", values[i : i + n]))
        i += n
    if i != len(values):
        raise ValueError(f"existing MM/ML disagree: MM has {i} calls, ML has {len(values)} values")
    return out


def _entry_key(entry: str) -> str:
    """``C+m`` of ``C+m?,0,1;`` -- what makes two entries the same modification."""
    head = entry.split(",", 1)[0].rstrip(";")
    return head.rstrip("?.")


def set_mod_tags(
    aln,
    sites: Sequence[tuple[int, float]],
    *,
    anchor: str,
    mod_code: str,
    mod_base: str,
    counts: ModTagCounts,
) -> bool:
    """Write ``MM``/``ML``/``MN`` for one record; ``True`` when written.

    ``sites`` are ``(base_idx, probability)`` in leech's oriented frame. An
    ``MM`` entry the record already carries for a *different* modification
    (dorado's own calls) is kept and ours appended. One for the *same*
    base+code is replaced and counted, so the record never holds two
    conflicting calls for one modification.
    """
    seq = aln.query_sequence
    cigar = aln.cigartuples
    if not seq:
        return False
    if cigar and any(op == _H for op, _ in cigar):
        counts.records_hard_clipped += 1
        return False
    is_reverse = bool(aln.is_reverse)
    read_seq = read_order_sequence(seq, is_reverse)
    positions: list[int] = []
    probs: list[float] = []
    for base_idx, prob in sites:
        pos = focus_to_read_position(
            int(base_idx),
            anchor=anchor,
            cigar=cigar,
            is_reverse=is_reverse,
            read_length=len(seq),
        )
        if pos is None:
            counts.sites_deleted += 1
            continue
        positions.append(pos)
        probs.append(float(prob))
    entry, values, n_bad = build_mm_ml(read_seq, positions, probs, mod_base, mod_code)
    counts.sites_not_canonical += n_bad
    if not values:
        return False

    existing: list[tuple[str, list[int]]] = []
    mm_tag = "MM" if aln.has_tag("MM") else ("Mm" if aln.has_tag("Mm") else None)
    if mm_tag is not None:
        ml_tag = "ML" if mm_tag == "MM" else "Ml"
        old_ml = list(aln.get_tag(ml_tag)) if aln.has_tag(ml_tag) else []
        existing = _split_existing(str(aln.get_tag(mm_tag)), old_ml)
        for tag in (mm_tag, ml_tag):
            if aln.has_tag(tag):
                aln.set_tag(tag, None)
    key = _entry_key(entry)
    kept = [(e, v) for e, v in existing if _entry_key(e) != key]
    if len(kept) != len(existing):
        counts.replaced_existing += 1
    mm = "".join(e for e, _ in kept) + entry
    ml = [x for _, v in kept for x in v] + values
    aln.set_tag("MM", mm, value_type="Z")
    aln.set_tag("ML", array.array("B", ml))
    aln.set_tag("MN", len(seq), value_type="i")
    counts.sites_written += len(values)
    counts.records_written += 1
    return True

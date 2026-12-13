"""Orient a reverse-strand alignment into read order (issue #514, S8).

A BAM record stores SEQ, the CIGAR and the MD-derived reference
*reference-forward*: for a reverse-strand alignment they are the reverse
complement of what the pore read. ``mv``/``ts``/``ns`` -- and the signal they
index -- are always in read order. Processing a reverse-strand record as if it
were forward therefore registers every base against the wrong signal
(``tests/test_refinement_registration.py``: r ~ 0.007 unoriented, ~0.58
oriented).

:func:`orient_alignment` is the one function that turns SEQ, the CIGAR, the
reference slice and any per-base array together, Remora's semantics: the
oriented read is the basecall as the pore produced it, the oriented reference
is the reverse complement of the aligned reference slice, and the CIGAR is
reversed so that it walks both from the first base sequenced. ``mv``/``ts``/
``ns`` never turn. Every consumer goes through :func:`orient_read_info` (or,
for a pysam record, the same core) -- a second implementation is how one half
of a pipeline ends up oriented and the other not.

:func:`reference_position` maps an index in the oriented reference slice back
to a 0-based genomic coordinate on the forward strand, which is what the
``ref_pos`` chunk column records.

**Why this is not escapepod's orientation.** escapepod >= 0.37.0 exports
``escapepod.orient_alignment`` (escapepod-rs#550), and the defer-to-upstream
rule would normally retire this copy. It does not here, because the two differ
in their complement: leech complements ``U`` to ``A`` and leaves IUPAC codes
other than ``N`` unchanged; escapepod passes ``U`` through (so that orienting
twice returns the input) and complements ``R/Y``, ``K/M``, ``B/V``, ``D/H``.
They agree exactly on ``ACGTN`` in either case.
``tests/test_orientation_upstream.py`` pins both the agreement and the
divergence. escapepod exports no Python ``reverse_complement`` or
``reference_position``. Defer once the complement rules match.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from leech.io.bam_reader import ReadInfo

#: ``--strand`` values. ``forward`` excludes reverse-strand alignments (S3);
#: ``both`` orients them (S8). Default ``both`` for DNA, ``forward`` for RNA (D6).
STRAND_POLICIES = ("forward", "both")

#: Strand labels recorded per chunk (``strands`` npz member). ``""`` = unknown
#: (a corpus or chunk from before S8).
FORWARD = "+"
REVERSE = "-"

_COMPLEMENT = str.maketrans("ACGTUNacgtun", "TGCAANtgcaan")


def reverse_complement(seq: str) -> str:
    """Reverse complement, preserving case; ``U`` complements to ``A``.

    IUPAC ambiguity codes other than ``N`` are left as they are (a reference
    carrying them is complemented only at A/C/G/T/U); they never reach the
    k-mer encoders as anything but "not ACGT".
    """
    return seq.translate(_COMPLEMENT)[::-1]


def orient_alignment(
    sequence: str,
    cigar_tuples: Sequence[tuple[int, int]] | None,
    reference_sequence: str | None,
    is_reverse: bool,
    per_base: Sequence[np.ndarray] = (),
) -> tuple[str, list[tuple[int, int]] | None, str | None, list[np.ndarray]]:
    """Return ``(sequence, cigar, reference, per_base)`` in read order.

    A forward alignment is returned unchanged (the per-base arrays are not
    copied). A reverse one has SEQ and the reference slice reverse-complemented,
    the CIGAR reversed and every per-base array (qualities and the like, one
    entry per query base) reversed -- together, so they can never disagree.
    """
    cigar = list(cigar_tuples) if cigar_tuples is not None else None
    if not is_reverse:
        return sequence, cigar, reference_sequence, list(per_base)
    for arr in per_base:
        if len(arr) != len(sequence):
            raise ValueError(
                f"per-base array of length {len(arr)} does not match the sequence "
                f"({len(sequence)} bases); refusing to orient arrays that disagree"
            )
    return (
        reverse_complement(sequence),
        cigar[::-1] if cigar is not None else None,
        reverse_complement(reference_sequence) if reference_sequence is not None else None,
        [np.asarray(arr)[::-1] for arr in per_base],
    )


def orient_read_info(read_info: ReadInfo) -> ReadInfo:
    """A read-order copy of ``read_info`` (the same object when forward).

    Never mutates its argument: the parity suite hands one list of ReadInfos to
    both backends, and a second call must see the reference-forward record, not
    a doubly-turned one. Idempotent: an already-oriented read is returned as is.

    Call it *after* the reference is resolved
    (``preparation.parallel._resolve_batch_references``): an MD-derived and a
    FASTA slice are both reference-forward, and the comparison between them
    must happen in that frame.
    """
    if not read_info.is_reverse or getattr(read_info, "oriented", False):
        return read_info
    reference = read_info.reference_sequence  # materializes the lazy MD reference
    seq, cigar, ref, _ = orient_alignment(
        read_info.sequence, read_info.cigar_tuples, reference, True
    )
    out = copy.copy(read_info)
    out.sequence = seq
    out.cigar_tuples = cigar
    out._aln = None
    out._reference_sequence = ref
    out.oriented = True
    return out


def strand_of(is_reverse: bool) -> str:
    return REVERSE if is_reverse else FORWARD


def reference_position(
    base_idx: int,
    reference_start: int | None,
    reference_end: int | None,
    is_reverse: bool,
    anchor: str,
) -> int:
    """0-based forward-strand genomic coordinate of a focus base, or ``-1``.

    Under ``anchor="reference"`` a focus base indexes the (oriented) aligned
    reference slice, so it maps straight back: ``reference_start + i`` on the
    forward strand, ``reference_end - 1 - i`` on the reverse. Under basecall
    anchoring the index is a query position and there is no single coordinate
    without walking the CIGAR; ``-1`` (unknown) is recorded instead.
    """
    if anchor != "reference" or reference_start is None or reference_end is None:
        return -1
    if base_idx < 0 or base_idx >= reference_end - reference_start:
        return -1
    return reference_end - 1 - base_idx if is_reverse else reference_start + base_idx


def stamp_orientation(chunks: list[dict], read_info: ReadInfo, anchor: str) -> None:
    """Set ``strand`` and ``ref_pos`` on every chunk of one read, in place.

    The one place both prepare backends stamp these, from the same ReadInfo.
    """
    strand = strand_of(bool(read_info.is_reverse))
    for chunk in chunks:
        chunk["strand"] = strand
        chunk["ref_pos"] = reference_position(
            int(chunk["base_idx"]),
            read_info.reference_start,
            read_info.reference_end,
            bool(read_info.is_reverse),
            anchor,
        )


def validate_strand_policy(strand: str, *, anchor: str, motif_reference: str, motif) -> None:
    """Refuse a ``--strand`` the rest of the configuration cannot honour.

    ``both`` needs reference anchoring (basecall-anchored DNA is a non-goal,
    D7), and cannot combine with FASTA-mode motif search: that searcher reads
    reference-forward coordinates off the alignment and would place a reverse
    read's motif on the wrong strand. ``--motif-reference bam`` under reference
    anchoring searches the oriented reference slice, which is the same search
    on the strand the pore read.
    """
    if strand not in STRAND_POLICIES:
        raise ValueError(f"unknown --strand {strand!r}; expected one of {STRAND_POLICIES}")
    if strand != "both":
        return
    if anchor != "reference":
        raise ValueError(
            "--strand both requires --anchor reference: reverse-strand reads are oriented "
            "against the aligned reference slice, and basecall-anchored DNA is not supported."
        )
    if motif is not None and motif_reference == "fasta":
        raise ValueError(
            "--strand both cannot be combined with --motif-reference fasta, which searches "
            "reference-forward coordinates and would place a reverse-strand read's motif on "
            "the wrong strand. Use --motif-reference bam (under --anchor reference it searches "
            "the oriented reference slice), or --strand forward."
        )


def predict_motif_mode(reference_sequences, strand_policy: str) -> str:
    """The motif searcher ``predict`` builds for a model's strand policy.

    ``fasta`` (reference coordinates off the alignment) when references are
    loaded, as before -- except under ``both``, where it would place a
    reverse-strand read's motif on the wrong strand and where training
    required ``--motif-reference bam`` anyway: the basecalled searcher over the
    oriented extraction sequence (the reference slice, under reference
    anchoring) is the same search on the strand the pore read.
    """
    if strand_policy == "both":
        return "bam"
    return "fasta" if reference_sequences else "bam"


def output_bam_header(bam_in, strand_policy: str) -> dict:
    """The input header plus one ``@CO`` line stating the strand policy applied.

    Positions in the prediction tags (``MP``, ``lp``) index the extraction
    sequence in read order; for a reverse-strand record under ``both`` that is
    the reverse complement of the aligned reference slice, so a consumer needs
    to know the policy to map them back (``reference_end - 1 - p``).
    """
    header = bam_in.header.to_dict()
    header.setdefault("CO", []).append(
        f"leech predict strand_policy={strand_policy}; prediction positions index the "
        "extraction sequence in read order (reverse-strand: reference_end - 1 - p)"
    )
    return header


def resolve_strand_policy(strand: str | None, chemistry: str | None, *, anchor: str) -> str:
    """``--strand`` as given, else the chemistry default (D6).

    DNA defaults to ``both`` -- about half of a DNA run is minus-strand -- and
    everything else to ``forward``. The DNA default falls back to ``forward``
    under basecall anchoring, where orientation is not offered, with a warning
    so the exclusion is visible.
    """
    if strand is not None:
        return strand
    if chemistry == "dna-r10":
        if anchor != "reference":
            import logging

            logging.getLogger(__name__).warning(
                "--anchor %s: reverse-strand alignments will be excluded (--strand forward); "
                "orienting them needs --anchor reference.",
                anchor,
            )
            return "forward"
        return "both"
    return "forward"

"""
Reference sequence management utilities.

Provides functions for loading and managing reference sequences from
BAM headers or FASTA files.
"""

import logging
import threading
from collections import Counter
from pathlib import Path

import pysam

logger = logging.getLogger("leech.io.reference")


def extract_reference_from_bam(bam_path: Path) -> dict[str, str]:
    """
    Extract reference sequences from BAM header @SQ records.

    Args:
        bam_path: Path to BAM file

    Returns:
        Dictionary mapping reference name to sequence.
        Empty dict if no sequences in header.

    Example:
        >>> refs = extract_reference_from_bam(Path("alignments.bam"))
        >>> if refs:
        ...     print(f"Found {len(refs)} reference sequences")
        ...     for name, seq in refs.items():
        ...         print(f"{name}: {len(seq)} bp")
    """
    references = {}

    with pysam.AlignmentFile(str(bam_path), "rb") as bam:
        # Check if reference sequences are in header
        if hasattr(bam.header, "to_dict"):
            header_dict = bam.header.to_dict()
            for sq in header_dict.get("SQ", []):
                ref_name = sq.get("SN")
                ref_seq = sq.get("SQ", None)  # SQ tag contains sequence
                if ref_name and ref_seq:
                    references[ref_name] = ref_seq

    if references:
        logger.info(f"Extracted {len(references)} reference sequences from BAM header")
    else:
        logger.warning("No reference sequences found in BAM @SQ header")

    return references


def load_reference_fasta(fasta_path: Path) -> dict[str, str]:
    """
    Load reference sequences from FASTA file.

    Args:
        fasta_path: Path to FASTA file

    Returns:
        Dictionary mapping reference name to sequence

    Raises:
        FileNotFoundError: If FASTA file not found
        ValueError: If FASTA file is malformed

    Example:
        >>> refs = load_reference_fasta(Path("reference.fasta"))
        >>> print(f"Loaded {len(refs)} sequences")
        >>> for name, seq in refs.items():
        ...     print(f"{name}: {len(seq)} bp")
    """
    if not fasta_path.exists():
        raise FileNotFoundError(f"FASTA file not found: {fasta_path}")

    references = {}

    # Regenerate .fai if missing or older than the FASTA (stale index),
    # but skip if already up-to-date (avoids race condition under parallel SLURM jobs)
    fai_path = Path(str(fasta_path) + ".fai")
    if not fai_path.exists() or fai_path.stat().st_mtime < fasta_path.stat().st_mtime:
        pysam.faidx(str(fasta_path))

    with pysam.FastaFile(str(fasta_path)) as fasta:
        for ref_name in fasta.references:
            references[ref_name] = fasta.fetch(ref_name)

    logger.info(f"Loaded {len(references)} reference sequences from {fasta_path}")
    return references


def get_reference_sequences(bam_path: Path, fasta_path: Path | None = None) -> dict[str, str]:
    """
    Get reference sequences, trying BAM header first, then FASTA.

    This is the recommended function for loading reference sequences,
    as it automatically falls back to external FASTA if needed.

    Args:
        bam_path: Path to BAM file
        fasta_path: Optional path to external FASTA file

    Returns:
        Dictionary mapping reference name to sequence

    Raises:
        ValueError: If no reference sequences available from either source

    Example:
        >>> # Try BAM first, fall back to FASTA
        >>> refs = get_reference_sequences(
        ...     bam_path=Path("alignments.bam"),
        ...     fasta_path=Path("reference.fasta")
        ... )
        >>> print(f"Loaded {len(refs)} reference sequences")
    """
    # Try BAM header first
    references = extract_reference_from_bam(bam_path)

    # Fall back to FASTA if provided and BAM had no sequences
    if not references and fasta_path:
        logger.info("Falling back to external FASTA file")
        references = load_reference_fasta(fasta_path)

    # Error if still no references
    if not references:
        raise ValueError(
            "No reference sequences found. BAM file must contain @SQ sequences "
            "or provide --reference-fasta path."
        )

    return references


# ---------------------------------------------------------------------------
# One per-read reference resolver (issue #514, S4)
# ---------------------------------------------------------------------------
#
# Under ``anchor="reference"`` every read needs the reference bases its
# alignment covers. They came from two places that were never compared: the MD
# tag (``pysam.get_reference_sequence``) and a FASTA. A read with no MD tag fell
# back to *basecall* anchoring without a word -- while FASTA-mode motif search
# still returned reference-relative positions -- so the motif positions and the
# chunks were cut in different coordinate frames. minimap2 and the dorado
# aligner do not write MD by default, which is why this happens.

#: ``source`` values of :func:`resolve_reference`.
SOURCE_MD = "md"
SOURCE_FASTA = "fasta"
SOURCE_BOTH = "md+fasta"
SOURCE_MISMATCH = "mismatch"
SOURCE_NONE = "none"

#: How to get a reference onto a BAM that has none, named in every refusal.
REFERENCE_FIXES = (
    "write MD tags (`minimap2 --MD`, `dorado aligner` + `samtools calmd -b ref.fa`, "
    "or `samtools calmd`) or pass an indexed FASTA (--reference-fasta)"
)

_fasta_handles: dict[tuple[int, str], pysam.FastaFile] = {}


class ReferenceUnresolvedError(RuntimeError):
    """A read has no resolvable reference under ``anchor="reference"``."""


def fasta_slice(
    fasta_path: Path | str, name: str | None, start: int | None, end: int | None
) -> str | None:
    """``name[start:end]`` from an indexed FASTA, or ``None`` if absent.

    One handle per (process, path): a ``pysam.FastaFile`` is not picklable and a
    forked pool worker must not inherit its parent's file offset.
    """
    import os

    if name is None or start is None or end is None:
        return None
    key = (os.getpid(), str(fasta_path))
    handle = _fasta_handles.get(key)
    if handle is None:
        path = Path(fasta_path)
        fai = Path(str(path) + ".fai")
        if not fai.exists() or fai.stat().st_mtime < path.stat().st_mtime:
            pysam.faidx(str(path))
        handle = _fasta_handles[key] = pysam.FastaFile(str(path))
    if name not in handle.references:
        return None
    return handle.fetch(name, start, end)


def _same_bases(a: str, b: str) -> bool:
    """Equal length and equal bases, case-insensitively, ``N`` matching anything."""
    if len(a) != len(b):
        return False
    a, b = a.upper(), b.upper()
    if a == b:
        return True
    return all(x == y or x == "N" or y == "N" for x, y in zip(a, b, strict=True))


def resolve_reference(
    md_sequence: str | None, fasta_sequence: str | None
) -> tuple[str | None, str]:
    """Combine the MD-derived and FASTA reference slices of one alignment.

    Returns ``(sequence, source)``. MD first, FASTA second; when both exist they
    are compared and a disagreement resolves to nothing (``source="mismatch"``):
    a FASTA that is not the one the reads were aligned to, or a stale MD, would
    otherwise anchor every chunk against the wrong bases.
    """
    if md_sequence is None and fasta_sequence is None:
        return None, SOURCE_NONE
    if fasta_sequence is None:
        return md_sequence, SOURCE_MD
    if md_sequence is None:
        return fasta_sequence, SOURCE_FASTA
    if _same_bases(md_sequence, fasta_sequence):
        return md_sequence, SOURCE_BOTH
    return None, SOURCE_MISMATCH


def resolve_alignment_reference(
    aln: pysam.AlignedSegment,
    reference_sequences: dict[str, str] | None = None,
    reference_fasta: Path | str | None = None,
) -> tuple[str, str]:
    """:func:`resolve_reference` for a pysam alignment (the predict paths).

    Raises :class:`ReferenceUnresolvedError` rather than returning ``None``, so a
    caller's existing per-read ``except`` skips the read -- never re-anchors it.
    """
    try:
        md_seq = aln.get_reference_sequence() if aln.has_tag("MD") else None
    except Exception:
        md_seq = None
    fasta_seq = None
    if reference_sequences and aln.reference_name in reference_sequences:
        fasta_seq = reference_sequences[aln.reference_name][aln.reference_start : aln.reference_end]
    elif reference_fasta is not None:
        fasta_seq = fasta_slice(
            reference_fasta, aln.reference_name, aln.reference_start, aln.reference_end
        )
    seq, source = resolve_reference(md_seq, fasta_seq)
    note_reference_source(source)
    if seq is None:
        raise ReferenceUnresolvedError(
            f"read {aln.query_name}: no resolvable reference ({source}): no MD tag"
            f"{' agreeing with the FASTA' if source == SOURCE_MISMATCH else ' and no FASTA'}"
        )
    return seq, source


def resolve_read_info_reference(
    read_info,
    reference_sequences: dict[str, str] | None = None,
    reference_fasta: Path | str | None = None,
) -> tuple[str, str]:
    """:func:`resolve_alignment_reference` for a ``ReadInfo`` (the worker path)."""
    fasta_seq = None
    if reference_sequences and read_info.reference_name in reference_sequences:
        fasta_seq = reference_sequences[read_info.reference_name][
            read_info.reference_start : read_info.reference_end
        ]
    elif reference_fasta is not None:
        fasta_seq = fasta_slice(
            reference_fasta,
            read_info.reference_name,
            read_info.reference_start,
            read_info.reference_end,
        )
    seq, source = resolve_reference(read_info.reference_sequence, fasta_seq)
    note_reference_source(source)
    if seq is None:
        raise ReferenceUnresolvedError(
            f"read {read_info.read_id}: no resolvable reference ({source})"
        )
    return seq, source


# Per-run tally of how each read's reference resolved, for the predict paths
# (prepare carries it through its per-batch attrition counters instead).
_source_tally: Counter[str] = Counter()
_tally_lock = threading.Lock()


def note_reference_source(source: str) -> None:
    with _tally_lock:
        _source_tally[source] += 1


def reset_reference_tally() -> None:
    with _tally_lock:
        _source_tally.clear()


def reference_tally() -> dict[str, int]:
    with _tally_lock:
        return dict(_source_tally)


def raise_if_no_reference_resolved(tally: dict[str, int], *, anchor: str) -> None:
    """Raise when ``anchor="reference"`` and not one read resolved a reference."""
    if anchor != "reference":
        return
    resolved = sum(tally.get(s, 0) for s in (SOURCE_MD, SOURCE_FASTA, SOURCE_BOTH))
    unresolved = tally.get(SOURCE_NONE, 0) + tally.get(SOURCE_MISMATCH, 0)
    if resolved == 0 and unresolved > 0:
        raise ReferenceUnresolvedError(
            f"anchor=reference but none of the {unresolved} reads resolved a reference "
            f"({tally.get(SOURCE_NONE, 0)} had no MD tag or FASTA, "
            f"{tally.get(SOURCE_MISMATCH, 0)} disagreed with the FASTA). To fix: {REFERENCE_FIXES}."
        )

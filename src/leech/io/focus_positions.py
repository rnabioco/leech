"""Genome-scale focus selection: a BED of sites, and a per-read chunk cap (issue #514, S9).

Two rules, both applied at the one focus-selection site
(:func:`leech.chunking.find_focus_bases`) so the two prepare backends cannot
disagree:

- **``--focus-positions BED``** names the sites a chunk may be centred on, by
  contig, 0-based position and strand. A read contributes a chunk at a site
  only on its own strand (BED strand ``.`` matches either): the base at a
  ``-`` site is the one a minus-strand read reads. With a motif, sites further
  filter the motif's focus bases; without one, they *are* the focus bases.
- **``--max-chunks-per-read N``** caps one read's chunks: a 50 kb DNA read
  carries hundreds of CpGs, and without a cap a few long reads dominate the
  corpus. The subset is drawn with a generator keyed by ``seed`` and the read
  id -- deterministic per read, independent of batch order or backend.

Both work in genomic coordinates, so they need ``anchor="reference"``: focus
indices then index the (oriented) aligned reference slice and map back through
:func:`leech.io.orientation.reference_position`.

Nothing here holds a genome: sites are a sorted ``int64`` array per
``(contig, strand)``, and a read's sites are found by binary search.
"""

from __future__ import annotations

import gzip
import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np


class ReadCoords(NamedTuple):
    """Where a read aligned; what turns a focus index into a genomic position."""

    reference_name: str | None
    reference_start: int | None
    reference_end: int | None
    is_reverse: bool


@dataclass
class FocusPositions:
    """Sites from a BED file, by ``(contig, strand)``; strand is ``+``, ``-`` or ``.``."""

    sites: dict[tuple[str, str], np.ndarray] = field(default_factory=dict)
    path: str | None = None
    sha256: str | None = None

    @property
    def n_sites(self) -> int:
        return int(sum(len(v) for v in self.sites.values()))

    @classmethod
    def from_bed(cls, path: Path | str) -> FocusPositions:
        """Read a BED (optionally ``.gz``): chrom, start, end[, name, score, strand].

        Each interval expands to its positions (``[start, end)``, so a
        one-base site is ``start, start + 1``). No strand column means ``.``.
        Header/track/comment lines are skipped; a malformed line raises with
        its line number rather than being dropped.
        """
        path = Path(path)
        buckets: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as fh:
            for lineno, line in enumerate(fh, start=1):
                if not line.strip() or line.startswith(("#", "track", "browser")):
                    continue
                cols = line.rstrip("\n").split("\t")
                try:
                    chrom, start, end = cols[0], int(cols[1]), int(cols[2])
                except (IndexError, ValueError) as e:
                    raise ValueError(f"{path}:{lineno}: not a BED line ({e}): {line!r}") from e
                strand = cols[5] if len(cols) > 5 and cols[5] in ("+", "-", ".") else "."
                if len(cols) > 5 and cols[5] not in ("+", "-", "."):
                    raise ValueError(f"{path}:{lineno}: strand must be +, - or ., got {cols[5]!r}")
                if end <= start or start < 0:
                    raise ValueError(f"{path}:{lineno}: empty or negative interval {start}-{end}")
                buckets[(chrom, strand)].append(np.arange(start, end, dtype=np.int64))
        sites = {k: np.unique(np.concatenate(v)) for k, v in buckets.items()}
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 16), b""):
                h.update(block)
        return cls(sites=sites, path=str(path), sha256=h.hexdigest())

    def _strand_arrays(self, contig: str, read_strand: str) -> list[np.ndarray]:
        return [
            arr
            for key in ((contig, read_strand), (contig, "."))
            if (arr := self.sites.get(key)) is not None
        ]

    def positions_in(self, coords: ReadCoords) -> np.ndarray:
        """Sorted genomic positions of this read's strand inside its aligned span."""
        if coords.reference_name is None or coords.reference_start is None:
            return np.empty(0, dtype=np.int64)
        strand = "-" if coords.is_reverse else "+"
        found = []
        for arr in self._strand_arrays(coords.reference_name, strand):
            lo = np.searchsorted(arr, coords.reference_start, side="left")
            hi = np.searchsorted(arr, coords.reference_end, side="left")  # ty: ignore[no-matching-overload]  # numpy searchsorted stub rejects int scalar for v
            found.append(arr[lo:hi])
        return np.unique(np.concatenate(found)) if found else np.empty(0, dtype=np.int64)

    def to_record(self) -> dict:
        """What ``prepare_config.json`` records about the site set."""
        return {"path": self.path, "sha256": self.sha256, "n_sites": self.n_sites}


def focus_index_to_genomic(index: int, coords: ReadCoords) -> int:
    """Index in the (oriented) reference slice -> 0-based forward-strand position."""
    assert coords.reference_start is not None and coords.reference_end is not None
    if coords.is_reverse:
        return coords.reference_end - 1 - index
    return coords.reference_start + index


def genomic_to_focus_index(pos: int, coords: ReadCoords) -> int:
    """Inverse of :func:`focus_index_to_genomic`."""
    assert coords.reference_start is not None and coords.reference_end is not None
    if coords.is_reverse:
        return coords.reference_end - 1 - pos
    return pos - coords.reference_start


def sample_focus(items: list, max_n: int | None, seed: int, read_id: str) -> list:
    """At most ``max_n`` of ``items``, in their original order.

    The subset depends only on ``seed``, ``read_id`` and ``len(items)``: a
    generator seeded from a stable hash of the first two, never Python's
    ``hash`` (randomised per process) or the global RNG (consumed in a
    batch-order-dependent way across workers).
    """
    if max_n is None or max_n <= 0 or len(items) <= max_n:
        return items
    digest = hashlib.blake2b(f"{seed}\0{read_id}".encode(), digest_size=8).digest()
    rng = np.random.default_rng(int.from_bytes(digest, "little"))
    keep = np.sort(rng.choice(len(items), size=max_n, replace=False))
    return [items[i] for i in keep]


#: ``--max-chunks-per-read`` default per chemistry (D-S9 of #514): DNA reads are
#: long and site-dense; RNA (tRNA) reads carry one or two sites, so no cap.
DEFAULT_MAX_CHUNKS_PER_READ: dict[str | None, int | None] = {"dna-r10": 15}


def default_max_chunks_per_read(chemistry: str | None) -> int | None:
    return DEFAULT_MAX_CHUNKS_PER_READ.get(chemistry)

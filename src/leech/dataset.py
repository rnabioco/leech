"""
PyTorch Dataset classes for leech training data.

Provides efficient loading and batching of training chunks for PyTorch models.
Handles both baseline models (signal + sequence) and full models (signal + sequence + features).

Classes:
    LeechDataset: Main dataset class that loads chunks from .npz files

Functions:
    collate_fn(): Custom collate function for batching variable-length data

Data Format:
    Each training chunk is a dictionary with:
    - signal: Raw signal array (signal_len,)
    - sequence: DNA sequence string (kmer_len bases)
    - features: Engineered features (num_features, kmer_len) - optional
    - label: Binary label (0=uncharged, 1=charged)
    - read_id: Read identifier
    - base_idx: Position within read

Example:
    >>> from leech.dataset import LeechDataset, collate_fn
    >>> from torch.utils.data import DataLoader
    >>>
    >>> # Create dataset
    >>> dataset = LeechDataset("chunks.npz", model_type="TransformerDwell")
    >>> print(f"Dataset size: {len(dataset)}")
    >>>
    >>> # Create DataLoader
    >>> loader = DataLoader(dataset, batch_size=128, collate_fn=collate_fn)
    >>> batch = next(iter(loader))
    >>> print(batch.keys())  # ['signal', 'sequence', 'features', 'label'] for feature models
"""

import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset

from leech.chunking import (
    ChunkTable,
    feature_window_from_metadata,
    iter_npz_row_blocks,
    load_chunks,
    load_seq_to_sig_csr,
    npz_array_members,
    npz_member_names,
    resolve_feature_window,
)
from leech.constants import (
    AUTO_DATALOADER_WORKERS,
    DEFAULT_FEATURE_CHANNELS,
    resolve_stored_feature_channels,
    select_feature_channels,
)
from leech.features import encode_signal_kmer, encode_signal_kmer_batch, sequence_to_int
from leech.label_quality import gate_mask
from leech.models import requires_features, wide_features

if TYPE_CHECKING:
    from leech.confounds import ConfoundEncoder

logger = logging.getLogger("leech.dataset")

# ASCII lookup table for vectorized sequence encoding (A=0, C=1, G=2, T=3, else=255)
_BASE_MAP = np.full(256, 255, dtype=np.uint8)
_BASE_MAP[ord("A")] = 0
_BASE_MAP[ord("C")] = 1
_BASE_MAP[ord("G")] = 2
_BASE_MAP[ord("T")] = 3
_BASE_MAP[ord("a")] = 0
_BASE_MAP[ord("c")] = 1
_BASE_MAP[ord("g")] = 2
_BASE_MAP[ord("t")] = 3

# Byte -> base int for the block-wise signal_kmer path, derived from
# `sequence_to_int` rather than restated so the two cannot drift. Bytes a
# fixed-width bytes column cannot hold (>= 128, which never survive the ASCII
# packing in `_read_text_member`) map to -1, the same "not a base" value.
_BASE_INT_MAP = np.full(256, -1, dtype=np.int8)
_BASE_INT_MAP[:128] = sequence_to_int("".join(map(chr, range(128))))


#: ``signal_dtype`` values ``LeechDataset`` accepts, and the numpy dtype each
#: stores. ``float32`` is the historical behaviour; ``float16`` halves the
#: resident signal tensor (ADR 0006 section 2, issue #448).
SIGNAL_DTYPES: dict[str, np.dtype] = {
    "float32": np.dtype(np.float32),
    "float16": np.dtype(np.float16),
}


def _gather_rows(
    tensor: torch.Tensor, rows: np.ndarray, out_dtype: np.dtype | None = None
) -> torch.Tensor:
    """Take ``rows`` out of ``tensor`` along dim 0, off the ATen thread pool.

    ``tensor[torch.as_tensor(rows)]`` dispatches to ``index_select``, which
    splits the copy across ``at::parallel_for``. Measured on a 200k-chunk
    corpus, batch 256: 0.12 ms per batch on an idle node against 0.25 ms for
    the numpy gather — and **115 ms** on the same node under load, because
    every batch pays to hand a memcpy to as many threads as the machine has
    cores, against a run queue that already has work on it. A training loop
    contends with its own forward and backward for that pool, so take the
    version whose cost does not depend on who else is running.

    ``out_dtype`` widens the gathered rows (fp16 resident signal -> fp32) in
    numpy, right after the gather, for the same reason: ``Tensor.to`` would
    hand the cast to the ATen pool too. ``None`` returns the gather as is.
    """
    gathered = tensor.numpy()[rows]
    if out_dtype is not None and gathered.dtype != out_dtype:
        gathered = gathered.astype(out_dtype)
    return torch.from_numpy(gathered)


def _byte_matrix(column: np.ndarray | None) -> np.ndarray | None:
    """A ``(rows, width)`` uint8 view of a fixed-width bytes column, or None.

    None means the column is absent or held as unicode — the fallback
    `ChunkTable` takes for text that is not ASCII — and the caller has to read
    it one row at a time.
    """
    if column is None or column.dtype.kind != "S":
        return None
    width = column.dtype.itemsize
    # `view(np.uint8)` resolves to an overload whose dtype parameter numpy types
    # as `type[uint8] | property`, which is not an `np.dtype` — passing the
    # dtype instance picks the overload that is.
    flat = np.ascontiguousarray(column).view(np.dtype(np.uint8))
    return flat.reshape(len(column), width)


# =============================================================================
# Dwell template helpers — shared between training (LeechDataset.__getitem__)
# and inference (run_bundle_inference / run_inference chunk consumption).
#
# The template append is LABEL-INDEPENDENT: it computes `dwell / expected_dwell
# [AA_i, pos]` for all 20 AAs per feature position without ever looking at the
# ground-truth label, so the same routine works verbatim at inference time on
# models that were trained with templates.
# =============================================================================


#: The motif_offset every --dwell-template-table was implicitly built
#: against before the table recorded its own (issue #364). Used only to
#: decide whether an *unlabelled* table is worth a warning.
_LEGACY_DWELL_TEMPLATE_MOTIF_OFFSET = 2


def _read_dwell_template_header(table_path: Path) -> dict[str, str]:
    """Parse leading ``# key: value`` comment lines, verbatim (issue #367).

    A table built with knowledge of issue #364 records the ``motif_offset``
    (and optionally ``motif``) its ``position`` column is counted from, e.g.::

        # motif: CCAGGC
        # motif_offset: 2
        aa\tposition\tdwell_mean
        ...

    Any other ``# key: value`` lines a builder chose to add (source corpus,
    feature window, min_cl, builder, ...) are recorded too -- every line is
    kept, not just the two this module reads back itself -- so provenance
    survives copying the TSV into a model directory even though there is no
    sidecar. Returns ``{}`` for a table with no header at all -- an
    "unlabelled" table predating the #364 convention, not an error by itself.

    Keys are lower-cased and values are stripped; a malformed line (no ``:``,
    or an empty key) is skipped.
    """
    header: dict[str, str] = {}
    with open(table_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if not line.startswith("#"):
                break
            key, sep, value = line[1:].partition(":")
            key = key.strip().lower()
            value = value.strip()
            if key and sep:
                header[key] = value
    return header


def check_dwell_template_motif_offset(
    table_path: Path | str,
    table_motif_offset: int | None,
    table_motif: str | None,
    motif_offset: int,
) -> None:
    """Guard the position/motif_offset pairing a dwell-template table assumes.

    ``append_dwell_template_channels`` looks each feature column up by a
    signed offset from the focus base -- i.e. counted from ``motif_offset`` --
    but nothing about the TSV's bare ``aa, position, dwell_mean`` columns
    records which focus it was built against. A table built at one
    motif_offset silently misaligns every lookup against a run at another:
    every row still produces a finite ratio, so nothing raises on its own
    (issue #364).

    Args:
        table_path: The TSV path, for the error/warning message only.
        table_motif_offset: The table's own recorded motif_offset (see
            :func:`_read_dwell_template_header`), or None for an unlabelled
            table.
        table_motif: The table's own recorded motif, or None.
        motif_offset: This run's motif_offset -- the training corpus's
            ``prepare_config.json`` value, or the checkpoint's recorded value
            at predict/eval/calibrate time.

    Raises:
        ValueError: The table records a motif_offset and it disagrees with
            ``motif_offset``.
    """
    if table_motif_offset is not None:
        if table_motif_offset != motif_offset:
            motif_note = f" (motif={table_motif!r})" if table_motif else ""
            raise ValueError(
                f"dwell-template-table {table_path} was built at "
                f"motif_offset={table_motif_offset}{motif_note}, but this run's "
                f"motif_offset is {motif_offset}. The table's `position` column "
                "is counted from the focus base (motif_offset); a mismatch "
                "silently misaligns every template lookup (issue #364). Rebuild "
                "the table at this motif_offset, or pair it with a run that "
                "matches the one it was built at."
            )
        return
    if motif_offset != _LEGACY_DWELL_TEMPLATE_MOTIF_OFFSET:
        logger.warning(
            "dwell-template-table %s does not record which motif_offset it was "
            "built against (add a '# motif_offset: N' header line). This run's "
            "motif_offset is %d, not the historical default of %d -- confirm "
            "the table's `position` column is counted from the same focus base, "
            "or template lookups may be silently misaligned (issue #364).",
            table_path,
            motif_offset,
            _LEGACY_DWELL_TEMPLATE_MOTIF_OFFSET,
        )


@dataclass
class DwellTemplate:
    """The parsed result of :func:`load_dwell_template_table` (issue #367).

    Replaces the 5-tuple #365 introduced -- every field is now named, and
    ``header`` carries every ``# key: value`` header line the table had, not
    just the two (``motif``/``motif_offset``) this module reads back itself.
    """

    #: (n_aa, n_positions) array, indexed by ``[aa_idx, pos - min_pos]``.
    template: np.ndarray
    #: Position of column 0 of ``template``.
    min_pos: int
    #: Position of the last column of ``template`` (inclusive).
    max_pos: int
    #: Amino-acid three-letter codes, sorted alphabetically; indexes the
    #: first axis of ``template``.
    aa_order: list[str]
    #: The table's recorded motif_offset, or None for an unlabelled table.
    #: Pass to :func:`check_dwell_template_motif_offset` along with the run's
    #: own motif_offset before trusting the table.
    motif_offset: int | None
    #: The table's recorded motif, or None.
    motif: str | None
    #: Every ``# key: value`` header line, verbatim (lower-cased keys,
    #: stripped values) -- source corpus, feature window, min_cl, builder,
    #: whatever a builder chose to record. ``{}`` for an unlabelled table.
    header: dict[str, str]


def load_dwell_template_table(table_path: Path) -> DwellTemplate:
    """Load per-AA per-position expected dwell from a TSV.

    Args:
        table_path: Path to TSV with columns ``aa``, ``position``, ``dwell_mean``.
            May be preceded by ``# key: value`` header lines recording the
            ``motif``/``motif_offset`` the table was built against -- see
            :func:`_read_dwell_template_header` and issue #364.

    Returns:
        A :class:`DwellTemplate`.
    """
    header = _read_dwell_template_header(table_path)
    table_motif = header.get("motif")
    table_motif_offset: int | None = None
    if "motif_offset" in header:
        try:
            table_motif_offset = int(header["motif_offset"])
        except ValueError:
            logger.warning(
                "Could not parse motif_offset from %s header (%r)",
                table_path,
                header["motif_offset"],
            )

    df = pl.read_csv(table_path, separator="\t", comment_prefix="#")
    aa_list = sorted(df["aa"].unique().to_list())
    n_aa = len(aa_list)
    aa_to_idx = {aa: i for i, aa in enumerate(aa_list)}

    min_pos = int(df["position"].min())  # ty: ignore[invalid-argument-type]  # Optional/union narrowed by earlier validation, not visible to ty
    max_pos = int(df["position"].max())  # ty: ignore[invalid-argument-type]  # Optional/union narrowed by earlier validation, not visible to ty

    # Grand mean dwell at each position (fallback for missing entries)
    grand_mean = dict(df.group_by("position").agg(pl.col("dwell_mean").mean()).iter_rows())

    n_positions = max_pos - min_pos + 1
    template = np.ones((n_aa, n_positions), dtype=np.float32)
    for row in df.iter_rows(named=True):
        ai = aa_to_idx[row["aa"]]
        pi = int(row["position"]) - min_pos
        template[ai, pi] = row["dwell_mean"]

    # Fill missing entries with grand mean
    for pos in range(min_pos, max_pos + 1):
        pi = pos - min_pos
        gm = grand_mean.get(pos, 1.0)
        for ai in range(n_aa):
            if template[ai, pi] <= 0:
                template[ai, pi] = gm

    logger.info(
        f"Loaded dwell template table: {n_aa} AAs, "
        f"positions {min_pos} to {max_pos} from {table_path}"
    )
    return DwellTemplate(
        template=template,
        min_pos=min_pos,
        max_pos=max_pos,
        aa_order=aa_list,
        motif_offset=table_motif_offset,
        motif=table_motif,
        header=header,
    )


def append_dwell_template_channels(
    features: np.ndarray,
    *,
    feat_start: int,
    dwell_templates: np.ndarray,
    template_min_pos: int,
    dwell_row: int,
) -> np.ndarray:
    """Append N_AA dwell ratio channels to a feature array.

    For each of the AAs in ``dwell_templates`` computes
    ``dwell / expected_dwell[AA_i, pos]`` at each feature position. Positions
    not covered by the template use 1.0 (unit ratio, no information).

    Args:
        features: Base features of shape ``(num_features, feat_width)``.
        feat_start: Position of column 0 of ``features`` in the same coordinate
            frame used to build the template (typically a signed offset from
            the focus base — matches ``chunk["feature_start"]``).
        dwell_templates: (n_aa, n_template_positions) array from
            ``load_dwell_template_table``.
        template_min_pos: ``template_min_pos`` from ``load_dwell_template_table``.
        dwell_row: Row of ``features`` holding raw dwell. Required, with no
            default: since #358's ``--feature-channels``, a corpus/checkpoint's
            feature rows can be a reordered subset, so "dwell is row 0" is only
            a convention, not a guarantee -- the caller must resolve this by
            name (``effective_feature_channels.index("dwell")``) rather than
            let this function assume it (issue #366).

    Returns:
        Expanded feature array of shape ``(num_features + n_aa, feat_width)``.
    """
    raw_dwell = features[dwell_row]  # (feat_width,)
    feat_width = features.shape[1]
    n_aa = dwell_templates.shape[0]
    template_channels = np.ones((n_aa, feat_width), dtype=np.float32)

    for fi in range(feat_width):
        pos = feat_start + fi
        ti = pos - template_min_pos
        dwell_val = raw_dwell[fi]
        if dwell_val <= 0:
            continue  # no dwell data at this position, leave as 1.0
        if 0 <= ti < dwell_templates.shape[1]:
            expected = dwell_templates[:, ti]
            safe_expected = np.where(expected > 0, expected, 1.0)
            template_channels[:, fi] = dwell_val / safe_expected
        # else: outside transit table range, leave as 1.0

    return np.concatenate([features, template_channels], axis=0)


def check_dwell_template_coverage(
    table_path: Path | str,
    min_pos: int,
    max_pos: int,
    feat_start: int,
    feat_end: int,
) -> int:
    """Check how much of a run's feature window a dwell-template table covers.

    ``append_dwell_template_channels`` leaves every feature column outside
    the table's ``[min_pos, max_pos]`` range at a constant ratio of 1.0, and
    says nothing about it (issue #367) -- a ``--feature-end`` wider than the
    table trains some channels that are constant over part of their width,
    invisibly.

    Args:
        table_path: The TSV path, for the log/error message only.
        min_pos: The table's first covered position (``DwellTemplate.min_pos``).
        max_pos: The table's last covered position (``DwellTemplate.max_pos``).
        feat_start: The run's feature window start (signed offset from focus).
        feat_end: The run's feature window end (signed offset from focus,
            inclusive).

    Returns:
        The number of feature-window columns the table does not cover.

    Raises:
        ValueError: The table and the feature window do not overlap at all --
            every appended channel would be a constant 1.0.
    """
    width = feat_end - feat_start + 1
    overlap = max(0, min(feat_end, max_pos) - max(feat_start, min_pos) + 1)
    uncovered = width - overlap

    logger.info(
        "dwell template covers positions [%d, %d]; feature window [%d, %d]; "
        "%d of %d columns uncovered (ratio 1.0)",
        min_pos,
        max_pos,
        feat_start,
        feat_end,
        uncovered,
        width,
    )

    if uncovered >= width:
        raise ValueError(
            f"dwell-template-table {table_path} covers positions "
            f"[{min_pos}, {max_pos}], which does not overlap this run's feature "
            f"window [{feat_start}, {feat_end}] at all -- every appended "
            "dwell-template channel would be a constant 1.0 (issue #367). Rebuild "
            "the table to cover this window, or use a different one."
        )
    if uncovered > 0:
        logger.warning(
            "dwell-template-table %s covers positions [%d, %d] but the feature "
            "window is [%d, %d]: %d of %d columns (%.1f%%) fall outside the "
            "table and get a constant ratio of 1.0.",
            table_path,
            min_pos,
            max_pos,
            feat_start,
            feat_end,
            uncovered,
            width,
            100.0 * uncovered / width,
        )
    return uncovered


# Rows per block when expanding the CSR base-to-signal maps. Keeps the gather
# index arrays to tens of MB regardless of corpus size.
_S2S_BLOCK_ROWS = 65536


class _TensorFill:
    """Accumulate per-chunk tensors into one preallocated contiguous tensor.

    ``torch.stack`` allocates the whole output *while the input list is still
    alive*, so stacking N chunk tensors peaks at twice the output — 33 GB of
    transient on a large corpus (#211). The output shape is known before the
    loop, so fill a buffer allocated up front instead and peak at once the
    output.

    Chunk tensors whose shape disagrees with the first one fall back to the old
    list, which ``__getitem__`` still handles.
    """

    #: Rows staged before one bulk write. Assigning row by row costs a few
    #: microseconds of dispatch each — seconds over a multi-million-chunk
    #: corpus — while ``torch.stack(..., out=)`` writes a run at C speed with
    #: no transient. Small enough that what it pins is irrelevant.
    _BATCH_ROWS = 256

    def __init__(self, name: str, capacity: int):
        self.name = name
        self.capacity = capacity
        self._tensor: torch.Tensor | None = None
        self._items: list[torch.Tensor] = []
        self._pending: list[torch.Tensor] = []
        self._n = 0

    def append(self, tensor: torch.Tensor) -> None:
        if self._items:  # already degraded to list access
            self._items.append(tensor)
            return
        if self._tensor is None:
            self._tensor = torch.empty((self.capacity, *tensor.shape), dtype=tensor.dtype)
        elif (
            tuple(tensor.shape) != tuple(self._tensor.shape[1:])
            or tensor.dtype != self._tensor.dtype
        ):
            self._degrade(tensor)
            return
        self._pending.append(tensor)
        if len(self._pending) >= self._BATCH_ROWS:
            self._flush()

    def extend(self, batch: torch.Tensor) -> None:
        """Write a whole ``(rows, *row_shape)`` batch into the buffer at once.

        The block-wise filler prepares a row block in one vectorized go, so it
        already holds the rows contiguously — there is nothing to stage and
        nothing to stack. Interleaves with :meth:`append`: whatever is pending
        is flushed first, so rows land in call order either way.

        The copy goes through numpy rather than ``Tensor.copy_`` for the same
        reason :func:`_gather_rows` does: the ATen copy splits a memcpy across
        ``at::parallel_for``, and when the thread pool is contended — grid
        search runs one of these processes per worker — that turns a block
        copy into a scheduling problem. Measured on a loaded node, it was the
        difference between the block-wise filler winning 2x and losing.
        """
        rows = int(batch.shape[0])
        if self._items:  # already degraded to list access
            self._items.extend(batch[i].clone() for i in range(rows))
            return
        if self._tensor is None:
            self._tensor = torch.empty((self.capacity, *batch.shape[1:]), dtype=batch.dtype)
        elif (
            tuple(batch.shape[1:]) != tuple(self._tensor.shape[1:])
            or batch.dtype != self._tensor.dtype
        ):
            self._degrade_batch(batch)
            return
        self._flush()
        np.copyto(self._tensor[self._n : self._n + rows].numpy(), batch.numpy())
        self._n += rows

    def _flush(self) -> None:
        if not self._pending:
            return
        rows = len(self._pending)
        torch.stack(self._pending, out=self._tensor[self._n : self._n + rows])  # ty: ignore[not-subscriptable]  # tensor is allocated before this branch is reachable
        self._n += rows
        self._pending.clear()

    def _degrade(self, tensor: torch.Tensor) -> None:
        """Fall back to a list of per-chunk tensors, keeping what was filled."""
        self._start_list(tuple(tensor.shape))
        self._items.append(tensor)

    def _degrade_batch(self, batch: torch.Tensor) -> None:
        """:meth:`_degrade` for a whole block."""
        self._start_list(tuple(batch.shape[1:]))
        self._items.extend(batch[i].clone() for i in range(int(batch.shape[0])))

    def _start_list(self, shape: tuple[int, ...]) -> None:
        assert self._tensor is not None  # only reached once a tensor exists
        logger.warning(
            "%s shapes differ (%s vs %s), falling back to list access",
            self.name,
            shape,
            tuple(self._tensor.shape[1:]),
        )
        self._flush()
        self._items = [self._tensor[i].clone() for i in range(self._n)]
        self._tensor = None

    def finish(self) -> tuple[torch.Tensor | None, list[torch.Tensor]]:
        """Return ``(stacked_tensor, fallback_list)``; exactly one is populated."""
        if self._tensor is None:
            # Nothing appended (the caller uses a different tensor) or shapes
            # differed — both cases the old _try_stack signalled with None.
            return None, self._items
        self._flush()
        return self._tensor[: self._n], []


@dataclass
class _ArrayStream:
    """Row-block source for the per-chunk arrays of an npz corpus.

    Reading the arrays this way — instead of through ``load_chunks``, which
    materialises every member — keeps the numpy source out of the peak: only
    one block per member is resident while the output tensors are filled.

    Attributes:
        path: The npz being streamed.
        members: Chunk field name -> npz member name, for the fields this run
            actually consumes. Members nothing reads are never decompressed.
        keep: One bool per npz row: False for rows dropped by label filtering,
            so the stream stays aligned with ``LeechDataset.chunks``.
        dwell_width: ``len(chunk["dwell"])``, constant in the flat format and
            read from the member header — the only thing the tensorize loop
            needs from the dwells, so that member is never read.
        row_shapes: Chunk field name -> the shape of one row of that member,
            also from the header. Lets the block-wise filler decide up front
            whether a whole corpus can be vectorized without reading a byte
            of it.
    """

    path: Path
    members: dict[str, str]
    dwell_width: int | None
    row_shapes: dict[str, tuple[int, ...]] = dataclass_field(default_factory=dict)
    keep: np.ndarray | None = None

    @classmethod
    def build(
        cls,
        path: Path,
        *,
        needs_features: bool,
        wants_residual: bool,
    ) -> "_ArrayStream | None":
        """Return a stream for ``path``, or None if it cannot be streamed.

        Corpora written before the flat format store the arrays as pickled
        object members; those still take the eager path.
        """
        members = npz_array_members(path)
        if "signals_flat" not in members:
            return None
        wanted = {"signal": "signals_flat"}
        if wants_residual:
            if "signal_residuals_flat" in members:
                wanted["signal_residual"] = "signal_residuals_flat"
            elif "signal_residuals" in npz_member_names(path):
                return None  # residuals present but not streamable
        if needs_features:
            # dwells_flat carries no values the loop needs, only its width —
            # but without it there is no way to know that width without reading
            # the per-chunk dwells, so fall back.
            if "features_flat" not in members or "dwells_flat" not in members:
                return None
            wanted["features"] = "features_flat"
        dwell_width = members["dwells_flat"][0][1] if "dwells_flat" in members else None
        return cls(
            path=path,
            members=wanted,
            dwell_width=dwell_width,
            row_shapes={field: tuple(members[member][0][1:]) for field, member in wanted.items()},
        )

    def __iter__(self):
        """Yield one dict of arrays per kept row, in ``LeechDataset.chunks`` order.

        Rows are copied out of the block buffer, which the next block read
        overwrites. Without the copy the caller would have to consume each row
        before the next one arrives — and it does not: preparing a chunk can
        return a tensor that aliases its input (a contiguous crop is a view),
        and those are staged in batches. Copying a few KB per row is cheaper
        than the alternatives and removes the lifetime question entirely.
        """
        if self.keep is None:
            raise RuntimeError("_ArrayStream.keep must be set before iterating")
        for start, blocks in iter_npz_row_blocks(self.path, list(self.members.values())):
            rows = len(next(iter(blocks.values())))
            for j in np.nonzero(self.keep[start : start + rows])[0]:
                yield {field: blocks[member][j].copy() for field, member in self.members.items()}

    def blocks(self):
        """Yield ``(out_start, arrays)`` a row block at a time, kept rows only.

        The same rows :meth:`__iter__` yields, in the same order, handed over
        as ``(rows, ...)`` arrays instead of one row at a time. Consuming them
        block-wise is what keeps the tensorize loop off the 72 µs/chunk path:
        the per-row copy, stack, encode and ``torch.tensor`` calls all become
        one vectorized call per block.

        ``out_start`` is the row's index in ``LeechDataset.chunks``, which the
        ``keep`` mask makes different from its npz row. The arrays are fresh
        (the fancy index copies), so unlike :meth:`__iter__` there is no
        recycled buffer to worry about within a block — but the *next* block
        still invalidates nothing the caller kept, because nothing is shared.
        """
        if self.keep is None:
            raise RuntimeError("_ArrayStream.keep must be set before iterating")
        out_start = 0
        for start, blocks in iter_npz_row_blocks(self.path, list(self.members.values())):
            rows = len(next(iter(blocks.values())))
            selected = np.nonzero(self.keep[start : start + rows])[0]
            if len(selected) == 0:
                continue
            yield (
                out_start,
                {field: blocks[member][selected] for field, member in self.members.items()},
            )
            out_start += len(selected)


def _expand_seq_to_sig_csr(
    values: np.ndarray,
    offsets: np.ndarray,
    rows: np.ndarray,
    *,
    signal_len: int,
    crop_starts: np.ndarray | None,
) -> np.ndarray:
    """Expand CSR base-to-signal maps into one padded ``(len(rows), max_len)`` array.

    Args:
        values: Flat concatenated map values.
        offsets: Row offsets, one per row plus a final total.
        rows: npz row indices to expand, ascending.
        signal_len: Padding value — the encoder's ``sig_start < signal_len``
            test fails at padded positions, so they contribute nothing.
        crop_starts: Per-row signal offset to subtract (asymmetric crop), or
            None to keep the stored coordinates.

    Returns:
        int32 array of shape ``(len(rows), max_len)``. Values are always in
        ``[0, signal_len]`` (the padding value included), which int32 holds
        exactly at a fraction of int64's resident memory — real leverage on a
        multi-million-chunk corpus, since this tensor is stacked once for the
        whole dataset.
    """
    lens = (offsets[rows + 1] - offsets[rows]).astype(np.int64)
    n = len(rows)
    max_len = int(lens.max()) if n else 0
    padded = np.full((n, max_len), signal_len, dtype=np.int32)
    starts = offsets[rows]

    # Blocked so the gather indices stay small on a multi-million-chunk corpus.
    for block_start in range(0, n, _S2S_BLOCK_ROWS):
        block_end = min(block_start + _S2S_BLOCK_ROWS, n)
        block_lens = lens[block_start:block_end]
        total = int(block_lens.sum())
        if total == 0:
            continue
        row_idx = np.repeat(np.arange(block_start, block_end), block_lens)
        col_idx = np.arange(total) - np.repeat(np.cumsum(block_lens) - block_lens, block_lens)
        gathered = values[np.repeat(starts[block_start:block_end], block_lens) + col_idx].astype(
            np.int64
        )
        if crop_starts is not None:
            gathered -= np.repeat(crop_starts[block_start:block_end], block_lens)
            np.clip(gathered, 0, signal_len, out=gathered)
        padded[row_idx, col_idx] = gathered
    return padded


def _time_stretch_signal_rows(
    signal: np.ndarray, factors: np.ndarray, focus_idx: int | np.ndarray
) -> np.ndarray:
    """Linearly resample each row of ``(rows, L)`` ``signal`` by its own factor.

    ``focus_idx`` is a scalar (one focus for every row) or a ``(rows, 1)``
    array (one focus per row -- broadcasts against ``t`` below); it need not
    be constant because it is not always ``signal_len // 2`` or a single
    dataset-wide crop offset, see :meth:`LeechDataset._time_stretch_focus_for_chunk`.

    Output sample ``t`` reads from source position
    ``focus_idx + (t - focus_idx) / factor`` (linear interpolation, zero
    outside ``[0, L)``), so the sample at ``focus_idx`` never moves, a factor
    > 1 stretches the window about it (slower translocation) and a factor < 1
    compresses it. The output is always exactly ``L`` samples wide -- out-of-
    range source positions contribute zero, which is the "cropped or padded
    back to signal_len" behaviour the caller wants.

    Uses plain numpy fancy indexing -- the same gather idiom
    :meth:`LeechDataset._prepare_signals_block` already uses for the
    asymmetric-crop case -- rather than a torch ``index_select`` or a single
    ``torch.nn.functional.interpolate`` call. A per-row factor rules out the
    latter (one ``scale_factor`` applies to a whole batch); the former hands
    the copy to ``at::parallel_for``, which is exactly what :func:`_gather_rows`
    exists to avoid.

    At ``factor == 1.0`` this is the identity, bit for bit: the source
    position for every output sample is then an exact integer (no rounding),
    so the interpolation weight for the "ceil" neighbour is always zero and
    the "floor" neighbour is the sample itself.
    """
    rows, length = signal.shape
    if rows == 0 or length == 0:
        return signal.astype(np.float32, copy=False)

    t = np.arange(length, dtype=np.float64)
    f = factors.astype(np.float64).reshape(rows, 1)
    src = focus_idx + (t.reshape(1, length) - focus_idx) / f

    floor_pos = np.floor(src)
    frac = (src - floor_pos).astype(np.float32)
    floor_idx = floor_pos.astype(np.int64)
    ceil_idx = floor_idx + 1

    floor_ok = (floor_idx >= 0) & (floor_idx < length)
    ceil_ok = (ceil_idx >= 0) & (ceil_idx < length)
    floor_clip = np.clip(floor_idx, 0, length - 1)
    ceil_clip = np.clip(ceil_idx, 0, length - 1)

    row_idx = np.arange(rows)[:, None]
    out = signal[row_idx, floor_clip] * (floor_ok.astype(np.float32) * (1.0 - frac))
    out += signal[row_idx, ceil_clip] * (ceil_ok.astype(np.float32) * frac)
    return out.astype(np.float32, copy=False)


def _time_stretch_seq_to_sig_rows(
    seq_to_sig: np.ndarray, factors: np.ndarray, focus_idx: int | np.ndarray, signal_len: int
) -> np.ndarray:
    """Scale a base-to-signal map by the same per-row factor as the signal.

    ``focus_idx`` is a scalar or a ``(rows, 1)`` array, exactly as in
    :func:`_time_stretch_signal_rows` -- the two must be called with the same
    per-row focus or the map stops matching the signal it is supposed to index.

    A value is the forward transform of :func:`_time_stretch_signal_rows`'s
    source mapping: a boundary originally at sample ``p`` lands at
    ``focus_idx + (p - focus_idx) * factor`` in the stretched signal, rounded
    to the nearest sample -- so indexing the stretched signal at the scaled
    boundary recovers the original signal value at ``p`` (up to rounding and
    interpolation error), keeping ``signal_kmer`` aligned to the stretched
    window.

    Values equal to ``signal_len`` are left untouched: that is the padding
    sentinel *and* the legitimate right-edge terminator every real row ends
    with (``encode_signal_kmer_batch``'s "real row's own last element is
    always signal_len" convention) -- scaling it would turn an exact
    boundary marker into an off-by-something one. A boundary that stretches
    past the window edge is clamped to ``signal_len``, i.e. becomes
    indistinguishable from padding, which is the intended crop behaviour.
    """
    valid = seq_to_sig < signal_len
    f = factors.astype(np.float64).reshape(-1, 1)
    scaled = focus_idx + (seq_to_sig.astype(np.float64) - focus_idx) * f
    scaled = np.clip(np.rint(scaled), 0, signal_len)
    return np.where(valid, scaled, seq_to_sig).astype(np.int32)


class LeechDataset(Dataset):
    """
    PyTorch Dataset for leech training chunks.

    Handles loading and preprocessing of training data.
    """

    def __init__(
        self,
        chunk_path: Path | None = None,
        signal_len: int = 400,
        kmer_len: int = 11,
        model_type: str = "ConvLSTMDwell",
        dwell_offset: int = 0,
        chunks: list[dict] | None = None,
        augmentation: dict | None = None,
        seq_encoding: str = "signal_kmer",
        signal_kmer_context: tuple[int, int] = (4, 4),
        allow_encoding_fallback: bool = True,
        left_context: int | None = None,
        right_context: int | None = None,
        strict_window: bool = False,
        confound_encoder: "ConfoundEncoder | None" = None,
        label_noise_rates: dict[str, float] | None = None,
        cl_regression: bool = False,
        signal_mode: str = "both",
        time_mask_bases: int = 0,
        time_mask_count: int = 1,
        shift_max_bases: float = 0.0,
        feature_noise_scale: float = 0.0,
        time_stretch_range: tuple[float, float] | None = None,
        dwell_template_table: str | Path | None = None,
        motif_offset: int | None = None,
        standardize_features: bool = False,
        feature_channel_names: Sequence[str] | None = None,
        selected_feature_channels: Sequence[str] | None = None,
        min_label_quality: float | None = None,
        signal_dtype: str = "float32",
    ):
        """
        Initialize dataset.

        Args:
            chunk_path: Path to .npz file with training chunks
            signal_len: Expected signal length (will pad/truncate)
            kmer_len: Expected k-mer length
            model_type: Model architecture name (e.g., "ConvLSTMDwell", "TransformerDwell")
            dwell_offset: Shift dwell/feature window toward 3' end (bases).
                Compensates for physical offset between motor protein and
                sensing region. Requires feature_left >= kmer_context + offset.
            chunks: Pre-loaded list of chunk dicts. When provided, chunk_path is
                ignored and no disk I/O occurs (useful for grid search caching).
            augmentation: Signal augmentation config dict. Keys:
                - jitter_std (float): Gaussian noise std dev (0 = disabled)
                - scale_range (tuple[float, float]): Random scale range (1.0, 1.0 = disabled)
            allow_encoding_fallback: When ``seq_encoding="signal_kmer"`` and the
                corpus carries no base-to-signal maps at all, fall back to
                ``base_onehot`` (warning) rather than raising. A corpus that
                carries them for *some* chunks is damaged and raises either way.
                Read :attr:`effective_seq_encoding` for what the dataset
                actually yields — it is a different model input, not a tuning
                difference, so callers that persist a config must record it.
            left_context: Left signal context (samples before focus base).
                When both left_context and right_context are provided, crop
                asymmetrically around the focus base instead of center-cropping.
            right_context: Right signal context (samples after focus base).
            strict_window: When the asymmetric crop (``left_context``/
                ``right_context``) reaches outside the stored chunk -- the
                corpus was prepared with a narrower ``signal_context`` than
                this window -- the shortfall is zero-padded either way; the
                default (False) logs one warning for the whole dataset the
                first time it happens, ``True`` raises immediately instead.
                A silently zero-padded tail is exactly what went undetected
                in two production retrains that trained with a wider
                ``right_context`` than the corpus was prepared with (#255).
            confound_encoder: Optional :class:`~leech.confounds.ConfoundEncoder`
                that maps each chunk to an integer confound class. When provided,
                each batch includes a ``confound_label`` tensor for adversarial
                training. Chunks whose confound value is unknown get ``-1``
                (ignored by the CE loss via ``ignore_index=-1``).
            label_noise_rates: Optional ``{source_group: flip_rate}`` mapping.
                When provided, each batch includes a ``noise_rate`` tensor
                (shape matching ``label``) built by looking up each chunk's
                ``source_group`` (missing/empty -> "unknown"); groups absent
                from the mapping get rate 0. Consumed by
                ``leech.losses.NoiseCorrectedBCEWithLogitsLoss``.
            cl_regression: When True, include ``cl_target`` in each batch
                (cl_value / 255.0 in [0,1]; sentinel -1.0 for missing).
            time_mask_bases: Max width in bases for time masking (0 = disabled).
                Zeros out contiguous blocks across signal, features, and sequence.
            time_mask_count: Number of time masks to apply per sample.
            shift_max_bases: Max cross-layer shift in bases (0 = disabled).
                Simulates motif anchor offset, applied consistently to all branches.
            feature_noise_scale: Per-channel Gaussian noise multiplier (0 = disabled).
                Noise std = feature_noise_scale * per-channel empirical std.
            time_stretch_range: ``(min, max)`` per-sample time-stretch factor,
                drawn uniformly per chunk ``(1.0, 1.0)`` = disabled). Resamples
                the signal window about the focus position (cropped/padded back
                to ``signal_len``), scales the CSR base-to-signal map by the
                same factor (so ``signal_kmer`` stays aligned), and scales the
                dwell-derived feature channels -- see
                :meth:`_apply_time_stretch` for the exact per-channel rule.
                Level channels are unchanged. Implemented only on the batched
                ``__getitems__`` fetch path: incompatible with
                ``shift_max_bases``/``time_mask_bases`` (which force the
                per-sample fallback) and with a corpus that degrades to a
                per-chunk list -- both raise at construction rather than
                silently skipping the augmentation.
            dwell_template_table: Path to TSV with per-AA per-position expected
                dwell times. When provided, 20 dwell ratio channels are appended
                to features: ``dwell / expected_dwell[AA_i, pos]`` for each of
                20 AAs. The correct AA's channel has ratio closest to 1.0.
                TSV columns: aa, position, dwell_mean, ... -- see
                :func:`load_dwell_template_table` for the optional header lines
                recording the motif_offset the table was built against. The
                ``dwell`` row to divide is resolved by name from
                :attr:`effective_feature_channels`, not assumed to be row 0
                (issue #366) -- raises ``ValueError`` at construction if
                ``dwell`` is not an effective channel. The table's covered
                position range is also checked against the corpus's feature
                window (issue #367; see :func:`check_dwell_template_coverage`
                and :attr:`dwell_template_positions`/
                :attr:`dwell_template_uncovered_columns`). Incompatible with
                ``time_stretch_range`` (issue #368): the template ratios are
                computed once here and are not rescaled by time-stretch.
            motif_offset: This run's motif_offset, used only to guard
                ``dwell_template_table`` against issue #364 -- a table whose
                ``position`` column was counted from a different focus base.
                Checked via :func:`check_dwell_template_motif_offset` when
                both this and ``dwell_template_table`` are given; ``None``
                (default) skips the check, e.g. for callers that do not yet
                know their own motif_offset.
            standardize_features: Compute corpus-wide per-channel feature
                mean/std once (see :attr:`feature_mean`/:attr:`feature_std`)
                for ``--standardize-features``. This dataset never applies
                them to its own output -- the caller (``train_model``) reads
                them and passes them to the model constructor, which builds a
                frozen affine layer from them. Meaningful only for the
                *training* dataset; a validation/test/predict dataset should
                leave this False and reuse the training corpus's stats via
                the model instead.
            feature_channel_names: The corpus's recorded feature-channel list
                (issue #358), e.g. read from ``prepare_config.json``'s
                ``feature_channels`` key. ``None`` (default) means
                :data:`~leech.constants.DEFAULT_FEATURE_CHANNELS` -- the
                historical twelve, which keys ``_apply_time_stretch``'s
                dwell/dwell_log/dwell_mean rule to the same positions (0, 1,
                2) it always used, so an unset corpus behaves identically to
                before this existed. Consulted when ``time_stretch_range`` is
                active (for the by-name lookup) and whenever
                ``selected_feature_channels`` is given (as the *nominal* list
                to reconcile against the tensor's actual stored row count --
                see :func:`~leech.constants.resolve_stored_feature_channels`).
            selected_feature_channels: Channel ablation (issue #358
                follow-up) -- select and reorder a SUBSET of the corpus's
                feature rows by name, resolved once here against the actual
                stored row count (not assumed position) and applied to every
                per-chunk feature array before anything else touches it, so
                ``num_features``, per-channel standardization stats,
                feature-noise augmentation and time-stretch's by-name dwell
                lookup all see the selected tensor. ``None`` (default) keeps
                every row exactly as before this existed -- selection logic
                does not run at all in that case, so an unset corpus is
                byte-identical. Raises ``ValueError`` naming any requested
                channel absent from the corpus's actual data (see
                :func:`~leech.constants.select_feature_channels`).
            min_label_quality: Drop chunks whose ``label_quality`` is below this
                (issue #398). Applied here, at load, so the threshold stays a
                sweepable training-time choice rather than an extraction-time
                boolean. Raises if the corpus has no scores or only some chunks
                are scored (see :func:`leech.label_quality.gate_mask`). ``None``
                (default) keeps every chunk.
            signal_dtype: Resident dtype of the stacked signal tensor,
                ``"float32"`` (default, byte-identical to before this existed)
                or ``"float16"`` (issue #448, ADR 0006 section 2: halves the
                largest resident tensor, ~28.8 of 36 GB on the production
                corpus, and it is multiplied by ``--gpus`` since every rank
                holds its own copy). Only the *stored* dtype changes: the
                signal is rounded to fp16 once, when the block is prepared
                (after pad/crop and the residual stack), and cast back to
                float32 right after the numpy gather, before time-stretch,
                augmentation or the model see it -- so nothing downstream is
                fp16. ``signal_mode`` and ``signal_residual`` are unaffected
                (the residual rides in the same tensor and is rounded with it).
        """
        if signal_dtype not in SIGNAL_DTYPES:
            raise ValueError(
                f"signal_dtype must be one of {sorted(SIGNAL_DTYPES)}, got {signal_dtype!r}"
            )
        self.signal_dtype = signal_dtype
        self._signal_store_dtype = SIGNAL_DTYPES[signal_dtype]
        self.chunk_path = chunk_path
        self._min_label_quality = min_label_quality
        self.signal_len = signal_len
        self.kmer_len = kmer_len
        self.model_type = model_type
        self.dwell_offset = dwell_offset
        self.augmentation = augmentation
        self.seq_encoding = seq_encoding
        self.signal_kmer_context = signal_kmer_context
        self.left_context = left_context
        self.right_context = right_context
        self._strict_window = strict_window
        self._crop_pad_warned = False
        self._time_mask_bases = time_mask_bases
        self._time_mask_count = time_mask_count
        self._shift_max_bases = shift_max_bases
        self._feature_noise_scale = feature_noise_scale
        self._standardize_features = standardize_features
        # Name -> row index in the recorded feature-channel list (issue
        # #358), resolved once here rather than per-batch. `None` when a
        # name is absent from the list (a custom `--feature-channels` run
        # that dropped it, or a channel that needs a k-mer table the run
        # didn't configure) -- `_apply_time_stretch` skips the corresponding
        # transform rather than guessing at a position.
        _fc_names = (
            list(feature_channel_names)
            if feature_channel_names is not None
            else list(DEFAULT_FEATURE_CHANNELS)
        )
        self._dwell_idx = _fc_names.index("dwell") if "dwell" in _fc_names else None
        self._dwell_log_idx = _fc_names.index("dwell_log") if "dwell_log" in _fc_names else None
        self._dwell_mean_idx = _fc_names.index("dwell_mean") if "dwell_mean" in _fc_names else None
        self._time_stretch_range = (
            tuple(time_stretch_range) if time_stretch_range is not None else (1.0, 1.0)
        )
        if self._time_stretch_range != (1.0, 1.0):
            lo, hi = self._time_stretch_range
            if lo <= 0 or hi <= 0 or lo > hi:
                raise ValueError(
                    f"time_stretch_range must be a positive (min, max) with min <= max, "
                    f"got {self._time_stretch_range}"
                )
            if self._forces_per_sample_fetch():
                raise ValueError(
                    "time_stretch_range is only implemented on the batched __getitems__ "
                    "fetch path, which shift_max_bases and time_mask_bases both bypass "
                    "(they draw one offset per sample and fall back to the per-sample "
                    "__getitem__ path). Disable one or the other."
                )
            if dwell_template_table is not None:
                # The 20 template ratio rows are computed once, at
                # construction, as dwell / expected -- time-stretch then
                # rescales `dwell` per sample without touching them, so under
                # stretch they silently stop equalling dwell / expected
                # (issue #368). Refuse the combination rather than accept it
                # quietly, same shape as the shift_max_bases/time_mask_bases
                # refusal just above.
                raise ValueError(
                    "time_stretch_range is incompatible with dwell_template_table: "
                    "the precomputed dwell-template ratio channels are not rescaled "
                    "by time-stretch, so they would silently disagree with a "
                    "stretched 'dwell' channel. Disable one or the other."
                )

        # Load dwell template table for 20-channel AA template features
        self._dwell_templates: np.ndarray | None = None
        self._template_min_pos: int = 0
        self._template_max_pos: int = 0
        self._template_aa_order: list[str] = []
        self._dwell_template_table_path: Path | None = None
        self.motif_offset = motif_offset
        self.dwell_template_motif_offset: int | None = None
        self.dwell_template_motif: str | None = None
        self.dwell_template_positions: tuple[int, int] | None = None
        self.dwell_template_header: dict[str, str] = {}
        self.dwell_template_uncovered_columns: int | None = None
        if dwell_template_table is not None:
            self._load_dwell_templates(Path(dwell_template_table))

        self._needs_features = requires_features(model_type)
        # Cached like _needs_features above: for a TOML/Graph architecture,
        # wide_features() re-resolves the config's `[params]` (dict build +
        # eval of every "${...}" expression) on every call, and the
        # row-wise fallback path calls it once per chunk.
        self._wide_features = wide_features(model_type)

        # Use pre-loaded chunks or load from file. Loading from a path streams
        # the per-chunk arrays out of the npz a row block at a time instead of
        # holding a full numpy copy alongside the tensors built from it (#211);
        # pre-loaded chunks have already paid that cost.
        self._array_stream: _ArrayStream | None = None
        self._npz_members: set[str] = set()
        self._s2s_csr: tuple[np.ndarray, np.ndarray] | None = None
        self._s2s_rows: np.ndarray | None = None
        if chunks is not None:
            logger.info(f"Using {len(chunks)} pre-loaded chunks (skipping disk I/O)")
            self.chunks = chunks
        elif chunk_path is not None:
            self._load_from_path(
                Path(chunk_path), signal_mode=signal_mode, seq_encoding=seq_encoding
            )
        else:
            raise ValueError("Either chunk_path or chunks must be provided")

        # Filter chunks with valid numeric labels (label_int). The columnar
        # path applied this at load, recording the same mask so npz rows stay
        # aligned with self.chunks — a mismatch here would pair signals with
        # the wrong labels silently.
        if not isinstance(self.chunks, ChunkTable):
            self.chunks = [c for c in self.chunks if c["label_int"] is not None]
            if min_label_quality is not None:
                scores = np.array(
                    [
                        np.nan if c.get("label_quality") is None else c["label_quality"]
                        for c in self.chunks
                    ],
                    dtype=np.float64,
                )
                gate = gate_mask(scores, min_label_quality)
                logger.info(
                    f"--min-label-quality {min_label_quality}: kept {int(gate.sum())} of "
                    f"{len(gate)} chunks"
                )
                self.chunks = [c for c, ok in zip(self.chunks, gate, strict=True) if ok]

        if len(self.chunks) == 0:
            raise ValueError(f"No valid chunks found{f' in {chunk_path}' if chunk_path else ''}")

        # Channel ablation (issue #358 follow-up): resolve and apply a
        # `selected_feature_channels` subset, once, against the corpus's
        # ACTUAL stored row count -- not the (possibly wider, if a `kmer_*`
        # name was recorded but never computed) nominal recorded list. Gated
        # entirely on `selected_feature_channels is not None` so an unset
        # corpus runs none of this new code and stays byte-identical to
        # before it existed.
        self._feature_row_idx: np.ndarray | None = None
        self.effective_feature_channels: list[str] | None = None
        if self._needs_features:
            if selected_feature_channels is not None:
                actual_count = self._stored_feature_row_count()
                if actual_count is None:
                    raise ValueError(
                        "selected_feature_channels was requested but this dataset's "
                        "stored feature row count could not be determined"
                        f"{f' ({chunk_path})' if chunk_path else ''}"
                    )
                available = resolve_stored_feature_channels(_fc_names, actual_count)
                row_idx = select_feature_channels(available, selected_feature_channels)
                self._feature_row_idx = np.asarray(row_idx, dtype=np.int64)
                effective_names = list(selected_feature_channels)
                # The tensor's channel axis now has the SELECTED order, not
                # the corpus's recorded order -- recompute the by-name
                # indices _apply_time_stretch uses against it.
                self._dwell_idx = (
                    effective_names.index("dwell") if "dwell" in effective_names else None
                )
                self._dwell_log_idx = (
                    effective_names.index("dwell_log") if "dwell_log" in effective_names else None
                )
                self._dwell_mean_idx = (
                    effective_names.index("dwell_mean") if "dwell_mean" in effective_names else None
                )
                self.effective_feature_channels = effective_names
            else:
                self.effective_feature_channels = _fc_names

        # Resolve the dwell-template append's row index by NAME, not by
        # convention (issue #366): a --feature-channels reorder can put
        # `dwell` at any row, and dividing row 0 regardless silently computes
        # nonsense ratios for every non-default channel order. Also check the
        # table's position coverage of the corpus's feature window, once,
        # here rather than per chunk (issue #367).
        self._dwell_template_row: int | None = None
        if self._dwell_templates is not None:
            if self.effective_feature_channels is None or (
                "dwell" not in self.effective_feature_channels
            ):
                raise ValueError(
                    "dwell_template_table requires a 'dwell' feature channel, but "
                    f"the effective feature channels are "
                    f"{self.effective_feature_channels!r}"
                )
            self._dwell_template_row = self.effective_feature_channels.index("dwell")
            logger.info(
                "dwell-template append resolved dwell channel to row %d of %s",
                self._dwell_template_row,
                self.effective_feature_channels,
            )

            kmer_context = self.kmer_len // 2
            fw_source = self.chunks if isinstance(self.chunks, ChunkTable) else self.chunks[0]
            raw_feat_start, raw_feat_end = feature_window_from_metadata(fw_source, kmer_context)
            feat_start, feat_end, _ = resolve_feature_window(
                raw_feat_start, raw_feat_end, kmer_context
            )
            self.dwell_template_uncovered_columns = check_dwell_template_coverage(
                self._dwell_template_table_path,
                self._template_min_pos,
                self._template_max_pos,
                feat_start,
                feat_end,
            )

        # Pre-tensorize: encode sequences, labels, signals, and features once.
        # Each accumulator fills one preallocated contiguous tensor — see
        # _TensorFill for why stacking a list instead doubles the peak.
        n_chunks = len(self.chunks)
        fill_encoded_seqs = _TensorFill("Encoded-sequence", n_chunks)
        fill_labels = _TensorFill("Label", n_chunks)
        fill_signals = _TensorFill("Signal", n_chunks)
        fill_features = _TensorFill("Feature", n_chunks)
        fill_confounds = _TensorFill("Confound", n_chunks)
        fill_cl_targets = _TensorFill("CL target", n_chunks)
        fill_noise_rates = _TensorFill("Noise rate", n_chunks)
        fill_focus_idx = _TensorFill("Focus-idx", n_chunks)
        self._encoded_seqs: list[torch.Tensor] = []
        self._labels: list[torch.Tensor] = []
        self._signals: list[torch.Tensor] = []
        self._features: list[torch.Tensor] = []
        self._confound_encoder = confound_encoder
        self._has_confound = confound_encoder is not None
        self._confound_labels: list[torch.Tensor] = []
        self._cl_regression = cl_regression
        self._cl_targets: list[torch.Tensor] = []
        self._label_noise_rates = label_noise_rates or {}
        self._has_noise_rates = bool(label_noise_rates)
        self._noise_rates: list[torch.Tensor] = []

        # Determine effective encoding, from the whole corpus rather than from
        # chunk 0 (#230). A corpus carries the signal_kmer inputs for every
        # chunk or for none: none is the version-skew case the fallback exists
        # for, and anything in between is damage.
        self._effective_seq_encoding = seq_encoding
        if seq_encoding == "signal_kmer":
            n_covered, n_total = self._signal_kmer_coverage()
            if n_covered < n_total:
                n_missing = n_total - n_covered
                detail = (
                    f"{n_missing} of {n_total} chunks ({n_missing / n_total:.1%}) lack "
                    f"seq_to_sig_map/sequence_with_kmer_context"
                    f"{f' in {chunk_path}' if chunk_path else ''}"
                )
                if n_covered:
                    # Ragged, not legacy — and no automatic choice is right.
                    # Encoding the uncovered rows anyway gives them all-zero
                    # sequence channels; switching the whole corpus to
                    # base_onehot on the strength of a few bad rows throws the
                    # encoding away for every good one. Both are the silent
                    # representation change this guard exists to prevent.
                    raise ValueError(
                        f"seq_encoding='signal_kmer': {detail}. A corpus carries "
                        "base-to-signal maps for every chunk or for none; re-prepare "
                        "it, or ask for --seq-encoding base_onehot explicitly."
                    )
                if not allow_encoding_fallback:
                    raise ValueError(
                        f"seq_encoding='signal_kmer' was requested but {detail}. "
                        "Re-prepare the corpus with a leech version that writes "
                        "base-to-signal maps, or ask for --seq-encoding base_onehot "
                        "explicitly."
                    )
                logger.warning("%s; falling back to base_onehot encoding", detail)
                self._effective_seq_encoding = "base_onehot"
                self._s2s_csr = None

        # Detect signal_residual channel and apply signal_mode
        self._signal_mode = signal_mode
        if self._array_stream is not None:
            # Arrays were deferred, so presence is a property of the file.
            self._has_signal_residual = bool(
                {"signal_residuals_flat", "signal_residuals"} & self._npz_members
            )
        else:
            self._has_signal_residual = self.chunks[0].get("signal_residual") is not None
        if signal_mode == "both" and self._has_signal_residual:
            self.signal_channels = 2
        else:
            self.signal_channels = 1

        # Detect multi-class: if any label_int > 1, use long dtype for
        # CrossEntropyLoss. Off the column when there is one — the generator
        # form builds a row view per chunk, 150 ms per 200k chunks for a max.
        if isinstance(self.chunks, ChunkTable):
            max_label = int(self.chunks.require_values("label_int").max())
        else:
            max_label = max(c["label_int"] for c in self.chunks)
        self._multiclass = max_label > 1

        # For signal_kmer encoding, the on-the-fly inputs are a few hundred
        # bytes/chunk (seq_ints int8 + seq_to_sig_map int32) vs ~77 KB/chunk
        # for the encoded output — orders of magnitude smaller. We stash the
        # compact inputs here and encode lazily: `__getitems__` calls
        # `encode_signal_kmer_batch` once per DataLoader batch (rayon-parallel
        # in Rust, issue #260) rather than looping the single-row encoder once
        # per chunk; `__getitem__`'s single-item path still calls the
        # single-row `encode_signal_kmer`. base_onehot stays eagerly
        # tensorized (88 floats/chunk; not worth deferring).
        self._seq_ints: list[np.ndarray] = []
        self._seq_to_sig: list[np.ndarray] = []
        self._seq_ints_tensor: torch.Tensor | None = None

        # Arrays come either from the chunk dicts (pre-loaded / legacy corpus)
        # or a row-block stream over the npz. Both fill the same accumulators.
        # A streamed corpus is handled a whole block at a time: the arrays
        # arrive in blocks of ~1,500 rows, and taking them apart to prepare one
        # row at a time cost 58-67 us per chunk — six to seven minutes of
        # single-threaded startup on a 6.7M-chunk corpus, none of it I/O.
        fills = {
            "signals": fill_signals,
            "encoded_seqs": fill_encoded_seqs,
            "labels": fill_labels,
            "features": fill_features,
            "confounds": fill_confounds,
            "cl_targets": fill_cl_targets,
            "noise_rates": fill_noise_rates,
        }
        # Per-chunk focus index within the final signal_len tensor, needed only
        # by time-stretch. Computed here (not re-derived later) because the raw,
        # pre-pad/crop signal length is only available during this fill pass --
        # self.chunks' array fields are nulled out once tensorization finishes.
        if self._time_stretch_range != (1.0, 1.0):
            fills["focus_idx"] = fill_focus_idx
        if self._block_fill_supported():
            self._fill_from_blocks(fills)
        else:
            self._fill_from_rows(fills)

        # Every per-chunk tensor now lives in one contiguous buffer. That isn't
        # just for cache friendliness — it's required for fork-safety. A
        # DataLoader with num_workers > 0 forks worker processes that COW-inherit
        # the parent's address space. CPython refcounts live inside each
        # PyObject header, so a worker iterating a list of N tensors writes to N
        # separate page-resident headers and faults every page into a private
        # copy, multiplying peak RSS by (1 + num_workers). A single contiguous
        # tensor keeps its data buffer outside Python's GC, so the buffer
        # pages are genuinely shared across the fork.
        self._signals_tensor, self._signals = fill_signals.finish()
        self._encoded_seqs_tensor, self._encoded_seqs = fill_encoded_seqs.finish()

        # Compact signal_kmer inputs — only populated when encoding == signal_kmer.
        # Stacked into fork-safe int tensors. encode_signal_kmer is then called
        # lazily per-sample in __getitem__ (workers parallelize behind prefetch).
        # Chunks have variable basecalled sequence lengths near the motif, so we
        # pad to the per-array max. Padding values are chosen so the encoder
        # gracefully ignores them: seq_ints=-1 hits the encoder's `base < 0`
        # skip; seq_to_sig=signal_len makes its `sig_start < signal_len` check
        # fail, writing nothing for the padded positions.
        #
        # The block-wise filler builds the padded int8 matrix straight off the
        # text column and leaves ``_seq_ints_tensor`` set; the per-chunk path
        # leaves a list to pad here. Either way the CSR expansion below runs.
        self._seq_to_sig_tensor: torch.Tensor | None = None
        if self._effective_seq_encoding == "signal_kmer" and (
            self._seq_ints or self._seq_ints_tensor is not None
        ):
            if self._seq_ints:
                max_seq_ints_len = max(s.shape[0] for s in self._seq_ints)
                n = len(self._seq_ints)
                padded_seq_ints = np.full((n, max_seq_ints_len), -1, dtype=np.int8)
                for i, si in enumerate(self._seq_ints):
                    padded_seq_ints[i, : si.shape[0]] = si
                self._seq_ints_tensor = torch.from_numpy(padded_seq_ints)
                self._seq_ints = []
            assert self._seq_ints_tensor is not None  # set by one of the two fills above
            n = int(self._seq_ints_tensor.shape[0])

            if self._s2s_csr is not None:
                # Streaming path: expand every map at once from the CSR pair,
                # instead of one astype/clip per chunk.
                values, offsets = self._s2s_csr
                crop_starts = None
                if self.left_context is not None and self.right_context is not None:
                    crop_starts = self._crop_starts(values, offsets) - self.left_context
                padded_s2s = _expand_seq_to_sig_csr(
                    values,
                    offsets,
                    self._s2s_rows,
                    signal_len=signal_len,
                    crop_starts=crop_starts,
                )
                self._s2s_csr = None
            else:
                max_s2s_len = max(s.shape[0] for s in self._seq_to_sig)
                padded_s2s = np.full((n, max_s2s_len), signal_len, dtype=np.int32)
                for i, s2s in enumerate(self._seq_to_sig):
                    padded_s2s[i, : s2s.shape[0]] = s2s
            self._seq_to_sig_tensor = torch.from_numpy(padded_s2s)
            self._seq_to_sig = []

        self._labels_tensor, self._labels = fill_labels.finish()

        self._features_tensor: torch.Tensor | None = None
        if self._needs_features:
            self._features_tensor, self._features = fill_features.finish()

        self._confound_labels_tensor: torch.Tensor | None = None
        if self._has_confound:
            self._confound_labels_tensor, self._confound_labels = fill_confounds.finish()

        self._cl_targets_tensor: torch.Tensor | None = None
        if self._cl_regression:
            self._cl_targets_tensor, self._cl_targets = fill_cl_targets.finish()

        self._noise_rates_tensor: torch.Tensor | None = None
        if self._has_noise_rates:
            self._noise_rates_tensor, self._noise_rates = fill_noise_rates.finish()

        self._focus_idx_tensor: torch.Tensor | None = None
        if self._time_stretch_range != (1.0, 1.0):
            self._focus_idx_tensor, _leftover_focus_idx = fill_focus_idx.finish()
            if _leftover_focus_idx:
                # A per-chunk scalar column never disagrees in shape, so this
                # should be unreachable -- but if it ever is, time-stretch has
                # no per-row focus to anchor on, and _apply_time_stretch would
                # silently fall back to a wrong constant. Fail loudly instead.
                raise ValueError(
                    "time_stretch_range: could not build a per-chunk focus-index "
                    "column (unexpected shape mismatch in _TensorFill)"
                )

        # Drop the raw numpy arrays from self.chunks now that everything has
        # been pre-tensorized. External code (samplers, label tally, feature
        # window introspection) still reads the small scalar/string fields,
        # so we keep self.chunks alive but null out the per-chunk arrays.
        # Without this, each chunk dict keeps a ~50 KB numpy view alive and
        # the same COW blowup hits during DataLoader fork.
        if not isinstance(self.chunks, ChunkTable):
            for chunk in self.chunks:
                for key in (
                    "signal",
                    "signal_residual",
                    "dwell",
                    "features",
                    "seq_to_sig_map",
                    "sequence_with_kmer_context",
                ):
                    if key in chunk:
                        chunk[key] = None

        # Same reasoning for the streaming bookkeeping: one row per chunk each,
        # and a DataLoader that spawns workers pickles whatever is still here.
        self._s2s_csr = None
        self._s2s_rows = None
        if self._array_stream is not None:
            self._array_stream.keep = None

        # Precompute per-channel feature stds for feature noise augmentation.
        # Reuse the already-stacked features tensor when available.
        self._feature_stds: torch.Tensor | None = None
        if self._feature_noise_scale > 0 and self._needs_features:
            if self._features_tensor is not None:
                self._feature_stds = self._features_tensor.std(dim=0)  # (C, K)
            else:
                logger.warning("Feature shapes differ, feature noise disabled")
                self._feature_noise_scale = 0.0

        # Corpus-wide per-channel mean/std for --standardize-features (#283):
        # one number per feature channel, reusing the same already-stacked
        # _features_tensor as the noise pass above rather than a second scan.
        # Collapsed over both the chunk axis AND the window axis (dim 0 and
        # 2) -- unlike the noise std, which is deliberately per-position --
        # because a channel's physical scale (a dwell sample count, a
        # MAD-unit level stat, ...) is a property of the channel, not of
        # where in the window it's read.
        self.feature_mean: torch.Tensor | None = None
        self.feature_std: torch.Tensor | None = None
        if self._standardize_features and self._needs_features:
            if self._features_tensor is not None:
                self.feature_mean = self._features_tensor.mean(dim=(0, 2))  # (C,)
                self.feature_std = self._features_tensor.std(dim=(0, 2))  # (C,)
            else:
                logger.warning(
                    "Feature shapes differ across chunks; --standardize-features disabled"
                )
                self._standardize_features = False

        # Approx samples per base for cross-layer shift/mask
        self._samples_per_base = signal_len / max(kmer_len, 1)

        # Whether __getitems__ can gather a batch straight out of the
        # contiguous tensors. Every field has to be one: a field that degraded
        # to a list of per-chunk tensors has no batch to gather.
        self._batched_fetch = (
            self._signals_tensor is not None
            and self._labels_tensor is not None
            and (not self._needs_features or self._features_tensor is not None)
            and (not self._has_confound or self._confound_labels_tensor is not None)
            and (not self._cl_regression or self._cl_targets_tensor is not None)
            and (not self._has_noise_rates or self._noise_rates_tensor is not None)
            and (self._time_stretch_range == (1.0, 1.0) or self._focus_idx_tensor is not None)
            and (
                (self._seq_ints_tensor is not None and self._seq_to_sig_tensor is not None)
                if self._effective_seq_encoding == "signal_kmer"
                else self._encoded_seqs_tensor is not None
            )
        )
        if self._time_stretch_range != (1.0, 1.0) and not self._batched_fetch:
            raise ValueError(
                "time_stretch_range requires the dataset to support the batched "
                "__getitems__ fetch path (contiguous per-field tensors); this corpus "
                "degraded to a per-chunk list (see the 'shapes differ' warning above "
                "if logged), which has no per-sample implementation of time-stretch."
            )

        _n_encoded = (
            self._encoded_seqs_tensor.shape[0]
            if self._encoded_seqs_tensor is not None
            else len(self._encoded_seqs)
        )
        logger.debug(
            f"Pre-tensorized {len(self.chunks)} chunks "
            f"({_n_encoded} sequences encoded, encoding={self._effective_seq_encoding})"
        )

    @property
    def _table(self) -> ChunkTable:
        """``self.chunks`` as the columnar table the block-fill path requires.

        Only the block fill reads whole columns; the row-wise fallback walks a
        list of dicts and never gets here. Raising names the broken invariant
        rather than leaving an ``AttributeError`` on a ``list`` to be decoded.
        """
        if not isinstance(self.chunks, ChunkTable):
            raise TypeError(
                f"columnar access needs a ChunkTable, but chunks is {type(self.chunks).__name__}"
            )
        return self.chunks

    @property
    def effective_seq_encoding(self) -> str:
        """The encoding this dataset actually yields.

        Differs from the requested ``seq_encoding`` only when a
        ``signal_kmer`` request fell back to ``base_onehot``. That is a
        different model input — ``(36, signal_len)`` against ``(4, kmer_len)``
        — so anything that builds a model or writes a config has to read this
        rather than what was asked for (#230).
        """
        return self._effective_seq_encoding

    def _signal_kmer_coverage(self) -> tuple[int, int]:
        """How many chunks can supply signal_kmer inputs, out of how many.

        A chunk needs both halves: a non-empty base-to-signal map and a k-mer
        context string. Chunk 0 decided this for the whole corpus until #230,
        which is wrong in both directions — a corpus whose first row happens to
        have an empty map flips every other row to ``base_onehot``, and a
        corpus where chunk 0 is fine but later rows are not passes the check
        and encodes those rows from data that isn't there (they come out as
        all-zero sequence channels, silently).
        """
        n_total = len(self.chunks)
        if isinstance(self.chunks, ChunkTable):
            # Streaming path: the maps were deferred out of the chunk dicts, so
            # ask the CSR arrays. One vectorised pass over data already in
            # memory rather than a row view per chunk.
            context = self.chunks.values("sequence_with_kmer_context")
            if self._s2s_csr is None or context is None:
                return 0, n_total
            offsets = self._s2s_csr[1]
            rows = self._s2s_rows
            assert rows is not None
            has_map = offsets[rows + 1] > offsets[rows]
            has_context = context != context.dtype.type("")
            return int(np.count_nonzero(has_map & has_context)), n_total

        n_covered = 0
        for chunk in self.chunks:
            seq_to_sig = chunk.get("seq_to_sig_map")
            if (
                seq_to_sig is not None
                and len(seq_to_sig) > 0
                and chunk.get("sequence_with_kmer_context")
            ):
                n_covered += 1
        return n_covered, n_total

    # =========================================================================
    # Tensorizing: one row at a time, or a whole row block at a time
    # =========================================================================

    def _fill_from_rows(self, fills: dict[str, _TensorFill]) -> None:
        """Prepare one chunk at a time — the original, and still the reference.

        Used for pre-loaded chunk lists, corpora too old to stream, and every
        option combination :meth:`_block_fill_supported` declines. The
        block-wise filler must agree with this one bit for bit;
        ``tests/test_dataset_streaming.py`` holds it to that.
        """
        array_iter = iter(self._array_stream) if self._array_stream is not None else None
        # The one metadata field read for every chunk on the default encoding.
        # Reading the column directly hands `_encode_sequence` the bytes it
        # wants and skips a row view per chunk; dicts have nothing to hoist.
        sequence_column = (
            self.chunks.values("sequence") if isinstance(self.chunks, ChunkTable) else None
        )
        stream_dwell_width = (
            self._array_stream.dwell_width if self._array_stream is not None else None
        )
        signal_len = self.signal_len

        for row, chunk in enumerate(self.chunks):
            arrays = chunk if array_iter is None else next(array_iter)

            if self._effective_seq_encoding == "signal_kmer":
                seq_ctx = chunk["sequence_with_kmer_context"]
                seq_ints = sequence_to_int(seq_ctx).astype(np.int8, copy=False)
                self._seq_ints.append(seq_ints)

                if self._s2s_csr is None:
                    # Non-streaming path: one map per chunk dict. The streaming
                    # path expands all of them at once, after this loop.
                    s2s = chunk["seq_to_sig_map"].astype(np.int32, copy=True)
                    if self.left_context is not None and self.right_context is not None:
                        stored_focus = chunk.get("focus_signal_pos")
                        focus_pos = stored_focus if stored_focus is not None else int(s2s[-1]) // 2
                        crop_start = focus_pos - self.left_context
                        s2s -= crop_start
                        np.clip(s2s, 0, signal_len, out=s2s)
                    self._seq_to_sig.append(s2s)
            else:
                # Pre-encode sequence (vectorized, no Python loop)
                sequence = chunk["sequence"] if sequence_column is None else sequence_column[row]
                fills["encoded_seqs"].append(self._encode_sequence(sequence))

            # Pre-create label tensor: long for multi-class, float for binary
            if self._multiclass:
                fills["labels"].append(torch.tensor(chunk["label_int"], dtype=torch.long))
            else:
                fills["labels"].append(torch.tensor([chunk["label_int"]], dtype=torch.float32))

            # Pre-tensorize signal: pad/crop once instead of every __getitem__ call
            signal = arrays["signal"]
            if signal.dtype != np.float32:
                signal = signal.astype(np.float32)
            signal_residual = arrays.get("signal_residual")
            if signal_residual is not None and signal_residual.dtype != np.float32:
                signal_residual = signal_residual.astype(np.float32)
            focus_signal_pos = chunk.get("focus_signal_pos")
            fills["signals"].append(
                self._store_signal(
                    self._prepare_signal(signal, signal_residual, focus_signal_pos=focus_signal_pos)
                )
            )

            if "focus_idx" in fills:
                stored_len_i = signal.shape[0]
                if focus_signal_pos is None:
                    focus_signal_pos = stored_len_i // 2
                fills["focus_idx"].append(
                    torch.tensor(
                        self._time_stretch_focus_for_chunk(focus_signal_pos, stored_len_i),
                        dtype=torch.int64,
                    )
                )

            # Pre-tensorize features: apply dwell_offset slicing once
            if self._needs_features:
                dwell_width = (
                    stream_dwell_width if stream_dwell_width is not None else len(chunk["dwell"])
                )
                fills["features"].append(
                    self._prepare_features(arrays["features"], dwell_width, chunk)
                )

            # Confound label for adversarial training. The encoder reads the
            # configured chunk field and maps it to a class int (-1 = ignore).
            if self._confound_encoder is not None:
                confound_class = self._confound_encoder.encode(chunk)
                fills["confounds"].append(torch.tensor(confound_class, dtype=torch.long))

            # CL regression target (cl_value / 255.0; sentinel -1.0 for missing)
            if self._cl_regression:
                cl_val = chunk.get("cl_value")
                if cl_val is not None and cl_val >= 0:
                    fills["cl_targets"].append(torch.tensor(cl_val / 255.0, dtype=torch.float32))
                else:
                    fills["cl_targets"].append(torch.tensor(-1.0, dtype=torch.float32))

            # Label-noise flip rate for noise_corrected_bce, keyed by
            # source_group (mirrors _source_group_counts' own "unknown"
            # fallback for an absent/empty group). Unmapped groups get 0.
            if self._has_noise_rates:
                group = chunk.get("source_group") or "unknown"
                rate = self._label_noise_rates.get(group, 0.0)
                fills["noise_rates"].append(torch.tensor([rate], dtype=torch.float32))

    def _block_fill_supported(self) -> bool:
        """Can this corpus and option set be tensorized a block at a time?

        One decision for the whole dataset rather than one per block: every
        case the vectorized filler cannot express is a property of the corpus
        or of the options, and all of them are readable before the first block
        arrives — a text column whose rows are not all the same length, a dwell
        template (whose append is inherently per chunk), an asymmetric crop
        whose in-bounds width differs from ``signal_len``, a feature window
        that runs off the array. When any holds, everything takes
        :meth:`_fill_from_rows`, which is the definition of the right answer.
        """
        table = self.chunks
        stream = self._array_stream
        if stream is None or not isinstance(table, ChunkTable):
            return False
        if self._dwell_templates is not None:
            return False  # the per-AA template append reads one chunk at a time

        if self._effective_seq_encoding == "signal_kmer":
            if _byte_matrix(table.values("sequence_with_kmer_context")) is None:
                return False
        else:
            flat = _byte_matrix(table.values("sequence"))
            if flat is None:
                return False
            # numpy strips trailing NULs from a fixed-width row, so a padded
            # row is a short sequence: ragged, and the row path degrades it to
            # a list of per-chunk tensors.
            if flat.shape[1] and bool(np.any(flat[:, -1] == 0)):
                return False

        stored_len = stream.row_shapes["signal"][0]
        if self.left_context is not None and self.right_context is not None:
            width = self.left_context + self.right_context
            if stored_len == 0:
                return False
            if width != self.signal_len:
                # The overhang branch pads to signal_len while the in-bounds
                # branch is `width` wide; when they disagree the output is
                # ragged and only the row path can produce it.
                starts = self._focus_positions(stored_len) - self.left_context
                if np.any(starts < 0) or np.any(starts + width > stored_len):
                    return False

        if self._needs_features:
            shape = stream.row_shapes["features"]
            if len(shape) != 2 or shape[0] * shape[1] == 0:
                return False
            dwell_width = stream.dwell_width
            if dwell_width is not None and dwell_width > self.kmer_len and not self._wide_features:
                starts = self._feature_slice_starts(dwell_width)
                if np.any(starts < 0) or np.any(starts + self.kmer_len > shape[1]):
                    return False  # let the row path raise the documented ValueError
        return True

    def _fill_from_blocks(self, fills: dict[str, _TensorFill]) -> None:
        """Prepare a whole row block at a time.

        Same outputs as :meth:`_fill_from_rows`, reached with one vectorized
        call per block instead of one Python call per chunk. Everything the
        row loop reads out of the metadata one chunk at a time — labels,
        sequences, focus positions, feature windows, confound classes, CL
        targets — is a column, so it is read once for the corpus and sliced
        per block; only the signal and feature arrays are genuinely per block.
        """
        table = self._table
        stream = self._array_stream
        assert stream is not None

        if self._effective_seq_encoding == "signal_kmer":
            self._seq_ints_tensor = self._seq_ints_from_column()
            sequence_bytes = None
        else:
            # A view of the column, not a copy: the one-hot expansion is 4
            # floats per base and only ever exists for one block at a time.
            sequence_bytes = _byte_matrix(table.values("sequence"))

        labels = self._label_column()
        confounds = self._confound_column() if self._has_confound else None
        cl_targets = self._cl_target_column() if self._cl_regression else None
        noise_rates = self._noise_rate_column() if self._has_noise_rates else None

        stored_len = stream.row_shapes["signal"][0]
        asymmetric = self.left_context is not None and self.right_context is not None
        focus = self._focus_positions(stored_len) if asymmetric else None
        feature_starts = (
            self._feature_slice_starts(stream.dwell_width)
            if self._needs_features and stream.dwell_width is not None
            else None
        )
        focus_idx_col = (
            self._time_stretch_focus_column(stored_len) if "focus_idx" in fills else None
        )

        for start, arrays in stream.blocks():
            stop = start + len(arrays["signal"])

            signal = arrays["signal"]
            if signal.dtype != np.float32:
                signal = signal.astype(np.float32)
            residual = arrays.get("signal_residual")
            if residual is not None and residual.dtype != np.float32:
                residual = residual.astype(np.float32)
            fills["signals"].extend(
                self._store_signal(
                    self._prepare_signals_block(
                        signal, residual, None if focus is None else focus[start:stop]
                    )
                )
            )

            if sequence_bytes is not None:
                fills["encoded_seqs"].extend(
                    self._encode_sequences_block(sequence_bytes[start:stop])
                )
            fills["labels"].extend(labels[start:stop])
            if self._needs_features:
                fills["features"].extend(
                    self._prepare_features_block(
                        arrays["features"],
                        stream.dwell_width,
                        None if feature_starts is None else feature_starts[start:stop],
                    )
                )
            if confounds is not None:
                fills["confounds"].extend(confounds[start:stop])
            if cl_targets is not None:
                fills["cl_targets"].extend(cl_targets[start:stop])
            if noise_rates is not None:
                fills["noise_rates"].extend(noise_rates[start:stop])
            if focus_idx_col is not None:
                fills["focus_idx"].extend(torch.from_numpy(focus_idx_col[start:stop]))

    # -- column readers: the metadata half of the block-wise filler ----------

    def _label_column(self) -> torch.Tensor:
        """Every chunk's label, in the dtype and shape the model expects.

        Long ``(N,)`` for multi-class (CrossEntropyLoss), float ``(N, 1)`` for
        binary — the stacked form of the per-chunk ``torch.tensor`` calls.
        """
        raw = self._table.require_values("label_int")
        if self._multiclass:
            return torch.from_numpy(raw.astype(np.int64))
        return torch.from_numpy(raw.astype(np.float32)).unsqueeze(1)

    def _cl_target_column(self) -> torch.Tensor:
        """``cl_value / 255.0`` per chunk, with -1.0 where the value is missing."""
        raw = self._table.values("cl_value")
        n = len(self.chunks)
        if raw is None:
            return torch.full((n,), -1.0, dtype=torch.float32)
        return torch.from_numpy(np.where(raw >= 0, raw / 255.0, -1.0).astype(np.float32))

    def _confound_column(self) -> torch.Tensor:
        """Confound class per chunk (-1 = ignore), mapped through the encoder.

        The encoder's table is keyed by the chunk's *translated* value (a str,
        or an int with the missing-value sentinel resolved), so the mapping is
        applied to the column's distinct values — a few hundred at most — and
        broadcast back rather than looked up per chunk.
        """
        encoder = self._confound_encoder
        assert encoder is not None
        table = self._table
        n = len(table)
        raw = table.values(encoder.source)
        if raw is None:
            # The corpus has no such field; every chunk reads as None.
            return torch.full((n,), encoder.value_to_class.get(None, -1), dtype=torch.long)
        uniques, first_row, inverse = np.unique(raw, return_index=True, return_inverse=True)
        lookup = np.array(
            [
                encoder.value_to_class.get(table.value(encoder.source, int(row)), -1)
                for row in first_row
            ],
            dtype=np.int64,
        )
        return torch.from_numpy(lookup[inverse.reshape(-1)])

    def _noise_rate_column(self) -> torch.Tensor:
        """Per-chunk label-noise flip probability, ``(N, 1)`` float32.

        Looked up from ``source_group`` via ``label_noise_rates`` (unmapped
        groups default to 0.0). Mirrors ``_source_group_counts``' own
        normalization of an absent/empty ``source_group`` to ``"unknown"``, so
        a ``--label-noise-rate`` mapping keyed on ``"unknown"`` reaches exactly
        the chunks ``--balance-groups`` already treats as one group.
        """
        table = self._table
        n = len(table)
        raw = table.values("source_group")
        if raw is None:
            rate = self._label_noise_rates.get("unknown", 0.0)
            return torch.full((n, 1), rate, dtype=torch.float32)
        uniques, inverse = np.unique(raw, return_inverse=True)
        lookup = np.array(
            [
                self._label_noise_rates.get(
                    (value.decode() if isinstance(value, bytes) else str(value)) or "unknown", 0.0
                )
                for value in uniques
            ],
            dtype=np.float32,
        )
        return torch.from_numpy(lookup[inverse.reshape(-1)]).unsqueeze(1)

    def _focus_positions(self, stored_len: int) -> np.ndarray:
        """Focus signal position per chunk, or the centre when none is stored."""
        column = self._table.values("focus_signal_pos")
        if column is None:
            return np.full(len(self.chunks), stored_len // 2, dtype=np.int64)
        return column.astype(np.int64)

    @staticmethod
    def _center_crop_start(stored_len: int, signal_len: int) -> int:
        """The start :meth:`_prepare_signal`/:meth:`_prepare_signals_block`'s
        symmetric center-crop uses when ``stored_len > signal_len`` (0
        otherwise -- a right-pad or an exact-width match never shifts
        anything). One definition, shared by the crop itself and by
        time-stretch's focus-position tracking
        (:meth:`_time_stretch_focus_for_chunk`/:meth:`_time_stretch_focus_column`),
        so the two cannot drift the way #281's review caught: the crop and
        the "where did the crop leave the focus" bookkeeping used to be two
        independent copies of the same arithmetic.
        """
        return (stored_len - signal_len) // 2 if stored_len > signal_len else 0

    def _time_stretch_focus_for_chunk(self, focus_signal_pos: int, stored_len: int) -> int:
        """Index of the focus base within the final ``signal_len`` tensor, for one chunk.

        Mirrors what :meth:`_prepare_signal` actually does to the signal, so
        time-stretch anchors on the same sample it never moves:

        - asymmetric crop (``left_context``/``right_context`` both set):
          always ``left_context`` -- every row's crop starts at
          ``focus - left_context``, so the focus lands at that fixed offset
          regardless of the chunk's own ``focus_signal_pos``.
        - otherwise: ``focus_signal_pos`` unchanged -- a right-pad (stored
          signal no longer than ``signal_len``) or an exact-width match never
          moves an earlier sample -- unless the stored signal is *longer*
          than ``signal_len``, in which case ``_prepare_signal``'s
          symmetric center-crop start (:meth:`_center_crop_start`) is
          subtracted. This is the branch a plain ``leech model train`` run
          takes: it exposes no singular ``--left-context``/``--right-context``
          override, so a corpus prepared with an asymmetric
          ``--signal-context`` reaches this method with its true, off-centre
          ``focus_signal_pos`` -- assuming ``signal_len // 2`` here silently
          decorrelates the stretched signal, map and features from the real
          focus (#281 review).

        Clamped to ``[0, signal_len)``: a ``signal_len`` far smaller than the
        stored width can center-crop the focus out of the window entirely
        (``crop_start`` bigger than ``focus_signal_pos``), a pre-existing
        degenerate config this method does not invent -- ``_prepare_signal``
        already hands back a window that does not contain the focus base at
        all, so no anchor is "correct" here. The clamp only keeps the warp's
        anchor a valid index instead of an arbitrary out-of-window one.
        """
        if self.left_context is not None and self.right_context is not None:
            return self.left_context
        focus_idx = focus_signal_pos - self._center_crop_start(stored_len, self.signal_len)
        return int(np.clip(focus_idx, 0, self.signal_len - 1))

    def _time_stretch_focus_column(self, stored_len: int) -> np.ndarray:
        """:meth:`_time_stretch_focus_for_chunk` for every chunk at once.

        ``stored_len`` is the corpus-wide stored signal width -- constant
        across a flat/rectangular npz corpus, the same assumption
        :meth:`_focus_positions` and the asymmetric-crop path already make.
        """
        if self.left_context is not None and self.right_context is not None:
            return np.full(len(self.chunks), self.left_context, dtype=np.int64)
        crop_start = self._center_crop_start(stored_len, self.signal_len)
        focus_idx = self._focus_positions(stored_len) - crop_start
        return np.clip(focus_idx, 0, self.signal_len - 1)

    def _feature_slice_starts(self, dwell_width: int) -> np.ndarray:
        """Per-chunk k-mer-aligned start into the feature array.

        The column form of the ``feature_start`` resolution in
        :meth:`_prepare_features`. ``feature_left`` is not represented here
        because it is never a column — only a legacy chunk-dict field, which
        goes down the row path anyway.
        """
        table = self._table
        kmer_context = self.kmer_len // 2
        column = table.values("feature_start")
        if column is not None:
            feat_start = column.astype(np.int64)
        else:
            margin = table.values("dwell_margin_left")
            if margin is not None:
                feat_start = -(kmer_context + margin.astype(np.int64))
            else:
                feat_start = np.full(len(table), -(dwell_width - 1) // 2, dtype=np.int64)
        return (-kmer_context) - feat_start + self.dwell_offset

    def _seq_ints_from_column(self) -> torch.Tensor | None:
        """The padded int8 ``seq_ints`` matrix, straight off the text column.

        ``sequence_to_int`` maps anything that is not a base to -1, which is
        also the padding value the encoder skips — so the NUL padding numpy
        already holds in a fixed-width bytes column encodes to exactly what
        the per-chunk path pads with, and no mask is needed.
        """
        flat = _byte_matrix(self._table.values("sequence_with_kmer_context"))
        if flat is None:
            return None
        width = flat.shape[1]
        if width:
            # Trailing NULs are padding; the widest real sequence sets the
            # matrix width, exactly as max(len) does on the row path.
            trailing = (flat[:, ::-1] != 0).argmax(axis=1)
            empty = ~flat.any(axis=1)
            lengths = np.where(empty, 0, width - trailing)
            width = int(lengths.max()) if len(lengths) else 0
        return torch.from_numpy(np.ascontiguousarray(_BASE_INT_MAP[flat[:, :width]]))

    def _note_crop_padding(self, available_left: int, available_right: int, n_padded: int) -> None:
        """Report an asymmetric crop that ran outside the stored chunk.

        The one place this is detected for both :meth:`_prepare_signal` (the
        row path) and :meth:`_prepare_signals_block` (the block path), so a
        corpus prepared with a narrower ``signal_context`` than
        ``left_context``/``right_context`` request cannot silently zero-pad a
        production run the way it did for two retrains before #255: nothing
        raised, and nothing logged, so the last 75 samples of every chunk were
        zero for a `right_context` 75 samples wider than the stored corpus.
        """
        if n_padded <= 0:
            return
        left, right = self.left_context, self.right_context
        self._warn_or_raise_padding(
            f"asymmetric crop window (left_context={left}, right_context={right}) "
            f"reaches outside the stored chunk (stored left={available_left}, "
            f"stored right={available_right} samples around the focus base)",
            n_padded,
        )

    def _note_plain_pad(self, stored_len: int, n_padded: int) -> None:
        """Report the symmetric case: ``signal_len`` wider than the stored chunk.

        Reached when ``left_context``/``right_context`` are not set at all, so
        :meth:`_prepare_signal`/:meth:`_prepare_signals_block` just centre-pad
        the whole stored chunk out to ``signal_len`` -- the same silent
        zero-pad-on-mismatch failure mode as the asymmetric crop
        (:meth:`_note_crop_padding`), reachable from the plainer, more common
        ``--signal-len`` invocation that has no ``left_context``/
        ``right_context`` to name.
        """
        if n_padded <= 0:
            return
        self._warn_or_raise_padding(
            f"requested signal_len={self.signal_len} exceeds the stored chunk "
            f"(stored length={stored_len} samples)",
            n_padded,
        )

    def _warn_or_raise_padding(self, detail: str, n_padded: int) -> None:
        """Shared warn-once-or-raise mechanics for :meth:`_note_crop_padding` and
        :meth:`_note_plain_pad`.

        Raises immediately when ``strict_window`` was requested; otherwise
        warns once per dataset (subsequent calls are no-ops) rather than once
        per chunk, since a corpus/window mismatch is constant for the whole
        run and a Python warning per row would be the majority of __init__.
        """
        if self._strict_window:
            raise ValueError(
                f"Signal crop: {detail}; {n_padded} sample(s) would be zero-padded. "
                "Re-prepare the corpus with a matching window, request a narrower "
                "one, or drop strict_window to allow the pad."
            )
        if not self._crop_pad_warned:
            logger.warning(
                "Signal crop: %s; %s sample(s) zero-padded on at least one chunk "
                "in %s. Every affected chunk trains/predicts on zeros for the "
                "missing samples. Pass strict_window=True (--strict-window) to "
                "raise instead.",
                detail,
                n_padded,
                self.chunk_path or "<pre-loaded chunks>",
            )
            self._crop_pad_warned = True

    # -- array preparers: the block twins of _prepare_signal/_prepare_features

    @staticmethod
    def _encode_sequences_block(flat: np.ndarray) -> torch.Tensor:
        """One-hot a block of equal-length sequences at once.

        ``flat`` is the ``(rows, kmer_len)`` uint8 view of the bytes column.
        Same output as stacking :meth:`_encode_sequence` over the rows.
        """
        rows, width = flat.shape
        indices = _BASE_MAP[flat]
        encoded = np.zeros((rows, 4, width), dtype=np.float32)
        valid = indices < 4
        row_idx, col_idx = np.nonzero(valid)
        encoded[row_idx, indices[valid], col_idx] = 1.0
        return torch.from_numpy(encoded)

    def _store_signal(self, prepared: torch.Tensor) -> torch.Tensor:
        """Round a prepared signal (row or block) to the resident dtype.

        A no-op at the default ``float32`` -- the very same tensor comes back,
        so the default path is untouched.
        """
        if self.signal_dtype == "float32":
            return prepared
        return torch.from_numpy(prepared.numpy().astype(self._signal_store_dtype))

    def _signal_to_float32(self, signal: torch.Tensor) -> torch.Tensor:
        """Widen one stored signal row to float32 (no-op when already fp32)."""
        if signal.dtype == torch.float32:
            return signal
        return torch.from_numpy(signal.numpy().astype(np.float32))

    def _prepare_signals_block(
        self,
        signal: np.ndarray,
        signal_residual: np.ndarray | None,
        focus: np.ndarray | None,
    ) -> torch.Tensor:
        """Pad/crop a ``(rows, stored_len)`` signal block. Twin of :meth:`_prepare_signal`.

        The asymmetric crop is the only per-row part: each chunk's window
        starts at its own focus position, so it is one gather with the
        out-of-range positions zeroed — which is what the per-chunk zero-pad
        branch computes, one row at a time.
        """
        rows, stored_len = signal.shape
        if focus is not None:
            left, right = self.left_context, self.right_context
            assert left is not None and right is not None  # focus implies both
            width = left + right
            starts = focus - left
            columns = starts[:, None] + np.arange(width, dtype=np.int64)
            inside = (columns >= 0) & (columns < stored_len)
            np.clip(columns, 0, stored_len - 1, out=columns)
            gather = np.arange(rows)[:, None]
            signal = signal[gather, columns]
            signal[~inside] = 0.0
            if signal_residual is not None:
                signal_residual = signal_residual[gather, columns]
                signal_residual[~inside] = 0.0
            # Once a non-strict warning has fired, further blocks need no
            # more checking -- the corpus/window mismatch is constant for the
            # whole dataset. Under strict_window every block still has to be
            # checked, since any one of them can raise.
            if self._strict_window or not self._crop_pad_warned:
                outside = ~inside
                if outside.any():
                    pad_per_row = outside.sum(axis=1)
                    worst = int(pad_per_row.argmax())
                    self._note_crop_padding(
                        int(focus[worst]),
                        stored_len - int(focus[worst]),
                        int(pad_per_row[worst]),
                    )
        elif stored_len < self.signal_len:
            self._note_plain_pad(stored_len, self.signal_len - stored_len)
            signal = np.pad(signal, ((0, 0), (0, self.signal_len - stored_len)), mode="constant")
            if signal_residual is not None:
                signal_residual = np.pad(
                    signal_residual, ((0, 0), (0, self.signal_len - stored_len)), mode="constant"
                )
        elif stored_len > self.signal_len:
            start = self._center_crop_start(stored_len, self.signal_len)
            signal = signal[:, start : start + self.signal_len]
            if signal_residual is not None:
                signal_residual = signal_residual[:, start : start + self.signal_len]

        if signal_residual is not None:
            if self._signal_mode == "both":
                return torch.from_numpy(np.stack([signal, signal_residual], axis=1))
            elif self._signal_mode == "residual":
                return torch.from_numpy(np.ascontiguousarray(signal_residual))
        return torch.from_numpy(np.ascontiguousarray(signal))

    def _prepare_features_block(
        self,
        features: np.ndarray,
        dwell_width: int | None,
        starts: np.ndarray | None,
    ) -> torch.Tensor:
        """Slice a ``(rows, channels, width)`` feature block. Twin of :meth:`_prepare_features`.

        ``starts`` comes from :meth:`_feature_slice_starts` and is already
        known to be in range — :meth:`_block_fill_supported` checked it, and
        sends the corpus down the row path when it is not, so the documented
        ValueError still comes from the one place that raises it.
        """
        if features.dtype != np.float32:
            features = features.astype(np.float32)
        # Channel ablation (issue #358 follow-up): select/reorder the channel
        # axis before anything else touches it -- resolved once in __init__
        # against the corpus's actual stored row count, not this block's own
        # (unaffected) channel count.
        if self._feature_row_idx is not None:
            features = features[:, self._feature_row_idx, :]
        if (
            starts is not None
            and dwell_width is not None
            and dwell_width > self.kmer_len
            and not self._wide_features
        ):
            first = int(starts[0])
            if bool(np.all(starts == first)):
                features = features[:, :, first : first + self.kmer_len]
            else:
                columns = starts[:, None] + np.arange(self.kmer_len, dtype=np.int64)
                features = np.take_along_axis(features, columns[:, None, :], axis=2)
        return torch.from_numpy(np.ascontiguousarray(features))

    def _load_from_path(self, chunk_path: Path, *, signal_mode: str, seq_encoding: str) -> None:
        """Load chunk metadata from an npz, deferring the arrays a stream can supply.

        Sets ``self.chunks`` and, when the corpus is row-streamable,
        ``self._array_stream`` (plus the CSR base-to-signal maps when the run
        needs them). Falls back to loading everything eagerly for corpora
        written before the flat array format.
        """
        self._npz_members = npz_member_names(chunk_path)
        stream = _ArrayStream.build(
            chunk_path,
            needs_features=self._needs_features,
            wants_residual=signal_mode in ("both", "residual"),
        )
        if stream is None:
            logger.debug("%s is not row-streamable; loading arrays eagerly", chunk_path)
            self.chunks = load_chunks(chunk_path)
            return

        # Metadata goes into columns rather than a dict per chunk: the stream
        # supplies signal/residual/features, the dwell width comes from the
        # member header, and the base-to-signal maps are expanded from CSR only
        # when signal_kmer needs them, so no per-chunk array is read at all.
        skip = () if seq_encoding == "signal_kmer" else ("sequence_with_kmer_context",)
        table = ChunkTable.from_npz(chunk_path, skip=skip)

        keep = table.require_values("label_int") >= 0
        if self._min_label_quality is not None:
            scores = table.values("label_quality")
            rows = np.nonzero(keep)[0]
            gate = gate_mask(None if scores is None else scores[rows], self._min_label_quality)
            logger.info(
                f"--min-label-quality {self._min_label_quality}: kept {int(gate.sum())} of "
                f"{len(gate)} chunks"
            )
            keep = keep.copy()
            keep[rows[~gate]] = False
        stream.keep = keep
        self._array_stream = stream
        self.chunks = table if keep.all() else table.select(keep)
        if seq_encoding == "signal_kmer":
            self._s2s_csr = load_seq_to_sig_csr(chunk_path)
            self._s2s_rows = np.nonzero(keep)[0]

    def _stored_feature_row_count(self) -> int | None:
        """The corpus's actual ``features`` channel count, or ``None`` if unknown.

        Channel ablation (issue #358 follow-up) needs this to reconcile a
        recorded ``feature_channels`` list against what's actually in the
        npz (see :func:`~leech.constants.resolve_stored_feature_channels`).
        The row-streamed path (``self._array_stream``, always paired with a
        ``ChunkTable``) knows it from the flat member's header without
        reading any data; the pre-loaded/eager path (a plain list of chunk
        dicts, from ``load_chunks`` or the ``chunks=`` constructor arg) reads
        it off the first chunk that actually has a ``features`` array --
        every chunk in a corpus has the same channel count, only the width
        (per-base column count) can vary.
        """
        if self._array_stream is not None:
            shape = self._array_stream.row_shapes.get("features")
            return shape[0] if shape else None
        for chunk in self.chunks:
            if isinstance(chunk, dict):
                feat = chunk.get("features")
                if feat is not None:
                    return int(feat.shape[0])
        return None

    def _crop_starts(self, values: np.ndarray, offsets: np.ndarray) -> np.ndarray:
        """Per-chunk focus signal position for the streamed base-to-signal maps.

        Mirrors the per-chunk rule: the stored ``focus_signal_pos`` when the
        corpus has one, else half the map's last value (old symmetric data).
        """
        rows = self._s2s_rows
        assert rows is not None
        # A column is all-or-nothing: either every chunk carries a focus
        # position or none does, so reading it whole answers both questions
        # without a row view per chunk (150 ms per 200k chunks for the loop).
        if isinstance(self.chunks, ChunkTable):
            column = self.chunks.values("focus_signal_pos")
            if column is not None:
                return column.astype(np.int64)
            focus = np.zeros(len(rows), dtype=np.int64)
            missing: list[int] = list(range(len(rows)))
        else:
            focus = np.zeros(len(rows), dtype=np.int64)
            missing = []
            for i, chunk in enumerate(self.chunks):
                stored = chunk.get("focus_signal_pos")
                if stored is None:
                    missing.append(i)
                else:
                    focus[i] = stored
        if missing:
            idx = np.asarray(missing)
            starts = offsets[rows[idx]]
            ends = offsets[rows[idx] + 1]
            if np.any(ends <= starts):
                raise ValueError(
                    "Chunk without focus_signal_pos has an empty seq_to_sig_map; "
                    "cannot place the asymmetric crop"
                )
            focus[idx] = values[ends - 1].astype(np.int64) // 2
        return focus

    def _prepare_signal(
        self,
        signal: np.ndarray,
        signal_residual: np.ndarray | None = None,
        focus_signal_pos: int | None = None,
    ) -> torch.Tensor:
        """Pad/crop signal (and optional residual) to target length. Called once during __init__."""
        if self.left_context is not None and self.right_context is not None:
            # Use stored focus position when available (asymmetric prepare);
            # fall back to center for old symmetric data.
            focus_pos = focus_signal_pos if focus_signal_pos is not None else len(signal) // 2
            start = focus_pos - self.left_context
            end = focus_pos + self.right_context
            if start < 0 or end > len(signal):
                cropped = np.zeros(self.signal_len, dtype=np.float32)
                src_start, src_end = max(0, start), min(len(signal), end)
                dst_start = max(0, -start)
                cropped[dst_start : dst_start + (src_end - src_start)] = signal[src_start:src_end]
                self._note_crop_padding(
                    focus_pos,
                    len(signal) - focus_pos,
                    self.signal_len - (src_end - src_start),
                )
                signal = cropped
                if signal_residual is not None:
                    cropped_r = np.zeros(self.signal_len, dtype=np.float32)
                    cropped_r[dst_start : dst_start + (src_end - src_start)] = signal_residual[
                        src_start:src_end
                    ]
                    signal_residual = cropped_r
            else:
                signal = signal[start:end]
                if signal_residual is not None:
                    signal_residual = signal_residual[start:end]
        elif len(signal) < self.signal_len:
            self._note_plain_pad(len(signal), self.signal_len - len(signal))
            signal = np.pad(signal, (0, self.signal_len - len(signal)), mode="constant")
            if signal_residual is not None:
                signal_residual = np.pad(
                    signal_residual, (0, self.signal_len - len(signal_residual)), mode="constant"
                )
        elif len(signal) > self.signal_len:
            start = self._center_crop_start(len(signal), self.signal_len)
            signal = signal[start : start + self.signal_len]
            if signal_residual is not None:
                signal_residual = signal_residual[start : start + self.signal_len]

        if signal_residual is not None:
            if self._signal_mode == "both":
                stacked = np.stack([signal, signal_residual], axis=0)
                return torch.from_numpy(np.ascontiguousarray(stacked))
            elif self._signal_mode == "residual":
                return torch.from_numpy(np.ascontiguousarray(signal_residual))
        return torch.from_numpy(np.ascontiguousarray(signal))

    def _load_dwell_templates(self, table_path: Path) -> None:
        """Instance wrapper: load templates via the module-level helper.

        Also guards the position/motif_offset pairing the table assumes
        (issue #364) whenever the caller passed its own ``motif_offset``, and
        records the table's own range/header for provenance (issue #367).
        """
        dt = load_dwell_template_table(table_path)
        self._dwell_templates = dt.template
        self._template_min_pos = dt.min_pos
        self._template_max_pos = dt.max_pos
        self._template_aa_order = dt.aa_order
        self._dwell_template_table_path = table_path
        self.dwell_template_motif_offset = dt.motif_offset
        self.dwell_template_motif = dt.motif
        self.dwell_template_header = dt.header
        self.dwell_template_positions = (dt.min_pos, dt.max_pos)
        if self.motif_offset is not None:
            check_dwell_template_motif_offset(
                table_path, dt.motif_offset, dt.motif, self.motif_offset
            )

    def _append_template_channels(self, features: np.ndarray, chunk: dict) -> np.ndarray:
        """Instance wrapper: delegate to the module-level helper.

        The label-independent nature of ``append_dwell_template_channels`` means
        it works at inference time too — it computes ``dwell /
        expected_dwell[AA_i, pos]`` for all 20 AAs without ever looking at the
        ground-truth label.
        """
        if self._dwell_templates is None:
            return features
        feat_start = int(chunk.get("feature_start", 0))
        # Resolved in __init__ whenever a template is configured.
        assert self._dwell_template_row is not None
        return append_dwell_template_channels(
            features,
            feat_start=feat_start,
            dwell_templates=self._dwell_templates,
            template_min_pos=self._template_min_pos,
            dwell_row=self._dwell_template_row,
        )

    def _prepare_features(
        self, features: np.ndarray, dwell_width: int, chunk: dict
    ) -> torch.Tensor:
        """Apply dwell_offset slicing and tensorize features. Called once during __init__.

        Args:
            features: The chunk's feature array, ``(num_features, feat_width)``.
            dwell_width: ``len(chunk["dwell"])``. Only its width matters here,
                so the streaming path takes it from the member header rather
                than reading the dwells at all.
            chunk: The chunk dict, for the feature-window metadata.
        """
        if features.dtype != np.float32:
            features = features.astype(np.float32)

        # Channel ablation (issue #358 follow-up): select/reorder the channel
        # axis before anything else touches it, including the dwell-template
        # append below -- those 20 rows are a separate mechanism (opt-in via
        # --dwell-template-table) layered on top of the corpus's own recorded
        # channels, not part of the selection.
        if self._feature_row_idx is not None:
            features = features[self._feature_row_idx, :]

        # Append 20 dwell template ratio channels before slicing
        features = self._append_template_channels(features, chunk)

        kmer_context = self.kmer_len // 2

        if self._wide_features:
            pass  # full-width features
        elif dwell_width > self.kmer_len:
            # Determine feature_start (signed offset from focus). New chunks
            # have it directly; old chunks need conversion -- the shared
            # fallback chain (issue #269) covers both.
            feat_start, _ = feature_window_from_metadata(chunk, kmer_context)
            if feat_start is None:
                feat_start = -(dwell_width - 1) // 2  # symmetric fallback
            # kmer-aligned start within the feature array
            # Feature array starts at focus + feat_start, kmer starts at focus - kmer_context
            kmer_start = (-kmer_context) - feat_start
            start = kmer_start + self.dwell_offset
            if start < 0 or start + self.kmer_len > features.shape[1]:
                raise ValueError(
                    f"dwell_offset ({self.dwell_offset}) with feature_start={feat_start} "
                    f"exceeds feature width ({features.shape[1]})"
                )
            if features.size > 0:
                features = features[:, start : start + self.kmer_len]

        if features.size > 0:
            return torch.from_numpy(np.ascontiguousarray(features))
        else:
            return torch.zeros(1, self.kmer_len, dtype=torch.float32)

    def _apply_augmentation(self, signal: torch.Tensor) -> torch.Tensor:
        """Apply signal augmentation (jitter and/or scaling).

        Both jitter_std and scale_range can be either scalar (uniform across
        channels) or dict for per-channel control::

            {"signal": 0.02, "signal_residual": 0.001}

        Per-channel dicts only apply to 2-channel (dim=2) input; for 1-channel
        input the scalar path is used regardless.
        """
        jitter_std = (self.augmentation or {}).get("jitter_std", 0.0)
        if jitter_std:
            if isinstance(jitter_std, dict) and signal.dim() == 2:
                noise = torch.zeros_like(signal)
                if jitter_std.get("signal", 0.0) > 0:
                    noise[0] = torch.randn(signal.shape[1]) * jitter_std["signal"]
                if jitter_std.get("signal_residual", 0.0) > 0:
                    noise[1] = torch.randn(signal.shape[1]) * jitter_std["signal_residual"]
                signal = signal + noise
            elif isinstance(jitter_std, (int, float)) and jitter_std > 0:
                signal = signal + torch.randn_like(signal) * jitter_std

        scale_range = (self.augmentation or {}).get("scale_range", (1.0, 1.0))
        if scale_range and scale_range != (1.0, 1.0):
            if isinstance(scale_range, dict) and signal.dim() == 2:
                for ch_idx, ch_name in enumerate(["signal", "signal_residual"]):
                    ch_range = scale_range.get(ch_name, (1.0, 1.0))
                    if ch_range != (1.0, 1.0):
                        s = torch.empty(1).uniform_(ch_range[0], ch_range[1]).item()
                        signal[ch_idx] = signal[ch_idx] * s
            else:
                scale = torch.empty(1).uniform_(scale_range[0], scale_range[1]).item()
                signal = signal * scale
        return signal

    def _apply_shift(
        self,
        signal: torch.Tensor,
        features: torch.Tensor,
        sequence: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply cross-layer shift (simulates motif anchor offset).

        Shifts all branches consistently. The shift is drawn as a continuous
        float in [-shift_max_bases, +shift_max_bases], allowing sub-base
        resolution. Signal is shifted in sample space; features and sequence
        are shifted by the nearest integer base.
        """
        base_shift = torch.empty(1).uniform_(-self._shift_max_bases, self._shift_max_bases).item()
        if abs(base_shift) < 1e-6:
            return signal, features, sequence

        # Shift signal (sample-level, fractional)
        sample_shift = int(round(base_shift * self._samples_per_base))
        if sample_shift != 0 and signal.numel() > 0:
            signal = torch.roll(signal, shifts=sample_shift, dims=-1)
            if sample_shift > 0:
                signal[..., :sample_shift] = 0.0
            else:
                signal[..., sample_shift:] = 0.0

        # Integer base shift for features and sequence
        int_base_shift = int(round(base_shift))
        if int_base_shift != 0:
            # Shift features (base-level)
            if features.numel() > 0 and features.shape[-1] > 0:
                features = torch.roll(features, shifts=int_base_shift, dims=-1)
                if int_base_shift > 0:
                    features[..., :int_base_shift] = 0.0
                else:
                    features[..., int_base_shift:] = 0.0

            # Shift sequence (base-level)
            if sequence.numel() > 0 and sequence.shape[-1] > 0:
                sequence = torch.roll(sequence, shifts=int_base_shift, dims=-1)
                if int_base_shift > 0:
                    sequence[..., :int_base_shift] = 0.0
                else:
                    sequence[..., int_base_shift:] = 0.0

        return signal, features, sequence

    def _apply_time_mask(
        self,
        signal: torch.Tensor,
        features: torch.Tensor,
        sequence: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply time masking: zero contiguous blocks across all branches.

        Mask widths are in base units. Signal is masked at the corresponding
        sample-level range using the approximate samples_per_base ratio.
        """
        kmer_len = sequence.shape[-1] if sequence.numel() > 0 else self.kmer_len

        for _ in range(self._time_mask_count):
            width = torch.randint(1, self._time_mask_bases + 1, (1,)).item()
            start = torch.randint(0, max(1, kmer_len - width + 1), (1,)).item()  # ty: ignore[no-matching-overload]  # torch.randint stub lacks the (low, high, size) overload
            end = min(start + width, kmer_len)

            # Mask features (base-level)
            if features.numel() > 0 and features.shape[-1] > 0:
                features[..., start:end] = 0.0

            # Mask sequence (base-level)
            if sequence.numel() > 0 and sequence.shape[-1] > 0:
                sequence[..., start:end] = 0.0

            # Mask signal (sample-level)
            if signal.numel() > 0:
                sig_start = int(round(start * self._samples_per_base))
                sig_end = int(round(end * self._samples_per_base))
                sig_end = min(sig_end, signal.shape[-1])
                signal[..., sig_start:sig_end] = 0.0

        return signal, features, sequence

    def _apply_feature_noise(self, features: torch.Tensor) -> torch.Tensor:
        """Apply per-channel Gaussian noise scaled by empirical channel std."""
        if self._feature_stds is not None:
            noise = torch.randn_like(features) * self._feature_stds * self._feature_noise_scale
            features = features + noise
        return features

    @staticmethod
    def _encode_sequence(sequence: str | bytes) -> torch.Tensor:
        """Vectorized one-hot encoding of a DNA sequence.

        Uses a pre-built ASCII lookup table instead of a Python for-loop.

        Args:
            sequence: DNA sequence (A, C, G, T, N), str or ASCII bytes. The
                columnar metadata store holds sequences as bytes, and the
                lookup wants bytes, so accept them and skip the round trip.

        Returns:
            One-hot encoded tensor of shape (4, len(sequence))
        """
        raw = sequence if isinstance(sequence, bytes) else sequence.encode()
        indices = _BASE_MAP[np.frombuffer(raw, dtype=np.uint8)]
        encoded = np.zeros((4, len(raw)), dtype=np.float32)
        valid = indices < 4
        encoded[indices[valid], np.where(valid)[0]] = 1.0
        return torch.from_numpy(encoded)

    @staticmethod
    def _encode_signal_kmer(
        chunk: dict,
        signal_len: int,
        kmer_context: tuple[int, int],
        left_context: int | None = None,
        right_context: int | None = None,
    ) -> torch.Tensor:
        """Encode chunk using signal-level kmer encoding.

        Args:
            chunk: Chunk dict with seq_to_sig_map and sequence_with_kmer_context
            signal_len: Target signal length (pad/truncate)
            kmer_context: (kmer_before, kmer_after) for encoding
            left_context: Left signal context for asymmetric crop adjustment
            right_context: Right signal context for asymmetric crop adjustment

        Returns:
            Encoded tensor of shape (4 * kmer_len, signal_len)
        """
        seq_ctx = chunk["sequence_with_kmer_context"]
        seq_to_sig = chunk["seq_to_sig_map"].copy()

        # Adjust seq_to_sig_map when signal will be asymmetrically cropped.
        # Stored chunks have coordinates in [0, stored_signal_len] but after
        # _prepare_signal crops to [focus - left_context, focus + right_context],
        # the signal_kmer encoder needs coordinates relative to the cropped window.
        if left_context is not None and right_context is not None:
            # Use stored focus position when available (asymmetric prepare);
            # fall back to center for old symmetric data.
            stored_focus = chunk.get("focus_signal_pos")
            focus_pos = stored_focus if stored_focus is not None else seq_to_sig[-1] // 2
            crop_start = focus_pos - left_context
            seq_to_sig = seq_to_sig - crop_start
            seq_to_sig = np.clip(seq_to_sig, 0, signal_len)

        seq_ints = sequence_to_int(seq_ctx)
        enc = encode_signal_kmer(seq_ints, seq_to_sig, signal_len, kmer_context)
        return torch.from_numpy(enc)

    def __len__(self) -> int:
        """Return number of chunks."""
        return len(self.chunks)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """
        Get a single training example.

        Returns:
            Dictionary with:
            - signal: (signal_len,) tensor
            - sequence: (4, kmer_len) one-hot encoded tensor
            - features: (num_features, kmer_len) tensor (if model requires features)
            - label: (1,) tensor
        """
        # Pre-computed signal lookup (padded/cropped once in __init__).
        # Tensor path is the fork-safe fast path; list path is a fallback when
        # per-chunk shapes were inconsistent and torch.stack failed in __init__.
        if self._signals_tensor is not None:
            signal_tensor = self._signals_tensor[index]
        else:
            signal_tensor = self._signals[index]
        signal_tensor = self._signal_to_float32(signal_tensor)

        if self._effective_seq_encoding == "signal_kmer":
            # Compute one-hot kmer encoding on the fly from the compact
            # inputs. The encoded output is (4*kmer_len, signal_len) float32
            # — ~77 KB per chunk. Materializing 789K of these for a 20-class
            # run is ~60 GB; we keep memory bounded by deferring.
            if self._seq_ints_tensor is not None:
                seq_ints = self._seq_ints_tensor[index].numpy()
                seq_to_sig = self._seq_to_sig_tensor[index].numpy()  # ty: ignore[not-subscriptable]  # tensor is allocated before this branch is reachable
            else:
                seq_ints = self._seq_ints[index]
                seq_to_sig = self._seq_to_sig[index]
            enc = encode_signal_kmer(
                seq_ints, seq_to_sig, self.signal_len, self.signal_kmer_context
            )
            sequence_tensor = torch.from_numpy(enc)
        elif self._encoded_seqs_tensor is not None:
            sequence_tensor = self._encoded_seqs_tensor[index]
        else:
            sequence_tensor = self._encoded_seqs[index]

        if self._needs_features:
            if self._features_tensor is not None:
                features_tensor = self._features_tensor[index]
            else:
                features_tensor = self._features[index]
        else:
            features_tensor = torch.empty(0)

        # Augmentation pipeline (training only — augmentation dict is None for val/test)
        needs_cross_layer = self._shift_max_bases > 0 or self._time_mask_bases > 0
        needs_any_aug = (
            self.augmentation is not None or needs_cross_layer or self._feature_noise_scale > 0
        )

        if needs_any_aug:
            # Clone to avoid mutating stored tensors
            signal_tensor = signal_tensor.clone()
            if needs_cross_layer or self._feature_noise_scale > 0:
                if self._needs_features:
                    features_tensor = features_tensor.clone()
                sequence_tensor = sequence_tensor.clone()

            # 1. Cross-layer shift
            if self._shift_max_bases > 0:
                signal_tensor, features_tensor, sequence_tensor = self._apply_shift(
                    signal_tensor, features_tensor, sequence_tensor
                )

            # 2. Cross-layer time mask
            if self._time_mask_bases > 0:
                signal_tensor, features_tensor, sequence_tensor = self._apply_time_mask(
                    signal_tensor, features_tensor, sequence_tensor
                )

            # 3. Signal jitter + scale (existing y-axis augmentation)
            if self.augmentation is not None:
                signal_tensor = self._apply_augmentation(signal_tensor)

            # 4. Feature noise
            if self._feature_noise_scale > 0 and self._needs_features:
                features_tensor = self._apply_feature_noise(features_tensor)

        if self._labels_tensor is not None:
            label = self._labels_tensor[index]
        else:
            label = self._labels[index]

        result: dict[str, torch.Tensor] = {
            "signal": signal_tensor,
            "sequence": sequence_tensor,
            "label": label,
        }

        # Include features for models that require them
        if self._needs_features:
            result["features"] = features_tensor

        # Include confound label for adversarial training
        if self._has_confound:
            if self._confound_labels_tensor is not None:
                result["confound_label"] = self._confound_labels_tensor[index]
            else:
                result["confound_label"] = self._confound_labels[index]

        if self._cl_regression:
            if self._cl_targets_tensor is not None:
                result["cl_target"] = self._cl_targets_tensor[index]
            else:
                result["cl_target"] = self._cl_targets[index]

        if self._has_noise_rates:
            if self._noise_rates_tensor is not None:
                result["noise_rate"] = self._noise_rates_tensor[index]
            else:
                result["noise_rate"] = self._noise_rates[index]

        return result

    def _forces_per_sample_fetch(self) -> bool:
        """Whether an active augmentation draws one offset per sample and
        rolls by it, so ``__getitems__`` cannot gather a batch straight out
        of the contiguous tensors and falls back to the per-sample
        ``__getitem__`` path (shift, time mask).

        One definition, read both by ``__init__``'s time-stretch
        compatibility check and by ``__getitems__``'s own dispatch below, so
        a future augmentation that forces the same fallback is covered by
        both automatically instead of needing to be added to two
        independently-maintained conditions.
        """
        return self._shift_max_bases > 0 or self._time_mask_bases > 0

    def __getitems__(self, indices: Sequence[int]) -> dict[str, torch.Tensor] | list[dict]:
        """Fetch a whole batch at once, already collated.

        ``DataLoader``'s fetcher calls this instead of ``__getitem__`` once per
        index when a dataset defines it (torch >= 2.0), and hands whatever it
        returns to ``collate_fn`` — which passes an already-collated batch
        through untouched. Everything the per-sample path does is a gather out
        of a contiguous tensor, and one gather of B rows is far cheaper than B
        gathers plus a ``torch.stack`` per field: measured on a 200k-chunk
        corpus at batch 256, 925,425 chunks/s against 101,042 — 9.2x.

        Falls back to the per-sample path — returning a list for ``collate_fn``
        to stack — whenever a field is held as a list of per-chunk tensors, or
        when cross-layer shift/masking is on, since those draw one offset per
        sample and roll by it.
        """
        if not self._batched_fetch or self._forces_per_sample_fetch():
            return [self[int(i)] for i in indices]

        rows = np.asarray(indices, dtype=np.int64)
        # A gather copies, so nothing below aliases the stored tensors and
        # augmentation needs no clone.
        # Cast to fp32 right here, before time-stretch / augmentation read it:
        # a resident fp16 tensor (#448) must never reach arithmetic as fp16.
        signal = _gather_rows(self._signals_tensor, rows, np.dtype(np.float32))  # ty: ignore[invalid-argument-type]  # Optional/union narrowed by earlier validation, not visible to ty

        seq_to_sig = (
            self._seq_to_sig_tensor.numpy()[rows] if self._seq_to_sig_tensor is not None else None
        )
        features = (
            _gather_rows(self._features_tensor, rows) if self._needs_features else torch.empty(0)  # ty: ignore[invalid-argument-type]  # Optional/union narrowed by earlier validation, not visible to ty
        )

        # 1. Time-stretch (geometric): resamples signal, rescales the
        # base-to-signal map, and scales dwell-derived feature channels
        # together, before anything downstream reads a signal position out of
        # the map or an amplitude out of the signal/features.
        if self._time_stretch_range != (1.0, 1.0):
            signal, seq_to_sig, features = self._apply_time_stretch(
                signal, seq_to_sig, features, rows
            )

        if self._effective_seq_encoding == "signal_kmer":
            # One rayon-parallel Rust call for the whole batch (issue #260),
            # replacing a Python loop that called the single-row binding once
            # per chunk — the structural reason the loader measured
            # input-bound. Row i of the output is bit-identical to calling
            # `encode_signal_kmer` on row i alone (`tests/test_signal_kmer.py`).
            assert self._seq_ints_tensor is not None  # set by _seq_ints_from_column
            seq_ints = self._seq_ints_tensor.numpy()[rows]
            sequence = torch.from_numpy(
                encode_signal_kmer_batch(
                    seq_ints,
                    seq_to_sig,  # ty: ignore[invalid-argument-type]  # Optional narrowed by earlier validation
                    self.signal_len,
                    self.signal_kmer_context,
                )
            )
        else:
            sequence = _gather_rows(self._encoded_seqs_tensor, rows)  # ty: ignore[invalid-argument-type]  # Optional/union narrowed by earlier validation, not visible to ty

        # 2. Signal jitter + scale (amplitude).
        if self.augmentation is not None:
            signal = self._apply_augmentation_batch(signal)
        # 3. Feature noise (amplitude).
        if self._feature_noise_scale > 0 and self._needs_features:
            features = self._apply_feature_noise(features)

        result: dict[str, torch.Tensor] = {
            "signal": signal,
            "sequence": sequence,
            "label": _gather_rows(self._labels_tensor, rows),  # ty: ignore[invalid-argument-type]  # Optional/union narrowed by earlier validation, not visible to ty
        }
        if self._needs_features:
            result["features"] = features
        if self._has_confound:
            result["confound_label"] = _gather_rows(self._confound_labels_tensor, rows)  # ty: ignore[invalid-argument-type]  # Optional/union narrowed by earlier validation, not visible to ty
        if self._cl_regression:
            result["cl_target"] = _gather_rows(self._cl_targets_tensor, rows)  # ty: ignore[invalid-argument-type]  # Optional/union narrowed by earlier validation, not visible to ty
        if self._has_noise_rates:
            result["noise_rate"] = _gather_rows(self._noise_rates_tensor, rows)  # ty: ignore[invalid-argument-type]  # Optional/union narrowed by earlier validation, not visible to ty
        return result

    def _apply_time_stretch(
        self,
        signal: torch.Tensor,
        seq_to_sig: np.ndarray | None,
        features: torch.Tensor,
        rows: np.ndarray,
    ) -> tuple[torch.Tensor, np.ndarray | None, torch.Tensor]:
        """Batched time-stretch: one ``(B,)`` factor draw applied consistently
        to the signal, the CSR base-to-signal map, and the dwell feature
        channels, anchored at each chunk's own focus position.

        ``rows`` are the corpus row indices for this batch (as passed to
        ``__getitems__``), used to gather each chunk's own focus index from
        ``self._focus_idx_tensor`` -- see :meth:`_time_stretch_focus_for_chunk`
        for why this cannot be a single dataset-wide constant: it is
        ``left_context`` only when an asymmetric crop is actually applied at
        train time, and a plain ``leech model train`` run never sets that, so
        a corpus prepared with an asymmetric ``--signal-context`` reaches here
        with its true, per-chunk (but typically corpus-uniform)
        ``focus_signal_pos`` instead of ``signal_len // 2``.

        Per-channel rule for the ``dwell``/``dwell_log``/``dwell_mean`` rows --
        looked up by NAME in the corpus's recorded feature-channel list
        (``self._dwell_idx``/``self._dwell_log_idx``/``self._dwell_mean_idx``,
        resolved once in ``__init__``; issue #358 -- keyed by position before
        this, which broke the moment a corpus's channel list was anything but
        the historical default):

        - ``dwell`` and ``dwell_mean`` scale *with* the factor: a slower
          (stretched) translocation makes every dwell longer in proportion.
        - ``dwell_log`` shifts by ``log(factor)``, since
          ``log(dwell * factor) == log(dwell) + log(factor)``.
        - ``dwell_ratio`` (``dwell / dwell_mean``) is left unchanged -- both
          its numerator and denominator scale by the same factor, so the
          ratio is invariant by construction. ``dwell_rel`` (``dwell`` over
          the read's median dwell, issue #396) is invariant for the same
          reason and is deliberately NOT rescaled here.
        - ``dwell_std`` is left unchanged -- it is not recomputed from a
          resampled window here, only the raw/mean/log channels are rescaled.

        Level (signal-statistic) channels and everything else (e.g. k-mer
        residual features, dwell-template channels) are untouched: they
        describe pA values or ratios, not elapsed time. A corpus whose
        recorded list is missing one of the three names (a custom
        ``--feature-channels`` run that dropped it) leaves the feature tensor
        alone entirely rather than guessing at what its columns mean.

        ``seq_to_sig`` may be ``None`` (base_onehot encoding never reads it).
        """
        batch = signal.shape[0]
        lo, hi = self._time_stretch_range
        factors = torch.empty(batch).uniform_(lo, hi)
        factors_np = factors.numpy()
        assert self._focus_idx_tensor is not None  # guaranteed by _batched_fetch's own check
        focus_idx_np = self._focus_idx_tensor.numpy()[rows].reshape(batch, 1)

        signal_np = signal.numpy()
        if signal_np.ndim == 3:
            b, c, length = signal_np.shape
            flat = signal_np.reshape(b * c, length)
            warped = _time_stretch_signal_rows(
                flat, np.repeat(factors_np, c), np.repeat(focus_idx_np, c).reshape(b * c, 1)
            )
            signal = torch.from_numpy(np.ascontiguousarray(warped.reshape(b, c, length)))
        else:
            warped = _time_stretch_signal_rows(signal_np, factors_np, focus_idx_np)
            signal = torch.from_numpy(np.ascontiguousarray(warped))

        if seq_to_sig is not None:
            seq_to_sig = _time_stretch_seq_to_sig_rows(
                seq_to_sig, factors_np, focus_idx_np, self.signal_len
            )

        if (
            self._needs_features
            and self._dwell_idx is not None
            and self._dwell_log_idx is not None
            and self._dwell_mean_idx is not None
            and features.shape[1] > max(self._dwell_idx, self._dwell_log_idx, self._dwell_mean_idx)
        ):
            scale = factors.view(batch, 1)
            features[:, self._dwell_idx, :] *= scale
            features[:, self._dwell_mean_idx, :] *= scale
            features[:, self._dwell_log_idx, :] += torch.log(factors).view(batch, 1)

        return signal, seq_to_sig, features

    def _apply_augmentation_batch(self, signal: torch.Tensor) -> torch.Tensor:
        """:meth:`_apply_augmentation` over a leading batch dimension.

        One draw per *sample*, not one per batch: the jitter is elementwise
        anyway, and the scale is drawn as a ``(B, 1, ...)`` tensor so each row
        gets its own factor exactly as the per-sample path does.
        """
        batch = signal.shape[0]
        # Per-channel dicts describe a 2-channel sample, which is dim 3 here.
        channelwise = signal.dim() == 3

        jitter_std = (self.augmentation or {}).get("jitter_std", 0.0)
        if jitter_std:
            if isinstance(jitter_std, dict) and channelwise:
                noise = torch.zeros_like(signal)
                for ch_idx, ch_name in enumerate(["signal", "signal_residual"]):
                    if jitter_std.get(ch_name, 0.0) > 0:
                        noise[:, ch_idx] = (
                            torch.randn(batch, signal.shape[-1]) * jitter_std[ch_name]
                        )
                signal = signal + noise
            elif isinstance(jitter_std, (int, float)) and jitter_std > 0:
                signal = signal + torch.randn_like(signal) * jitter_std

        scale_range = (self.augmentation or {}).get("scale_range", (1.0, 1.0))
        if scale_range and scale_range != (1.0, 1.0):
            if isinstance(scale_range, dict) and channelwise:
                for ch_idx, ch_name in enumerate(["signal", "signal_residual"]):
                    ch_range = scale_range.get(ch_name, (1.0, 1.0))
                    if ch_range != (1.0, 1.0):
                        scale = torch.empty(batch, 1).uniform_(ch_range[0], ch_range[1])
                        signal[:, ch_idx] = signal[:, ch_idx] * scale
            else:
                shape = (batch, *([1] * (signal.dim() - 1)))
                scale = torch.empty(shape).uniform_(scale_range[0], scale_range[1])
                signal = signal * scale
        return signal


def collate_fn(
    batch: list[dict[str, torch.Tensor]] | dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """
    Collate function for DataLoader.

    Args:
        batch: List of samples from ``__getitem__``, or the already-collated
            batch ``LeechDataset.__getitems__`` returns.

    Returns:
        Batched tensors
    """
    if isinstance(batch, dict):
        # __getitems__ gathered the batch out of the contiguous tensors in one
        # go; there is nothing left to stack.
        return batch

    # Stack all tensors
    signals = torch.stack([item["signal"] for item in batch])
    sequences = torch.stack([item["sequence"] for item in batch])
    labels = torch.stack([item["label"] for item in batch])

    result = {
        "signal": signals,
        "sequence": sequences,
        "label": labels,
    }

    # Add features if present
    if "features" in batch[0]:
        features = torch.stack([item["features"] for item in batch])
        result["features"] = features

    # Add confound labels if present (adversarial training)
    if "confound_label" in batch[0]:
        result["confound_label"] = torch.stack([item["confound_label"] for item in batch])

    # Add CL regression targets if present
    if "cl_target" in batch[0]:
        result["cl_target"] = torch.stack([item["cl_target"] for item in batch])

    # Add per-sample label-noise flip rates if present (noise_corrected_bce)
    if "noise_rate" in batch[0]:
        result["noise_rate"] = torch.stack([item["noise_rate"] for item in batch])

    return result


def _usable_cpus() -> int:
    """CPUs this process is allowed to run on, not CPUs the machine has."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not Linux
        return os.cpu_count() or 1


def resolve_dataloader_workers(num_workers: int, device: str, local_world_size: int = 1) -> int:
    """Resolve how many DataLoader workers to actually use.

    ``num_workers=0`` means AUTO here, not "no workers": on CUDA it becomes
    ``AUTO_DATALOADER_WORKERS``, on CPU it stays 0. Feeding a GPU from the main
    process serializes collate, host-to-device copy and forward pass onto one
    core, which is how ``eval test`` sat at 8% GPU on an A5000 (issue #205).
    On CPU the workers would compete with the compute for the same cores, and
    ``__getitem__`` is trivially fast against pre-tensorized data, so they only
    add overhead.

    The daemon check is not an optimization: daemonic processes (a
    ``multiprocessing.Pool`` worker, as in grid search) cannot spawn children,
    so a DataLoader with workers raises there. Every caller that builds a
    loader goes through this function, so that guard lives in one place.

    The auto count is capped by the CPUs this process may actually run on --
    ``sched_getaffinity``, which respects the Slurm cpuset -- because a GPU job
    allocated 2 cores would otherwise fork 8 workers onto them and thrash. An
    explicit request is honoured as given; only "auto" is capped.

    ``local_world_size`` divides that cap. Under ``--gpus N`` every rank sees
    the *whole* allocation through ``sched_getaffinity`` -- the cpuset is the
    job's, not the rank's -- so each of them would claim the full worker count
    and the node would carry N times as many as the cap intends.
    """
    import multiprocessing

    is_daemon = multiprocessing.current_process().daemon
    if is_daemon:
        effective = 0
    elif num_workers > 0:
        effective = num_workers
    elif device == "cpu":
        effective = 0
    else:
        per_rank_cpus = max(1, (_usable_cpus() - 1) // max(1, local_world_size))
        effective = min(AUTO_DATALOADER_WORKERS, per_rank_cpus)

    logger.info(
        f"DataLoader workers: {effective} "
        f"(requested={num_workers}, daemon={is_daemon}, device={device}, "
        f"local_world_size={local_world_size})"
    )
    return effective


def resolve_val_dataloader_workers(
    val_dataset, num_workers: int, device: str, local_world_size: int = 1
) -> int:
    """Workers for the VALIDATION loader.

    Same rule as [`resolve_dataloader_workers`], with one exception: a dataset
    that fell back to per-chunk lists gets 0.

    Validation used to be hardcoded to 0 on the grounds that its `__getitem__`
    is trivially fast. That does not follow -- collate, pin, host-to-device and
    the forward pass still serialize onto one core, which cost ~5 minutes of
    near-idle GPU at every epoch boundary on a 1.18M-chunk val set (issue #207,
    the same failure as #205 for `eval test`).

    The memory half of the old rationale is real but narrow. `LeechDataset`
    stacks per-chunk tensors into contiguous buffers precisely so a fork
    COW-shares them; only the `_try_stack` list fallback makes each worker
    fault N PyObject headers into private copies and multiply peak RSS. So the
    exception is scoped to exactly that case rather than applied to every run.
    """
    workers = resolve_dataloader_workers(num_workers, device, local_world_size)
    if workers and getattr(val_dataset, "_signals_tensor", None) is None:
        logger.info(
            "Validation dataset is not contiguously stacked; using 0 DataLoader "
            "workers to avoid multiplying peak RSS across forks"
        )
        return 0
    return workers


class SignalDataset(Dataset):
    """Minimal signal-only dataset for ``SignalCNN``.

    Yields the leech batch contract (``signal``, a dummy ``sequence``, ``label``)
    so ``collate_fn`` and ``Trainer`` work unchanged for signal-only
    classification (e.g. barcode demux from the adapter signal). ``X`` is
    ``(N, L)`` or ``(N, 1, L)``; ``y`` is integer class labels.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 2:
            X = X[:, None, :]
        self.X = torch.from_numpy(X)
        self.y = torch.as_tensor(np.asarray(y), dtype=torch.long)
        # SignalCNN ignores sequence; a tiny placeholder keeps collate_fn happy.
        self._dummy_seq = torch.zeros(1, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"signal": self.X[index], "sequence": self._dummy_seq, "label": self.y[index]}

"""Field-by-field parity between the two ``data prepare`` backends.

Every divergence found so far was invisible to the check that caught the
previous one:

- #185 chunk **counts** differed; the check compared counts, so it caught that
  and nothing else.
- #186 the ``signal_kmer`` fields differed; counts matched, so nothing noticed
  until a full field diff was run by hand.
- #189/#190 the stored feature **window** was wrong; counts and shapes matched.
- #193 the feature **values** were wrong; counts, shapes and the stored window
  all matched.

The pattern is a hand-written check per field, extended one field at a time,
always one behind. This module inverts that: it serializes both backends
through ``save_chunks`` and compares **every array in the npz**, and fails on
any field it has not been told how to compare. Adding a field to the chunk
format without classifying it here is a test failure, not a silent gap.

Comparison is by field kind, not by name:

- integer, string and object fields must be **exactly** equal;
- float fields are compared with a tolerance, because the two backends
  genuinely accumulate differently (Python computes per-base statistics in
  float64 via numpy and casts to float32; Rust accumulates in float32). On the
  fixtures that shows up as e.g. ``dwell_ratio`` differing in 94% of elements
  at a maximum absolute difference of 1.3e-07. Requiring exact equality there
  is unfixable-red; requiring nothing is how #193 survived. The tolerance is
  tight enough that any real divergence -- all of the ones above moved values
  by 0.5% to 300% -- fails it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from conftest import (
    CAN_BAM,
    CAN_FIXTURES_AVAILABLE,
    CAN_POD5,
    FIXTURES_DIR,
    LEVELS_FILE,
    TRNA_BAM,
    TRNA_FIXTURES_AVAILABLE,
    TRNA_POD5,
    TRNA_REF,
)
from legacy_bam_helpers import collect_read_infos

from leech.chunking import save_chunks
from leech.configs import ChunkConfig, LabelConfig, MotifConfig, PrepareConfig, SignalConfig
from leech.io import get_motif_searcher, get_reference_sequences

pytestmark = pytest.mark.skipif(not TRNA_FIXTURES_AVAILABLE, reason="tRNA fixtures not available")

#: Float fields compare with a tolerance; everything else must match exactly.
#: Listed by name rather than inferred from dtype so that a field silently
#: changing dtype does not silently relax its comparison.
FLOAT_FIELDS = {
    "signals_flat",
    "signals",
    "signal_residuals_flat",
    "signal_residuals",
    "features_flat",
    "features",
}

#: Fields compared exactly. `dwells` are counts of signal samples: integral
#: even though they are stored as float32, so they get no tolerance -- an
#: off-by-one dwell is a real boundary difference, which is exactly what #193
#: turned out to be.
EXACT_FIELDS = {
    "dwells_flat",
    "dwells",
    "sequences",
    "labels",
    "labels_int",
    "read_ids",
    "base_indices",
    "feature_starts",
    "feature_ends",
    "source_groups",
    "reference_names",
    "seq_to_sig_maps",
    "seq_to_sig_values",
    "seq_to_sig_offsets",
    "sequences_with_kmer_context",
    "cl_values",
    "focus_signal_pos",
    "junction_indels",
    "junction_mappeds",
    # POD5 run identity (issue #394): strings, so exact.
    "run_ids",
    "flow_cell_ids",
    # Strand and genomic focus position (issue #514 S8), stamped by one helper.
    "strands",
    "ref_positions",
    # Label quality (issue #398) is supplied by an external table after
    # extraction, so both backends write the same all-NaN column; NaN == NaN
    # under assert_array_equal.
    "label_qualities",
}

#: Absolute/relative tolerance for float fields. Comfortably above float32
#: accumulation noise (~1e-05 worst case on the fixtures) and far below any
#: divergence this suite is meant to catch.
FLOAT_ATOL = 1e-3
FLOAT_RTOL = 1e-3


def _config(
    *,
    anchor: str = "reference",
    refine: bool = True,
    scale_iters: int = 2,
    base_justify: str = "center",
    feature_start: int | None = None,
    feature_end: int | None = None,
    signal_context: tuple[int, int] = (200, 200),
    signal_context_bases: tuple[int, int] | None = None,
    signal_len: int | None = None,
    require_query_mapping: bool = True,
    pod5_path: Path = TRNA_POD5,
    feature_channels: list[str] | None = None,
) -> PrepareConfig:
    reference_sequences = None
    motif_reference = "bam"
    if anchor == "reference":
        reference_sequences = get_reference_sequences(TRNA_BAM, TRNA_REF)
        motif_reference = "fasta"

    signal_refiner = None
    if refine:
        from leech.data import get_kmer_table
        from leech.signal_refine import SigMapRefiner

        # tRNA is direct RNA: the RNA004 table, not the DNA fixture table that
        # this used to borrow (issue #514 S0).
        signal_refiner = SigMapRefiner.from_table(get_kmer_table(), scale_iters=scale_iters)

    return PrepareConfig(
        pod5_path=pod5_path,
        signal=SignalConfig(
            reverse_signal=True,
            anchor=anchor,
            norm_method="median_mad",
            refine_signal_map=refine,
            refine_scale_iters=scale_iters,
            signal_refiner=signal_refiner,
            **({"feature_channels": feature_channels} if feature_channels is not None else {}),
        ),
        motif=MotifConfig(
            motif="CCAGGC",
            motif_offset=2,
            motif_reference=motif_reference,
            reference_sequences=reference_sequences,
            require_query_mapping=require_query_mapping,
        ),
        chunk=ChunkConfig(
            base_justify=base_justify,
            signal_context=signal_context,
            signal_context_bases=signal_context_bases,
            signal_len=signal_len,
            feature_start=feature_start,
            feature_end=feature_end,
        ),
        labeling=LabelConfig(label="Ala", label_int=1),
    )


def _run_both_backends(
    config: PrepareConfig, tmp_path, *, bam: Path = TRNA_BAM, forward_only: bool = False
) -> tuple[dict, dict]:
    """Serialize both backends' chunks and return the two npz payloads.

    Goes through ``save_chunks`` rather than comparing chunk dicts directly:
    that is the layer a corpus is actually consumed at, it is where defaults
    like ``source_groups`` and ``feature_starts`` are stamped, and it is the
    layer the production divergence reports compared.
    """
    from leech.preparation.parallel import _prepare_batch_rust, _process_read_chunk_worker

    read_infos = collect_read_infos(bam, min_mapq=0)
    if forward_only:
        read_infos = [ri for ri in read_infos if not ri.is_reverse]
    searcher = get_motif_searcher(
        mode=config.motif.motif_reference,
        reference_sequences=config.motif.reference_sequences,
        skip_indels=config.motif.skip_motif_indels,
        anchor=config.signal.anchor,
        require_query_mapping=config.motif.require_query_mapping,
    )

    py_chunks = _process_read_chunk_worker((read_infos, config))
    rs_chunks = _prepare_batch_rust(read_infos, config, searcher)
    assert py_chunks, "python backend produced no chunks"
    assert rs_chunks, "rust backend produced no chunks"

    # Both backends emit in their own order; sort by the identity of a chunk.
    key = lambda c: (str(c["read_id"]), int(c["base_idx"]))  # noqa: E731
    py_chunks.sort(key=key)
    rs_chunks.sort(key=key)

    py_path, rs_path = tmp_path / "py.npz", tmp_path / "rs.npz"
    save_chunks(py_chunks, py_path)
    save_chunks(rs_chunks, rs_path)
    with np.load(py_path, allow_pickle=True) as py, np.load(rs_path, allow_pickle=True) as rs:
        return {k: py[k] for k in py.files}, {k: rs[k] for k in rs.files}


def _assert_field_equal(name: str, a: np.ndarray, b: np.ndarray) -> None:
    assert a.shape == b.shape, f"{name}: shape {a.shape} != {b.shape}"
    if a.dtype == object:
        # Variable-length rows (legacy object members). Compare row by row so a
        # length difference names the row rather than raising from numpy.
        for i, (ra, rb) in enumerate(zip(a, b, strict=True)):
            ra, rb = np.asarray(ra), np.asarray(rb)
            assert ra.shape == rb.shape, f"{name}[{i}]: shape {ra.shape} != {rb.shape}"
            if ra.dtype.kind == "f":
                np.testing.assert_allclose(
                    ra, rb, atol=FLOAT_ATOL, rtol=FLOAT_RTOL, err_msg=f"{name}[{i}]"
                )
            else:
                np.testing.assert_array_equal(ra, rb, err_msg=f"{name}[{i}]")
        return
    if name in FLOAT_FIELDS:
        np.testing.assert_allclose(a, b, atol=FLOAT_ATOL, rtol=FLOAT_RTOL, err_msg=name)
    else:
        np.testing.assert_array_equal(a, b, err_msg=name)


def _assert_npz_parity(py: dict, rs: dict) -> None:
    assert set(py) == set(rs), (
        f"backends wrote different fields: python-only {sorted(set(py) - set(rs))}, "
        f"rust-only {sorted(set(rs) - set(py))}"
    )

    unclassified = sorted(set(py) - FLOAT_FIELDS - EXACT_FIELDS)
    assert not unclassified, (
        f"unclassified chunk fields: {unclassified}. Add each to FLOAT_FIELDS or "
        f"EXACT_FIELDS in this module -- a field nothing compares is how every "
        f"backend divergence so far stayed hidden."
    )

    for name in sorted(py):
        _assert_field_equal(name, py[name], rs[name])


@pytest.fixture(scope="module")
def _rust_available():
    pytest.importorskip("leech_core")
    from leech._rust_accel import HAS_RUST, _rs_extract_training_chunks

    if not HAS_RUST or _rs_extract_training_chunks is None:
        pytest.skip("leech_core Rust acceleration not available")


class TestBackendFieldParity:
    """Both backends must write byte-identical corpora, field for field."""

    @pytest.mark.parametrize("anchor", ["reference", "basecall"])
    @pytest.mark.parametrize("refine", [True, False])
    def test_anchor_and_refinement(self, _rust_available, tmp_path, anchor, refine):
        py, rs = _run_both_backends(_config(anchor=anchor, refine=refine), tmp_path)
        _assert_npz_parity(py, rs)

    @pytest.mark.parametrize("base_justify", ["center", "start", "end"])
    def test_base_justify(self, _rust_available, tmp_path, base_justify):
        py, rs = _run_both_backends(_config(base_justify=base_justify), tmp_path)
        _assert_npz_parity(py, rs)

    @pytest.mark.parametrize("signal_context", [(2000, 2000), (6000, 6000)])
    def test_kmer_context_padding(self, _rust_available, tmp_path, signal_context):
        """The branch where the k-mer context runs off the end of the read.

        At the default `(200, 200)` **no fixture read reaches it** — 0 of 18
        chunks contain an `N` — so every other test in this file compares only
        the in-range path. A wide signal window covers more bases, pushes the
        context past the read, and exercises the padding: 9 of 18 chunks at
        2000, all 18 at 6000.

        That gap is the shape of failure this stack keeps hitting — a golden
        that missed a wrong fallback because all 19 fixture reads took the other
        branch, found only against a real corpus in 4 reads out of 842. It
        matters more since the windowing became a call into escapepod-signal
        (#222): the two sides pad against different-sounding bounds
        (`len(sequence)` in Python, the sequence slice in Rust — the same
        number, but only because `num_bases` is `len(self.sequence)`), and
        nothing here compared them where it shows.

        The `N` assertion is not decoration: without it a fixture change that
        stopped producing edge chunks would leave this passing while testing
        nothing.
        """
        py, rs = _run_both_backends(_config(signal_context=signal_context), tmp_path)
        contexts = [str(v) for v in py["sequences_with_kmer_context"]]
        assert any("N" in c for c in contexts), (
            f"signal_context={signal_context} produced no padded context, so this "
            f"test is vacuous — widen it until some chunk's k-mer window runs off "
            f"the read"
        )
        _assert_npz_parity(py, rs)

    @pytest.mark.parametrize(
        ("feature_start", "feature_end"),
        [(None, None), (0, 20), (-5, 5), (-10, 10), (0, 0), (2, 8)],
    )
    def test_feature_windows(self, _rust_available, tmp_path, feature_start, feature_end):
        """`feature_start=0` is the one that was mistaken for "unset" (#189)."""
        py, rs = _run_both_backends(
            _config(feature_start=feature_start, feature_end=feature_end), tmp_path
        )
        _assert_npz_parity(py, rs)

    def test_feature_window_entirely_before_the_read(self, _rust_available, tmp_path):
        """A window that ends before base 0 pads; it does not fail the batch (#563).

        ``--feature-start -6 --feature-end -3`` at focus base 0 or 1 covers only
        bases before the read. Rust cast the negative window end to ``usize``,
        which wrapped, and the copy then sliced out of bounds: one such read
        panicked and took the whole prepare run with it.

        No motif and ``kmer_context=0`` makes every base a focus base, edges
        included, so each fixture read supplies bases 0 and 1.
        """
        config = _config(feature_start=-6, feature_end=-3)
        config.motif.motif = None
        config.chunk.kmer_context = 0
        py, rs = _run_both_backends(config, tmp_path)
        for base_idx, n_covered in [(0, 0), (1, 0), (2, 0), (3, 1), (6, 4)]:
            for name, npz in (("python", py), ("rust", rs)):
                rows = npz["dwells_flat"][npz["base_indices"] == base_idx]
                assert len(rows), f"no {name} chunk at focus base {base_idx}"
                pad = 4 - n_covered
                assert not rows[:, :pad].any(), f"{name} base {base_idx}: padding is not zero"
                assert rows[:, pad:].all(), f"{name} base {base_idx}: covered bases are zero"
        _assert_npz_parity(py, rs)

    @pytest.mark.parametrize(
        "feature_channels",
        [
            ["dwell", "level_mean"],
            ["level_skew", "dwell_log", "level_kurtosis", "kmer_expected"],
            ["level_kurtosis", "level_skew", "level_mean", "level_median", "level_std"],
            # dwell_rel (issue #396): leech-owned, computed from the whole
            # read's median by each backend independently.
            ["dwell", "dwell_rel", "dwell_ratio"],
            ["dwell_rel", "level_mean", "dwell_log"],
        ],
    )
    def test_feature_channels_custom_list(self, _rust_available, tmp_path, feature_channels):
        """A non-default ``--feature-channels`` list (issue #358), including
        the new ``level_skew``/``level_kurtosis`` channels and a
        reordering, must produce byte-identical feature rows on both
        backends -- not just the historical twelve in their original order.
        """
        py, rs = _run_both_backends(_config(feature_channels=feature_channels), tmp_path)
        assert "features_flat" in py, "fixture chunks did not stack to a uniform feature shape"
        assert py["features_flat"].shape[1] == len(feature_channels)
        _assert_npz_parity(py, rs)

    @pytest.mark.parametrize("scale_iters", [-1, 0, 1, 2])
    def test_scale_iters(self, _rust_available, tmp_path, scale_iters):
        """`-1` meant "no DP" on one backend and "one DP pass" on the other,
        which is #193."""
        py, rs = _run_both_backends(_config(scale_iters=scale_iters), tmp_path)
        _assert_npz_parity(py, rs)

    def test_directory_pod5_input(self, _rust_available, tmp_path):
        """``pod5_path`` a directory (issue #339), not just ``TRNA_POD5`` itself.

        ``FIXTURES_DIR`` holds two POD5 files (``trna_reads.pod5`` and
        ``can_reads.pod5``), so this also exercises the case that matters most:
        a directory whose scan turns up reads the target BAM never mentions.
        Before escapepod-rs#384/leech#339, the Rust path could not open a
        directory at all (`Reader::open` -> "Is a directory"); this is the
        parity property that was previously only reachable through
        ``--backend python``.
        """
        py, rs = _run_both_backends(_config(pod5_path=FIXTURES_DIR), tmp_path)
        _assert_npz_parity(py, rs)

    def test_run_identity_recorded_and_equal(self, _rust_available, tmp_path):
        """Both backends stamp the POD5 run's acquisition id and flow cell id on
        every chunk (issue #394), and neither leaves them blank on a POD5 that
        carries run info -- a blank run is indistinguishable from an unknown one
        and makes the corpus un-splittable by run."""
        py, rs = _run_both_backends(_config(), tmp_path)
        _assert_npz_parity(py, rs)
        for npz in (py, rs):
            assert set(npz["run_ids"]) != {""}, "run_ids were not recorded"
            assert "" not in set(npz["run_ids"])
            assert "None" not in set(npz["run_ids"])
            assert "" not in set(npz["flow_cell_ids"])

    def test_run_identity_in_a_multi_run_directory(self, _rust_available, tmp_path):
        """A directory spanning several runs: ``run_info_index`` is per FILE, so
        resolving it against the dataset's deduplicated run list would mislabel
        reads. Both backends must agree chunk for chunk."""
        py, rs = _run_both_backends(_config(pod5_path=FIXTURES_DIR), tmp_path)
        _assert_npz_parity(py, rs)

    @pytest.mark.parametrize("signal_context", [(200, 200), (90, 300), (400, 100)])
    def test_asymmetric_signal_context(self, _rust_available, tmp_path, signal_context):
        py, rs = _run_both_backends(_config(signal_context=signal_context), tmp_path)
        _assert_npz_parity(py, rs)

    @pytest.mark.parametrize(("left_bases", "right_bases"), [(8, 24), (5, 5)])
    def test_signal_context_bases(self, _rust_available, tmp_path, left_bases, right_bases):
        """Base-defined signal window (issue #278) against real tRNA reads.

        `default_signal_len_for_bases_context` sizes at the documented
        slow-read rate specifically so a *typical* read's window is narrower
        than `signal_len` (padded, not centre-cropped) -- but these real
        fixture reads have slower-than-typical stretches, so in practice
        EVERY chunk at `(8, 24)` and most at `(5, 5)` already request a
        WIDER window and land in the centre-crop branch (confirmed by
        instrumenting `resolve_signal_context_bases` directly: 18/18 and
        7/18 of the 18 fixture chunks respectively, at exactly this
        `signal_len`). This test was therefore already exercising centre-crop
        the whole time -- which is exactly why issue #343 (both backends
        keying `seq_to_sig_map` off the pre-crop rather than the placed
        window) went undetected here: both backends shared the identical
        bug, so their identically-wrong values still satisfied parity. No
        read-edge clamping is exercised here (that is
        `test_signal_context_bases_edge_padding` below); this test is
        specifically the "some/most chunks centre-crop" case.
        """
        from leech.chunking import default_signal_len_for_bases_context

        signal_len = default_signal_len_for_bases_context(left_bases, right_bases)
        py, rs = _run_both_backends(
            _config(
                signal_context_bases=(left_bases, right_bases),
                signal_len=signal_len,
            ),
            tmp_path,
        )
        # Non-vacuous per #343: a chunk that centre-cropped has the FULL
        # signal_len window filled with real signal (place_window bounds the
        # copy by `chunk_len` exactly in that branch), so a real,
        # continuously-valued normalized signal landing on exact 0.0 is a
        # measure-zero coincidence -- unlike the padding branch, where the
        # padded region is always a literal 0.0 fill. At least one chunk
        # having zero exact-zero samples confirms this parametrization still
        # reaches centre-crop, rather than a fixture change silently moving
        # every chunk back into the padding branch and leaving this test
        # green while checking nothing about issue #343's fix.
        signals = py["signals_flat"] if "signals_flat" in py else py["signals"]
        n_fully_dense = sum(1 for row in signals if not np.any(row == 0.0))
        assert n_fully_dense > 0, (
            f"signal_context_bases=({left_bases}, {right_bases}) at signal_len="
            f"{signal_len} produced no fully-dense (centre-cropped) chunk, so this "
            f"test no longer exercises the branch issue #343 was about -- widen "
            f"(left_bases, right_bases) relative to signal_len until it does"
        )
        _assert_npz_parity(py, rs)

    def test_signal_context_bases_whole_construct(self, _rust_available, tmp_path):
        """The global-context corpus geometry (issue #412): `--signal-context-bases
        130 24 --signal-len 8192 --feature-start -130 --feature-end 24`.

        Unlike `test_signal_context_bases`, which sizes `signal_len` so the
        fixtures centre-crop, 8192 is wide enough that every window fits: the
        signal must be right-padded and NEVER centre-cropped (a centre-crop
        would silently cut the 3' end of slow reads). Asserts both, so a
        fixture or geometry change cannot leave this parity check passing
        while exercising the wrong branch.
        """
        left_bases, right_bases, signal_len = 130, 24, 8192
        py, rs = _run_both_backends(
            _config(
                signal_context_bases=(left_bases, right_bases),
                signal_len=signal_len,
                feature_start=-left_bases,
                feature_end=right_bases,
            ),
            tmp_path,
        )
        signals = py["signals_flat"] if "signals_flat" in py else py["signals"]
        for name, npz in (("python", py), ("rust", rs)):
            rows = npz["signals_flat"] if "signals_flat" in npz else npz["signals"]
            assert all(np.asarray(r).size == signal_len for r in rows), name
            n_padded = sum(1 for r in rows if np.asarray(r)[-1] == 0.0)
            n_dense = sum(1 for r in rows if not np.any(np.asarray(r) == 0.0))
            assert n_padded > 0, f"{name}: no right-padded row; test is vacuous"
            assert n_dense == 0, f"{name}: {n_dense} chunk(s) look centre-cropped"
        assert len(signals) > 0
        _assert_npz_parity(py, rs)

    def test_signal_context_bases_edge_padding(self, _rust_available, tmp_path):
        """Base-defined window, the read-edge clamp case (CLAUDE.md's fixture-
        reach note): `(L, R)` wide enough that every fixture read's window
        runs off BOTH ends -- `resolve_signal_context_bases` clamps rather
        than drops, and the emitted signal is zero-padded on the side(s)
        that ran off the read, which the "any exact 0.0 sample" check below
        would not have caught if the fixture never reached this branch.
        """
        left_bases, right_bases = 100, 100
        from leech.chunking import default_signal_len_for_bases_context

        signal_len = default_signal_len_for_bases_context(left_bases, right_bases)
        py, rs = _run_both_backends(
            _config(
                signal_context_bases=(left_bases, right_bases),
                signal_len=signal_len,
            ),
            tmp_path,
        )
        # Base-defined chunks are always uniform-width (signal_len), so this
        # is "signals_flat" (a stacked 2D array), never the object-array
        # "signals" form -- but read either so this doesn't silently start
        # comparing zero rows if that assumption ever changes.
        signals = py["signals_flat"] if "signals_flat" in py else py["signals"]
        assert any(np.asarray(row).size and np.asarray(row)[-1] == 0.0 for row in signals), (
            f"signal_context_bases=({left_bases}, {right_bases}) produced no "
            f"right-padded chunk, so this test is vacuous -- widen it until some "
            f"chunk's window runs off the read"
        )
        _assert_npz_parity(py, rs)

    def test_issue_193_production_config(self, _rust_available, tmp_path):
        """The exact flag set from the #193 report.

        `--feature-start 0 --feature-end 20 --signal-context 90 300
        --scale-iters -1 --no-require-query-mapping`, which diverged on 90% of
        dwell elements, every `seq_to_sig_map` length and every
        `sequence_with_kmer_context`.
        """
        py, rs = _run_both_backends(
            _config(
                feature_start=0,
                feature_end=20,
                signal_context=(90, 300),
                scale_iters=-1,
                require_query_mapping=False,
            ),
            tmp_path,
        )
        _assert_npz_parity(py, rs)


def _dna_config(
    *,
    anchor: str,
    table: bool,
    center_idx: int = 6,
    scale_iters: int = -1,
) -> PrepareConfig:
    """DNA (R10.4.1) config on the forward-strand ``can_*`` fixture reads.

    ``reverse_signal=False`` (DNA is not stored 3'->5'), and the DNA level table
    at *its* dominant base (6), not the midpoint -- see
    ``tests/test_refinement_registration.py``. ``scale_iters=-1`` is the only
    refinement setting held to parity here: refinement itself is the upstream
    defect of rnabioco/escapepod-rs#546 and is identical on both backends, so
    the other settings would only re-test the shared (wrong) DP.

    The motif is CpG (``CG``, focus the C) searched in the basecalled sequence:
    the fixture BAM carries no @SQ sequences, and ``anchor="reference"`` here
    resolves the reference from the MD tag.
    """
    signal_refiner = None
    if table:
        from leech.signal_refine import SigMapRefiner

        signal_refiner = SigMapRefiner.from_table(
            LEVELS_FILE, scale_iters=scale_iters, center_idx=center_idx
        )
    return PrepareConfig(
        pod5_path=CAN_POD5,
        signal=SignalConfig(
            reverse_signal=False,
            anchor=anchor,
            norm_method="median_mad",
            refine_signal_map=table,
            refine_scale_iters=scale_iters,
            signal_refiner=signal_refiner,
        ),
        motif=MotifConfig(motif="CG", motif_offset=0, motif_reference="bam"),
        chunk=ChunkConfig(base_justify="center", signal_context=(200, 200)),
        labeling=LabelConfig(label="dna", label_int=1),
    )


@pytest.mark.skipif(not CAN_FIXTURES_AVAILABLE, reason="DNA fixtures not available")
class TestDnaBackendParity:
    """The same field-by-field parity, for DNA (issue #514, S0).

    Until this class every case above was direct RNA, so ``reverse_signal=False``,
    a non-midpoint k-mer center and a DNA level table were compared by nothing.
    The single-strand cases use the 10 forward-strand reads;
    ``test_both_strands`` adds the 4 minus-strand ones, oriented (S8a).
    """

    @pytest.mark.parametrize("anchor", ["reference", "basecall"])
    def test_no_table(self, _rust_available, tmp_path, anchor):
        py, rs = _run_both_backends(
            _dna_config(anchor=anchor, table=False), tmp_path, bam=CAN_BAM, forward_only=True
        )
        _assert_npz_parity(py, rs)

    @pytest.mark.parametrize("anchor", ["reference", "basecall"])
    def test_dna_table_at_dominant_center(self, _rust_available, tmp_path, anchor):
        py, rs = _run_both_backends(
            _dna_config(anchor=anchor, table=True, center_idx=6),
            tmp_path,
            bam=CAN_BAM,
            forward_only=True,
        )
        _assert_npz_parity(py, rs)
        # Level-derived channels exist and are not all zero: a table that did
        # not reach the extractor would leave this parity trivially true.
        assert np.abs(py["features_flat"]).sum() > 0

    @pytest.mark.parametrize(
        ("table", "scale_iters"), [(False, -1), (True, -1), (True, 2)], ids=["none", "raw", "dp"]
    )
    def test_both_strands(self, _rust_available, tmp_path, table, scale_iters):
        """All 14 reads, minus-strand included (issue #514, S8a).

        Both backends receive the same oriented ReadInfos from one
        ``_ready_batch``, so this mostly pins that neither re-derives anything
        from the reference-forward record -- and that ``strands`` and
        ``ref_positions`` are stamped identically. The assertion on ``"-"`` keeps
        it from passing on forward reads alone.
        """
        py, rs = _run_both_backends(
            _dna_config(anchor="reference", table=table, center_idx=6, scale_iters=scale_iters),
            tmp_path,
            bam=CAN_BAM,
        )
        assert "-" in set(py["strands"].tolist()), "no minus-strand chunk reached the comparison"
        _assert_npz_parity(py, rs)

    def test_focus_positions_and_cap(self, _rust_available, tmp_path):
        """``--focus-positions`` and ``--max-chunks-per-read`` (issue #514, S9).

        Both are applied in ``find_focus_bases``, which both backends call; this
        pins that neither backend reaches focus bases another way. Sites are the
        genomic positions of every other uncapped chunk, on its own strand, and
        the cap is small enough to bind on most reads.
        """
        from leech.io.focus_positions import FocusPositions

        base = _dna_config(anchor="reference", table=False)
        (tmp_path / "full").mkdir()
        (tmp_path / "sel").mkdir()
        full, _ = _run_both_backends(base, tmp_path / "full", bam=CAN_BAM)
        sites: dict[tuple[str, str], list[int]] = {}
        contigs = full["reference_names"]
        for i in range(0, len(full["ref_positions"]), 2):
            key = (str(contigs[i]), str(full["strands"][i]))
            sites.setdefault(key, []).append(int(full["ref_positions"][i]))
        base.motif.focus_positions = FocusPositions(
            sites={k: np.unique(np.asarray(v, dtype=np.int64)) for k, v in sites.items()}
        )
        base.motif.max_chunks_per_read = 3
        base.motif.focus_seed = 7
        py, rs = _run_both_backends(base, tmp_path / "sel", bam=CAN_BAM)
        _assert_npz_parity(py, rs)
        assert 0 < len(py["read_ids"]) < len(full["read_ids"]) // 2 + 1
        _, per_read = np.unique(py["read_ids"], return_counts=True)
        assert per_read.max() <= 3
        assert "-" in set(py["strands"].tolist())
        for contig, strand, pos in zip(
            py["reference_names"], py["strands"], py["ref_positions"], strict=True
        ):
            assert int(pos) in set(sites[(str(contig), str(strand))])


class TestRefineFalseWithRefinerIsRefused:
    """Issue #265: ``refine_signal_map=False`` with a ``signal_refiner``
    attached is a config corner the two backends disagreed on -- Python's
    ``build_leech_read`` computed the 3 k-mer residual feature rows off the
    refiner alone (ignoring ``refine_signal_map``), while the Rust dispatch
    only forwarded the kmer table, and Rust's own pipeline only computed the
    expected levels those residuals need, when ``refine_signal_map`` was also
    True. Today's ``_config()`` fixture above never reaches this branch: it
    sets ``signal_refiner=None`` whenever ``refine=False``.

    Rather than unify the two backends on this corner (which would mean
    lifting Rust's internal gate, not just the Python dispatch call site),
    ``SignalConfig.__post_init__`` refuses the combination outright. These
    tests reach it directly, and confirm the raise is consistent regardless
    of whether the ``SignalConfig`` is used standalone or inside a
    ``PrepareConfig``.
    """

    @staticmethod
    def _refiner():
        from leech.signal_refine import SigMapRefiner

        return SigMapRefiner.from_table(LEVELS_FILE, scale_iters=2)

    def test_signal_config_raises(self):
        with pytest.raises(ValueError, match="refine_signal_map=False"):
            SignalConfig(refine_signal_map=False, signal_refiner=self._refiner())

    def test_prepare_config_raises_the_same_way(self):
        with pytest.raises(ValueError, match="refine_signal_map=False"):
            PrepareConfig(
                pod5_path=TRNA_POD5,
                signal=SignalConfig(refine_signal_map=False, signal_refiner=self._refiner()),
                motif=MotifConfig(motif="CCAGGC", motif_offset=2),
                chunk=ChunkConfig(),
            )

    def test_refine_true_with_refiner_is_unaffected(self):
        """The guard targets the specific corner, not refiners in general."""
        cfg = SignalConfig(refine_signal_map=True, signal_refiner=self._refiner())
        assert cfg.signal_refiner is not None

    def test_refine_false_without_refiner_is_unaffected(self):
        """The other half of the corner: no refiner attached is always fine."""
        cfg = SignalConfig(refine_signal_map=False)
        assert cfg.signal_refiner is None


class TestParityHarnessItself:
    """The harness has to be able to fail, or it proves nothing."""

    def test_detects_a_perturbed_float_field(self):
        a = {"features_flat": np.ones((2, 3), dtype=np.float32)}
        b = {"features_flat": np.ones((2, 3), dtype=np.float32) * 1.5}
        with pytest.raises(AssertionError):
            _assert_npz_parity(a, b)

    def test_tolerates_float32_rounding(self):
        base = np.ones((2, 3), dtype=np.float32)
        a = {"features_flat": base}
        b = {"features_flat": base + 1e-6}
        _assert_npz_parity(a, b)

    def test_detects_an_off_by_one_dwell(self):
        """Dwells are exact: a single sample difference is a boundary
        difference, which is what #193 was."""
        a = {"dwells_flat": np.array([[12.0, 24.0]], dtype=np.float32)}
        b = {"dwells_flat": np.array([[13.0, 24.0]], dtype=np.float32)}
        with pytest.raises(AssertionError):
            _assert_npz_parity(a, b)

    def test_rejects_an_unclassified_field(self):
        payload = {"some_new_field": np.zeros(3)}
        with pytest.raises(AssertionError, match="unclassified chunk fields"):
            _assert_npz_parity(payload, payload)

    def test_detects_differing_field_sets(self):
        with pytest.raises(AssertionError, match="different fields"):
            _assert_npz_parity({"labels": np.array(["a"])}, {})

    def test_detects_ragged_object_rows(self):
        a = {"seq_to_sig_maps": np.array([np.arange(3)], dtype=object)}
        b = {"seq_to_sig_maps": np.array([np.arange(4)], dtype=object)}
        with pytest.raises(AssertionError):
            _assert_npz_parity(a, b)

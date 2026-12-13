"""The bundled R10.4.1 DNA level table, and ``dna-r10`` refining against it
(issue #514 S11, D3/D4/D5).

``dna-r10`` refined nothing until escapepod v0.36.0 fixed the refinement DP
(escapepod-rs#546); with the fix, refinement keeps registration (r ~0.98 on the
DNA fixture), so the preset now refines against the bundled table at its
dominant base.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import subprocess

import numpy as np
import pytest
from conftest import CAN_BAM, CAN_FIXTURES_AVAILABLE, CAN_POD5, LEVELS_FILE

from leech.chemistry import enforce_chemistry, preset_defaults, resolve_chemistry_center_idx
from leech.data import (
    BUNDLED_KMER_TABLES,
    DNA_R10_KMER_TABLE,
    bundled_kmer_table,
    bundled_table_chemistry,
    compute_kmer_table_sha256,
    find_bundled_kmer_table,
    get_kmer_table,
)

DNA_TABLE = get_kmer_table(DNA_R10_KMER_TABLE)

#: Git blob ids of the upstream files in nanoporetech/kmer_models (see
#: src/leech/data/KMER_TABLES_NOTICE.txt): the bundled tables are those files,
#: unmodified apart from gzip.
UPSTREAM_BLOBS = {
    "rna004": "9654acb752e4f2e85d4293b38509275d83be77a0",
    "dna-r10": "3a4ea15a1f1723be60f7d258bd375b3f62279731",
}


def _git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


# ---------------------------------------------------------------------------
# The bundled file and its notice
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chemistry", sorted(BUNDLED_KMER_TABLES))
def test_bundled_table_is_the_upstream_file(chemistry):
    with gzip.open(bundled_kmer_table(chemistry), "rb") as fh:
        assert _git_blob(fh.read()) == UPSTREAM_BLOBS[chemistry]


def test_dna_table_is_the_test_fixture():
    with gzip.open(DNA_TABLE, "rb") as fh:
        assert fh.read() == LEVELS_FILE.read_bytes()


def test_license_and_notice_ship_beside_the_tables():
    data_dir = DNA_TABLE.parent
    notice = (data_dir / "KMER_TABLES_NOTICE.txt").read_text()
    license_text = (data_dir / "KMER_TABLES_LICENSE.txt").read_text()
    assert "Mozilla Public License" in license_text
    assert "Oxford Nanopore Technologies" in notice
    for chemistry, name in BUNDLED_KMER_TABLES.items():
        assert name in notice and UPSTREAM_BLOBS[chemistry] in notice


def test_package_data_glob_covers_the_new_files():
    """``tool.maturin``/hatch artifacts glob ``src/leech/data/*.txt(.gz)``."""
    import tomllib
    from fnmatch import fnmatch

    with open(DNA_TABLE.parents[3] / "pyproject.toml", "rb") as fh:
        text = json.dumps(tomllib.load(fh))
    globs = [g for g in ("src/leech/data/*.txt", "src/leech/data/*.txt.gz") if g in text]
    for name in (DNA_R10_KMER_TABLE, "KMER_TABLES_NOTICE.txt", "KMER_TABLES_LICENSE.txt"):
        assert any(fnmatch(f"src/leech/data/{name}", g) for g in globs), name


def test_tables_are_found_by_hash_and_owner():
    sha = compute_kmer_table_sha256(DNA_TABLE)
    assert find_bundled_kmer_table(sha) == DNA_TABLE
    assert find_bundled_kmer_table("0" * 64) is None
    assert bundled_table_chemistry(DNA_TABLE) == "dna-r10"
    assert bundled_table_chemistry(get_kmer_table()) == "rna004"
    assert bundled_table_chemistry(LEVELS_FILE) is None  # same content, not the bundled file


# ---------------------------------------------------------------------------
# The preset
# ---------------------------------------------------------------------------


def test_dna_preset_refines_by_default():
    assert preset_defaults(
        "dna-r10", True, True, None, reverse_explicit=False, refine_explicit=False
    ) == (False, True)


def test_dna_preset_fills_the_bundled_dna_table():
    assert enforce_chemistry("dna-r10", False, True, None) == DNA_TABLE


def test_dna_preset_without_refinement_still_allowed():
    assert enforce_chemistry("dna-r10", False, False, None) is None


@pytest.mark.parametrize(
    ("chemistry", "table"),
    [("dna-r10", get_kmer_table()), ("rna004", DNA_TABLE)],
    ids=["rna-table-under-dna", "dna-table-under-rna"],
)
def test_the_other_chemistrys_bundled_table_is_refused(chemistry, table):
    reverse = chemistry == "rna004"
    with pytest.raises(ValueError, match="bundled"):
        enforce_chemistry(chemistry, reverse, True, table)


def test_center_index_is_the_dominant_base_for_dna_and_custom():
    assert resolve_chemistry_center_idx("dna-r10", DNA_TABLE, None) == 6
    assert resolve_chemistry_center_idx("custom", LEVELS_FILE, None) == 6
    # rna004 / legacy keep the midpoint (D4): None resolves to k // 2 later.
    assert resolve_chemistry_center_idx("rna004", get_kmer_table(), None) is None
    assert resolve_chemistry_center_idx(None, get_kmer_table(), None) is None
    # Explicit wins.
    assert resolve_chemistry_center_idx("dna-r10", DNA_TABLE, 4) == 4


# ---------------------------------------------------------------------------
# Registration and parity with the bundled file
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not CAN_FIXTURES_AVAILABLE, reason="DNA fixtures not available")
def test_bundled_dna_table_registers_after_refinement():
    """S11's gate: median registration >= 0.9 refined, both strands."""
    from test_refinement_registration import _read_registrations

    r = _read_registrations(
        CAN_BAM,
        CAN_POD5,
        DNA_TABLE,
        6,
        reverse_signal=False,
        anchor="reference",
        scale_iters=2,
    )
    assert float(np.median(r)) >= 0.9


@pytest.mark.skipif(not CAN_FIXTURES_AVAILABLE, reason="DNA fixtures not available")
def test_backend_parity_with_the_bundled_table(tmp_path):
    from test_backend_parity import _assert_npz_parity, _run_both_backends

    from leech._rust_accel import HAS_RUST
    from leech.configs import ChunkConfig, LabelConfig, MotifConfig, PrepareConfig, SignalConfig
    from leech.signal_refine import SigMapRefiner

    if not HAS_RUST:
        pytest.skip("leech_core not built")
    refiner = SigMapRefiner.from_table(DNA_TABLE, scale_iters=2, center_idx=6)
    config = PrepareConfig(
        pod5_path=CAN_POD5,
        signal=SignalConfig(
            reverse_signal=False,
            anchor="reference",
            norm_method="median_mad",
            refine_signal_map=True,
            refine_scale_iters=2,
            signal_refiner=refiner,
        ),
        motif=MotifConfig(motif="CG", motif_offset=0, motif_reference="bam"),
        chunk=ChunkConfig(base_justify="center", signal_context=(200, 200)),
        labeling=LabelConfig(label="dna", label_int=1),
    )
    py, rs = _run_both_backends(config, tmp_path, bam=CAN_BAM)
    assert "-" in set(py["strands"].tolist())
    _assert_npz_parity(py, rs)


# ---------------------------------------------------------------------------
# End to end: prepare records it, predict finds it
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not CAN_FIXTURES_AVAILABLE, reason="DNA fixtures not available")
def test_prepare_dna_r10_refines_with_the_bundled_table(tmp_path):
    pytest.importorskip("leech_core")
    from leech.commands.prepare import handle_prepare

    out = tmp_path / "out"
    handle_prepare(
        pod5=CAN_POD5,
        bam=CAN_BAM,
        output_dir=out,
        chemistry="dna-r10",
        motif="CG",
        motif_offset=0,
        motif_reference="bam",
        reverse_signal=False,
        refine_signal_map=True,
        no_split=True,
    )
    cfg = json.loads((out / "prepare_config.json").read_text())
    assert cfg["refine_signal_map"] is True
    assert cfg["refine_kmer_center_idx"] == 6
    assert cfg["kmer_table_sha256"] == compute_kmer_table_sha256(DNA_TABLE)


def test_predict_resolves_the_dna_table_from_the_model_hash():
    from leech.inference.helpers import resolve_inference_kmer_table

    sha = compute_kmer_table_sha256(DNA_TABLE)
    assert resolve_inference_kmer_table(sha) == DNA_TABLE
    # Legacy (no hash) still means the RNA004 table, unverified.
    assert resolve_inference_kmer_table(None) == get_kmer_table()


def test_git_tracks_the_table_compressed():
    """Guard against committing the 7.7 MB uncompressed table to the package."""
    out = subprocess.run(
        ["git", "ls-files", "src/leech/data"],
        capture_output=True,
        text=True,
        cwd=DNA_TABLE.parents[3],
        check=False,
    ).stdout
    if not out:
        pytest.skip("not a git checkout")
    assert not any(line.endswith("levels_v1.txt") for line in out.splitlines())

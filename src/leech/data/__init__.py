"""Bundled data files for leech (kmer level tables, etc.).

The level tables are Oxford Nanopore Technologies' ``kmer_models`` tables,
redistributed unmodified (gzip-compressed) under the MPL-2.0: see
``KMER_TABLES_NOTICE.txt`` and ``KMER_TABLES_LICENSE.txt`` in this package.
"""

import hashlib
from importlib import resources
from pathlib import Path

#: Default (RNA004) table filename.
RNA004_KMER_TABLE = "rna004_9mer_levels_v1.txt.gz"
#: R10.4.1 E8.2 400 bps DNA table (issue #514 S11, D3).
DNA_R10_KMER_TABLE = "dna_r10.4.1_e8.2_400bps_9mer_levels_v1.txt.gz"

#: Every bundled level table, by the chemistry it belongs to.
BUNDLED_KMER_TABLES: dict[str, str] = {
    "rna004": RNA004_KMER_TABLE,
    "dna-r10": DNA_R10_KMER_TABLE,
}


def get_kmer_table(name: str = RNA004_KMER_TABLE) -> Path:
    """Return the path to a bundled kmer level table.

    Args:
        name: Filename of the kmer table (default: rna004_9mer_levels_v1.txt.gz)

    Returns:
        Path to the kmer table file
    """
    ref = resources.files("leech.data").joinpath(name)
    # resources.files returns a Traversable; as_posix works for installed packages
    # For development (editable install), this is already a real path
    return Path(str(ref))


def bundled_kmer_table(chemistry: str | None) -> Path | None:
    """The bundled level table for a chemistry, or ``None`` when there is none."""
    name = BUNDLED_KMER_TABLES.get(chemistry) if chemistry is not None else None
    return get_kmer_table(name) if name is not None else None


def bundled_table_chemistry(path: Path) -> str | None:
    """Which chemistry's bundled table ``path`` is (by content), or ``None``."""
    sha = compute_kmer_table_sha256(path)
    for chemistry, name in BUNDLED_KMER_TABLES.items():
        if compute_kmer_table_sha256(get_kmer_table(name)) == sha:
            return chemistry
    return None


def find_bundled_kmer_table(sha256: str) -> Path | None:
    """The bundled table whose file hashes to ``sha256``, or ``None``.

    How predict finds a model's table without being told (issue #514 S11): the
    model records the table's sha256; it is never assumed to be the RNA004 one.
    """
    for name in BUNDLED_KMER_TABLES.values():
        path = get_kmer_table(name)
        if compute_kmer_table_sha256(path) == sha256:
            return path
    return None


def compute_kmer_table_sha256(path: Path) -> str:
    """SHA256 of a kmer-level-table file, used as a provenance fingerprint.

    Persisted in model config at train/bundle time so inference can detect
    when a leech upgrade (or a custom --kmer-table override) silently
    swapped the table out from under a trained model.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()

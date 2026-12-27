"""What a run's own metadata says about its chemistry (issue #514, S5).

Two sources, both read without touching a signal: the POD5 run info (sequencing
kit, flow cell product code, sample rate, experiment type) and the BAM header's
basecaller model. ``leech.chemistry.verify_chemistry`` compares a declared
chemistry against them. Missing metadata is *unknown* -- reported as such,
never guessed.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger("leech.io.run_info")

# dorado writes `basecall_model=<name>@v<ver>` into @RG DS and the model name
# into @PG CL; model names look like `dna_r10.4.1_e8.2_400bps_sup@v5.0.0`.
_MODEL_RE = re.compile(r"\b((?:dna_r\d[\w.]*|rna\d{3}[\w.]*)(?:@v[\d.]+)?)")


@dataclass
class RunMetadata:
    """The union over every run in a POD5 source. Empty sets mean unknown."""

    kits: set[str] = field(default_factory=set)
    flow_cell_product_codes: set[str] = field(default_factory=set)
    sample_rates: set[int] = field(default_factory=set)
    experiment_types: set[str] = field(default_factory=set)

    def to_dict(self) -> dict[str, list]:
        return {k: sorted(v) for k, v in self.__dict__.items()}


def _pod5_files(source: Path) -> list[Path]:
    """The POD5 files of ``source``: the ones escapepod's ``Dataset`` would open.

    Recursive, like every signal reader (issue #564), and through symlinked
    directories, which ``Path.rglob`` does not follow. Not
    ``DatasetReader(source).paths``: opening one warms the read-id indexes on
    Rust threads (see :func:`read_run_metadata`).
    """
    if not source.is_dir():
        return [source]
    files: list[Path] = []
    pending, seen = [source], set()
    while pending:
        directory = pending.pop()
        real = os.path.realpath(directory)
        if real in seen:  # a symlink back up the tree
            continue
        seen.add(real)
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.is_dir():
                    pending.append(Path(entry.path))
                elif entry.name.endswith(".pod5"):
                    files.append(Path(entry.path))
    return sorted(files)


def read_run_metadata(pod5_path: Path) -> RunMetadata:
    """Run metadata of a POD5 file or directory; empty (unknown) if unreadable."""
    meta = RunMetadata()
    # A bare `escapepod.Reader` per file, never entered: entering it (or a
    # `DatasetReader`) warms the read-id index on Rust worker threads, and
    # `predict` calls this before its Python backend forks an `mp.Pool` -- a
    # fork after those threads exist can hang the children (CLAUDE.md, "A test
    # that exercises the real mp.Pool"). Run info needs no index.
    try:
        import escapepod

        files = _pod5_files(Path(pod5_path))
        run_infos = [ri for f in files for ri in escapepod.Reader(str(f)).run_infos]
    except Exception as e:  # unreadable source: unverified, not an error here
        logger.debug("could not read run info from %s: %s", pod5_path, e)
        return meta
    for ri in run_infos:
        if ri.sequencing_kit:
            meta.kits.add(str(ri.sequencing_kit).lower())
        if ri.flow_cell_product_code:
            meta.flow_cell_product_codes.add(str(ri.flow_cell_product_code).upper())
        if ri.sample_rate:
            meta.sample_rates.add(int(ri.sample_rate))
        tags = ri.context_tags or {}
        exp = tags.get("experiment_type")
        if exp:
            meta.experiment_types.add(str(exp).lower())
        # `sequencing_kit` is sometimes only in the context tags.
        if not ri.sequencing_kit and tags.get("sequencing_kit"):
            meta.kits.add(str(tags["sequencing_kit"]).lower())
    return meta


def read_basecaller_provenance(bam_path: Path) -> dict[str, list[str]]:
    """What the BAM header says produced the basecalls (issue #399).

    ``models`` are the ``name@version`` strings :func:`read_basecaller_models`
    reads (the version is part of dorado's model identifier); ``dorado_versions``
    are the ``VN`` of dorado ``@PG`` lines, kept separately because a binary
    bump with the same model is a different basecall. Empty lists mean the
    header does not say -- unknown, never guessed.
    """
    import pysam

    versions: set[str] = set()
    try:
        with pysam.AlignmentFile(str(bam_path), "rb", check_sq=False) as bam:
            for pg in bam.header.to_dict().get("PG", []):
                if "dorado" in str(pg.get("PN", "")).lower() and pg.get("VN"):
                    versions.add(str(pg["VN"]))
    except Exception as e:
        logger.debug("could not read the BAM header of %s: %s", bam_path, e)
    return {
        "models": sorted(read_basecaller_models(bam_path)),
        "dorado_versions": sorted(versions),
    }


def check_basecaller_provenance(
    trained: dict | None, bam_path: Path, *, strict: bool = False
) -> None:
    """Compare the basecaller a model trained on with the one behind ``bam_path``.

    A mismatch (or either side being unrecorded) warns; with ``strict`` it
    raises ``ValueError`` -- a basecaller bump moved AUROC and flipped calls in a
    sibling repo's measurement, so predicting across one is a decision, not a
    default. Models are compared as sets of ``name@version`` strings.
    """
    trained_models = set((trained or {}).get("models") or [])
    predict_models = set(read_basecaller_models(bam_path))
    if not trained_models or not predict_models:
        side = "the model" if not trained_models else "the BAM header"
        msg = (
            f"Basecaller provenance is unknown ({side} records no basecaller model), so it "
            "cannot be checked against the training data's."
        )
        if strict:
            raise ValueError(msg + " (--strict-provenance)")
        logger.info(msg)
        return
    if trained_models != predict_models:
        msg = (
            f"Basecaller mismatch: the model was trained on {sorted(trained_models)} but "
            f"{bam_path} was basecalled with {sorted(predict_models)}. Scores and calibrated "
            "thresholds are not guaranteed to transfer across basecaller versions."
        )
        if strict:
            raise ValueError(msg + " Refusing under --strict-provenance.")
        logger.warning(msg)


def read_basecaller_models(bam_path: Path) -> set[str]:
    """Basecaller model names in the BAM header (``@RG DS`` and ``@PG CL``)."""
    import pysam

    models: set[str] = set()
    try:
        with pysam.AlignmentFile(str(bam_path), "rb", check_sq=False) as bam:
            header = bam.header.to_dict()
    except Exception as e:
        logger.debug("could not read the BAM header of %s: %s", bam_path, e)
        return models
    for rg in header.get("RG", []):
        for key in ("DS", "basecall_model", "basecalling_model"):
            value = rg.get(key)
            if value:
                m = re.search(r"basecall(?:ing)?_model=(\S+)", str(value)) or _MODEL_RE.search(
                    str(value)
                )
                if m:
                    models.add(m.group(1).lower())
    for pg in header.get("PG", []):
        if "dorado" in str(pg.get("PN", "")).lower() or "dorado" in str(pg.get("CL", "")).lower():
            for m in _MODEL_RE.finditer(str(pg.get("CL", ""))):
                models.add(m.group(1).lower())
    return models

"""What a run's own metadata says about its chemistry (issue #514, S5).

Two sources, both read without touching a signal: the POD5 run info (sequencing
kit, flow cell product code, sample rate, experiment type) and the BAM header's
basecaller model. ``leech.chemistry.verify_chemistry`` compares a declared
chemistry against them. Missing metadata is *unknown* -- reported as such,
never guessed.
"""

from __future__ import annotations

import logging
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


def read_run_metadata(pod5_path: Path) -> RunMetadata:
    """Run metadata of a POD5 file or directory; empty (unknown) if unreadable."""
    meta = RunMetadata()
    try:
        import escapepod

        with escapepod.DatasetReader(str(pod5_path)) as ds:
            run_infos = list(ds.run_infos)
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

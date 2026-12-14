"""BAM tag writers for predictions: threshold gate, MP/lm and class tags, ``ModTagWriter``."""

import array
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pysam

from leech.constants import (
    BELOW_THRESHOLD_LABEL,
)
from leech.modbase import ModTagCounts, set_mod_tags

logger = logging.getLogger("leech.inference")


if TYPE_CHECKING:
    from leech.inference.helpers import InferenceSpec


def _passes_thresholds(
    conf: float,
    probs: list[float],
    min_confidence: int,
    min_margin: int,
    junction_indel: int | None = None,
    junction_mapped: bool = False,
    abstain_on_junction_indel: bool = False,
) -> bool:
    """Whether one call clears ``min_confidence`` and ``min_margin``.

    The single definition shared by the scalar tags (:func:`_write_prediction_tags`)
    and the per-site arrays (:func:`_write_multisite_tags`), so a site's gated
    label can never disagree with what its own scalar call would have been.
    """
    sorted_probs = sorted(probs, reverse=True)
    margin = sorted_probs[0] - sorted_probs[1] if len(sorted_probs) > 1 else 1.0
    margin_uint8 = int(min(255, max(0, round(margin * 255))))
    ac_uint8 = int(min(255, max(0, round(conf * 255))))
    if abstain_on_junction_indel:
        disrupted = not junction_mapped or (junction_indel is not None and junction_indel != 0)
        passed_margin = (margin_uint8 >= min_margin) if disrupted else True
    else:
        passed_margin = margin_uint8 >= min_margin
    return ac_uint8 >= min_confidence and passed_margin


def _write_multisite_tags(
    aln: pysam.AlignedSegment,
    positions: list[int],
    labels: list[str],
    confs: list[float],
    raw: bool,
) -> None:
    """Write one call per motif site for a read with more than one site (issue #141).

    The scalar ``aa``/``ac``/``am``/``pn``/``pp`` tags always describe the
    first (lowest-position) site, exactly as they did when everything after it
    was discarded; these array tags carry *every* site, parallel and in
    ascending position order:

    - ``lp:B:i`` -- focus-base index of each site (same coordinate system as
      the binary path's ``MP``). Was ``sp`` before issue #514 S8b, which
      collides with dorado's split-read ``sp`` tag.
    - ``sa:Z`` -- comma-joined call per site (``unc`` where the site failed
      the thresholds)
    - ``sc:B:C`` (compact) or ``sc:B:f`` (raw) -- winning-class probability
    """
    aln.set_tag("lp", array.array("i", [int(p) for p in positions]))
    aln.set_tag("sa", ",".join(labels))
    if raw:
        aln.set_tag("sc", array.array("f", confs))
    else:
        aln.set_tag(
            "sc",
            array.array("B", [int(min(255, max(0, round(c * 255)))) for c in confs]),
        )


def _write_prediction_tags(
    aln: pysam.AlignedSegment,
    predicted_aa: str,
    conf: float,
    class_names_str: str,
    probs: list[float],
    raw: bool,
    min_confidence: int,
    min_margin: int = 0,
    predicted_cl: float | None = None,
    junction_indel: int | None = None,
    junction_mapped: bool = False,
    abstain_on_junction_indel: bool = False,
) -> None:
    """Write prediction tags to a BAM alignment.

    Args:
        aln: pysam alignment to tag
        predicted_aa: predicted class label
        conf: max class probability (0.0-1.0); written to ``ac`` unchanged,
            including for reads that fail the thresholds below
        class_names_str: comma-separated class names for pn tag
        probs: full probability distribution
        raw: if True, write float tags; otherwise compact uint8
        min_confidence: threshold in 0-255 uint8 space
        min_margin: margin threshold in 0-255 uint8 space
        predicted_cl: predicted charging level in [0, 1] (None = no CL head)
        junction_indel: CIGAR-measured indel at this call's motif junction
            (issue #282), or ``None`` when no motif measurement was made.
            Written to the ``ji`` tag when available.
        junction_mapped: Whether ``junction_indel`` was actually measured
            (False means "unknown", not "exact") -- see ``MotifMatch``.
        abstain_on_junction_indel: When True, the margin threshold below is
            enforced only on chunks whose junction is disrupted (an unmapped
            junction or a nonzero indel) rather than on every chunk -- the
            compound "badly called junction AND marginal score" abstention
            rule this field exists for (charging-waveform-plan.md §13.12).
            Reads with an intact junction bypass the margin check entirely
            under this flag; ``min_confidence`` is unaffected either way.
    """
    sorted_probs = sorted(probs, reverse=True)
    margin = sorted_probs[0] - sorted_probs[1] if len(sorted_probs) > 1 else 1.0
    margin_uint8 = int(min(255, max(0, round(margin * 255))))
    ac_uint8 = int(min(255, max(0, round(conf * 255))))

    passed_threshold = _passes_thresholds(
        conf,
        probs,
        min_confidence,
        min_margin,
        junction_indel,
        junction_mapped,
        abstain_on_junction_indel,
    )

    # `ac` always carries the winning class probability, whether or not the call
    # passed. Reporting 1-conf for filtered reads only makes sense when there are
    # exactly two classes; for N-way models it is not the probability of anything,
    # and it makes `ac` unfilterable because its meaning depends on the class tag.
    aln.set_tag("aa", predicted_aa if passed_threshold else BELOW_THRESHOLD_LABEL)

    if raw:
        aln.set_tag("ac", conf)
        aln.set_tag("am", margin)
    else:
        aln.set_tag("ac", ac_uint8, value_type="C")
        aln.set_tag("am", margin_uint8, value_type="C")

    # Junction disruption, so the abstention rule can be re-applied or audited
    # offline without re-running inference (issue #282). Omitted when no motif
    # measurement was ever attempted (no motif, or a Remora model).
    if junction_indel is not None:
        aln.set_tag("ji", int(junction_indel), value_type="i")
        aln.set_tag("jm", int(junction_mapped), value_type="C")

    aln.set_tag("pn", class_names_str)
    if raw:
        aln.set_tag("pp", probs)
    else:
        aln.set_tag(
            "pp",
            array.array("B", [int(min(255, max(0, round(p * 255)))) for p in probs]),
        )

    # Predicted charging level (CL regression head)
    if predicted_cl is not None:
        if raw:
            aln.set_tag("pc", predicted_cl)
        else:
            aln.set_tag("pc", int(min(255, max(0, round(predicted_cl * 255)))), value_type="C")


def _unpack_multiclass_pred(
    pred: tuple,
) -> tuple[int, int, float, list[float], float | None, int | None, bool]:
    """Unpack one ``pending[read_id]`` entry from ``_run_batch_multiclass``.

    Three historical widths, oldest first: 4-tuple (no CL head), 5-tuple
    (+ CL prediction), 7-tuple (current, + junction_indel/junction_mapped --
    issue #282). Centralized so the BAM-tag and TSV writers -- the two
    consumers of this shape -- decode it identically.
    """
    if len(pred) == 7:
        return pred
    if len(pred) == 5:
        base_idx, cls_idx, conf, all_probs, cl_pred = pred
        return base_idx, cls_idx, conf, all_probs, cl_pred, None, False
    base_idx, cls_idx, conf, all_probs = pred
    return base_idx, cls_idx, conf, all_probs, None, None, False


def _write_mega_batch_predictions(
    aln_batch: list[pysam.AlignedSegment],
    pending: dict[str, list],
    bam_out: pysam.AlignmentFile,
    is_multiclass: bool,
    int_to_label: dict[int, str] | None,
    class_names_str: str | None,
    raw: bool,
    min_confidence: int,
    min_margin: int,
    abstain_on_junction_indel: bool = False,
    *,
    mod_tags: "ModTagWriter | None" = None,
) -> int:
    """Write predictions for a mega-batch of alignments. Returns prediction count.

    ``mod_tags`` (binary models that declare a mod code, #514 S13) adds the
    standard ``MM``/``ML``/``MN`` tags next to ``MP``/``lm``.
    """
    n_preds = 0
    if is_multiclass:
        for aln in aln_batch:
            preds = pending.get(aln.query_name)
            if preds:
                # Every motif site is reported (issue #141); the scalar tags
                # describe the first, the array tags carry them all.
                sites = sorted((_unpack_multiclass_pred(p) for p in preds), key=lambda t: t[0])
                labels: list[str] = []
                for i, (_base_idx, cls_idx, conf, all_probs, cl_pred, ji, jm) in enumerate(sites):
                    if int_to_label:
                        predicted_aa = int_to_label.get(cls_idx, str(cls_idx))
                    else:
                        predicted_aa = str(cls_idx)
                    labels.append(
                        predicted_aa
                        if _passes_thresholds(
                            conf,
                            all_probs,
                            min_confidence,
                            min_margin,
                            ji,
                            jm,
                            abstain_on_junction_indel,
                        )
                        else BELOW_THRESHOLD_LABEL
                    )
                    if i == 0:
                        _write_prediction_tags(
                            aln,
                            predicted_aa,
                            conf,
                            class_names_str,  # ty: ignore[invalid-argument-type]  # Optional/union narrowed by earlier validation, not visible to ty
                            all_probs,
                            raw,
                            min_confidence,
                            min_margin,
                            predicted_cl=cl_pred,
                            junction_indel=ji,
                            junction_mapped=jm,
                            abstain_on_junction_indel=abstain_on_junction_indel,
                        )
                if len(sites) > 1:
                    _write_multisite_tags(
                        aln,
                        [int(s_[0]) for s_ in sites],
                        labels,
                        [s_[2] for s_ in sites],
                        raw,
                    )
                n_preds += 1
            bam_out.write(aln)
    else:
        for aln in aln_batch:
            preds = pending.get(aln.query_name)
            if preds:
                preds.sort(key=lambda x: x[0])
                positions_list = [int(p[0]) for p in preds]
                ml_scores = [int(min(255, max(0, round(p[1] * 255)))) for p in preds]
                aln.set_tag("MP", array.array("i", positions_list))
                # `lm`, not `ML`: a lone ML without its MM is not a valid SAM
                # modified-base record, and tools that read ML (modkit,
                # samtools) misparse or reject it (issue #514 S8b). Standard
                # MM/ML is written only when a model declares a mod code (S13).
                aln.set_tag("lm", array.array("B", ml_scores))
                if mod_tags is not None:
                    mod_tags.write(aln, [(int(p[0]), float(p[1])) for p in preds])
                n_preds += 1
            bam_out.write(aln)
    return n_preds


@dataclass
class ModTagWriter:
    """Standard ``MM``/``ML`` for one predict run (#514 S13): the declaration and its counts."""

    anchor: str
    mod_code: str
    mod_base: str
    counts: ModTagCounts = field(default_factory=ModTagCounts)

    @classmethod
    def for_spec(cls, spec: "InferenceSpec") -> "ModTagWriter | None":
        """A writer when the model declares a modification, else ``None``.

        A multiclass model never gets one: ``MM``/``ML`` here is one
        probability per site, the positive class of a binary model.
        """
        if spec.is_multiclass or not (spec.mod_code and spec.mod_canonical_base):
            return None
        from leech.modbase import validate_mod_declaration

        decl = validate_mod_declaration(
            spec.mod_code,
            spec.mod_canonical_base,
            motif=spec.motif,
            motif_offset=spec.motif_offset,
            num_out=spec.num_out,
        )
        assert decl is not None
        return cls(anchor=spec.anchor, mod_code=decl[0], mod_base=decl[1])

    def write(self, aln: pysam.AlignedSegment, sites: list[tuple[int, float]]) -> None:
        set_mod_tags(
            aln,
            sites,
            anchor=self.anchor,
            mod_code=self.mod_code,
            mod_base=self.mod_base,
            counts=self.counts,
        )

    def log_summary(self) -> None:
        logger.info(self.counts.summary())

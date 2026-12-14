"""The shared refinement tally policy (leech.refine_tally)."""

import pytest

from leech.preparation import parallel
from leech.refine_tally import MAX_FAILED_READ_FRACTION, enforce_refine_policy, refine_summary

_KW = {"command": "x", "focus_noun": "focus base", "raise_tail": "R.", "warn_tail": "w."}


def test_constant_reexported_from_parallel():
    assert parallel.MAX_FAILED_READ_FRACTION is MAX_FAILED_READ_FRACTION


def test_summary_empty_is_zero_fraction():
    assert refine_summary(True, 0, 0)["refine_failed_fraction"] == 0.0


def test_policy_noop_when_not_requested_or_no_failures():
    enforce_refine_policy(refine_summary(False, 10, 10), "rust", **_KW)
    enforce_refine_policy(refine_summary(True, 10, 0), "rust", **_KW)


def test_policy_raises_above_threshold_only():
    enforce_refine_policy(refine_summary(True, 10, 5), "rust", **_KW)
    with pytest.raises(RuntimeError, match=r"x failed \[rust\].*6/10.*R\.$"):
        enforce_refine_policy(refine_summary(True, 10, 6), "rust", **_KW)

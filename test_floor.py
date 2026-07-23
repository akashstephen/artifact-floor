"""Tests for the prevalence x reference-noise artifact floor.

The Monte Carlo test is the load-bearing one: it re-derives the closed form by
simulating readers and a model from scratch, so an algebra error in floor.py
cannot pass silently.
"""

from __future__ import annotations

import numpy as np
import pytest

from floor import (
    adjudicated_pair_quality,
    apparent_sensitivity,
    apparent_specificity,
    artifact_floor,
    majority_reference_quality,
    readers_required,
)


def test_perfect_readers_leave_accuracy_untouched():
    """With a flawless reference the apparent value is the true value."""
    se, sp = majority_reference_quality(1.0, 1.0, 3)
    assert (se, sp) == (1.0, 1.0)
    assert apparent_sensitivity(0.87, 0.91, 0.30, 1.0, 1.0) == pytest.approx(0.87)
    assert apparent_specificity(0.87, 0.91, 0.30, 1.0, 1.0) == pytest.approx(0.91)


def test_no_artifact_when_prevalence_matches():
    """The artifact is driven by prevalence DIFFERENCE, not by noise alone."""
    se_ref, sp_ref = majority_reference_quality(0.90, 0.90, 3)
    assert artifact_floor(0.25, 0.25, se_ref, sp_ref) == pytest.approx(0.0, abs=1e-12)


def test_artifact_floor_is_large_at_realistic_settings():
    """A model identical in both groups shows a double-digit apparent gap."""
    se_ref, sp_ref = majority_reference_quality(0.90, 0.90, 3)
    assert artifact_floor(0.30, 0.10, se_ref, sp_ref) > 0.10


def test_condorcet_limit_removes_the_artifact():
    """Independent better-than-chance readers -> floor vanishes as the panel grows."""
    floors = [
        abs(artifact_floor(0.30, 0.10, *majority_reference_quality(0.90, 0.90, k)))
        for k in (1, 3, 9, 25)
    ]
    assert floors == sorted(floors, reverse=True)
    assert floors[-1] < 1e-4


def test_sign_reversal_is_reachable():
    """A model genuinely better for the low-prevalence group can measure worse."""
    se_ref, sp_ref = majority_reference_quality(0.90, 0.90, 3)
    a = apparent_sensitivity(0.90, 0.90, 0.30, se_ref, sp_ref)
    b = apparent_sensitivity(0.98, 0.90, 0.10, se_ref, sp_ref)  # B is 8 points better
    assert (0.90 - 0.98) < 0 < (a - b)


@pytest.mark.parametrize("accuracy", [0.60, 0.75, 0.85, 0.90, 0.95, 0.99])
def test_adjudicated_pair_is_exactly_a_three_way_majority(accuracy):
    """'2 + 1' IS a 3-reader majority vote, not a 2-reader design.

    If the two readers agree, a third could not overturn a 2-of-3 majority; if
    they disagree, the third decides -- which is the majority. So the field
    standard is K=3 evaluated lazily, and inherits K=3's artifact floor.

    An earlier version of this test asserted 2+1 was strictly *worse* than a
    3-way panel. That is false, and it passed anyway on a 1.1e-16 float
    difference. Hence the exact-equality check and the parameter sweep.
    """
    pair = adjudicated_pair_quality(accuracy, accuracy)
    majority = majority_reference_quality(accuracy, accuracy, 3)
    assert pair[0] == pytest.approx(majority[0], abs=1e-12)
    assert pair[1] == pytest.approx(majority[1], abs=1e-12)


def test_adjudication_helps_only_when_the_adjudicator_is_better():
    """A stronger adjudicator is the only way 2+1 beats a 3-way panel."""
    base = majority_reference_quality(0.85, 0.85, 3)[0]
    assert adjudicated_pair_quality(0.85, 0.85, adj_alpha=0.99)[0] > base
    assert adjudicated_pair_quality(0.85, 0.85, adj_alpha=0.60)[0] < base


def test_readers_required_grows_as_the_claim_shrinks():
    kw = dict(prevalence_a=0.30, prevalence_b=0.10, alpha=0.90, beta=0.90)
    assert readers_required(0.15, **kw) < readers_required(0.02, **kw)
    assert readers_required(0.05, alpha=0.50, beta=0.50, prevalence_a=0.3, prevalence_b=0.1) is None


def test_monte_carlo_reproduces_the_closed_form():
    """Simulate readers and model directly; the closed form must match."""
    rng = np.random.default_rng(20260721)
    se_m = sp_m = alpha = beta = 0.90
    readers, n = 3, 400_000

    def simulate(prevalence: float) -> float:
        truth = rng.random(n) < prevalence
        model = np.where(truth, rng.random(n) < se_m, rng.random(n) >= sp_m)
        reads = np.where(truth[:, None], rng.random((n, readers)) < alpha, rng.random((n, readers)) >= beta)
        reference = reads.sum(axis=1) > readers / 2
        return float(model[reference].mean())

    se_ref, sp_ref = majority_reference_quality(alpha, beta, readers)
    for prevalence in (0.30, 0.10):
        expected = apparent_sensitivity(se_m, sp_m, prevalence, se_ref, sp_ref)
        assert simulate(prevalence) == pytest.approx(expected, abs=0.004)

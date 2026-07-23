"""Prevalence x reference-noise artifact in subgroup accuracy comparisons.

When a reference standard is imperfect and disease prevalence differs between
subgroups, the *apparent* sensitivity and specificity differ between those
subgroups even when the evaluated model is identical in both. The mechanism is
established -- Biesheuvel, Irwig & Bossuyt, "Observed differences in diagnostic
test accuracy between patient subgroups: is it real or due to reference standard
misclassification?", Clin Chem 2007;53(10):1725-9 -- but that paper offers
methodological guidance only: it does not quantify the effect, reports no
empirical data, and predates (and never mentions) machine learning, AI, or
algorithmic fairness.

This module quantifies it. The central output is the **artifact floor**: the
subgroup gap a benchmark will report for a model that is *exactly equally good*
in both groups. A reported gap below its own floor carries no information about
the model.

All functions are pure: floats in, floats out, no I/O and no mutation.

Definitions used throughout:

* ``alpha`` -- a single reader's sensitivity, P(read=1 | truly positive)
* ``beta``  -- a single reader's specificity, P(read=0 | truly negative)
* ``se_ref`` / ``sp_ref`` -- sensitivity/specificity of the *constructed*
  reference standard, i.e. of the label the benchmark actually scores against
* apparent (= measured) accuracy -- what a benchmark computes when it treats the
  constructed reference as if it were truth
"""

from __future__ import annotations

from math import comb

#: Reader accuracy below this is worse than a coin flip; majority vote then
#: converges *away* from the truth and the whole framing breaks down.
CHANCE = 0.5


def majority_reference_quality(alpha: float, beta: float, readers: int) -> tuple[float, float]:
    """Sensitivity and specificity of a ``readers``-way majority-vote reference.

    Assumes conditionally independent readers -- the assumption that fails in
    imaging, where readers share image-driven error. Treat the result as a
    best case: correlated error makes the constructed reference worse, never
    better.
    """
    if readers < 1:
        raise ValueError(f"readers must be >= 1, got {readers}")
    needed = readers // 2 + 1
    se = sum(comb(readers, m) * alpha**m * (1 - alpha) ** (readers - m) for m in range(needed, readers + 1))
    sp = sum(comb(readers, m) * beta**m * (1 - beta) ** (readers - m) for m in range(needed, readers + 1))
    return se, sp


def adjudicated_pair_quality(
    alpha: float, beta: float, adj_alpha: float | None = None, adj_beta: float | None = None
) -> tuple[float, float]:
    """Reference quality for the field-standard "2 + 1" design.

    Two readers read independently; a third adjudicates only when they disagree.
    This is the design used by VinDr-Mammo, the CheXpert 1000-study test set,
    and the published VISA recommendation -- and it is what VERITAS implements.

    The algebra collapses: when the adjudicator is as accurate as the readers,
    this is **exactly** a 3-way majority vote. If the two agree, a third reader
    could not overturn a 2-of-3 majority; if they disagree, the third decides.
    So the field standard is K=3 evaluated lazily -- which is precisely the
    just-identified case in latent-class terms: enough readers to estimate the
    reference's own error, never enough to test the assumption behind it.

    It also means agreement between two readers is not evidence of correctness.
    Cases where both err in the same direction are never adjudicated, and that
    error passes into the reference untouched.
    """
    adj_alpha = alpha if adj_alpha is None else adj_alpha
    adj_beta = beta if adj_beta is None else adj_beta
    se = alpha**2 + 2 * alpha * (1 - alpha) * adj_alpha
    sp = beta**2 + 2 * beta * (1 - beta) * adj_beta
    return se, sp


def apparent_sensitivity(
    se_model: float, sp_model: float, prevalence: float, se_ref: float, sp_ref: float
) -> float:
    """P(model positive | reference positive) -- the number a benchmark prints.

    Depends on ``prevalence`` even though true sensitivity does not. That
    dependence is the entire artifact: two subgroups differing only in
    prevalence yield different apparent sensitivity for one identical model.
    """
    joint = prevalence * se_model * se_ref + (1 - prevalence) * (1 - sp_model) * (1 - sp_ref)
    marginal = prevalence * se_ref + (1 - prevalence) * (1 - sp_ref)
    if marginal == 0:
        raise ValueError("no reference-positive cases; apparent sensitivity undefined")
    return joint / marginal


def apparent_specificity(
    se_model: float, sp_model: float, prevalence: float, se_ref: float, sp_ref: float
) -> float:
    """P(model negative | reference negative). Mirror of apparent_sensitivity."""
    joint = prevalence * (1 - se_model) * (1 - se_ref) + (1 - prevalence) * sp_model * sp_ref
    marginal = prevalence * (1 - se_ref) + (1 - prevalence) * sp_ref
    if marginal == 0:
        raise ValueError("no reference-negative cases; apparent specificity undefined")
    return joint / marginal


def artifact_floor(
    prevalence_a: float,
    prevalence_b: float,
    se_ref: float,
    sp_ref: float,
    se_model: float = 0.90,
    sp_model: float = 0.90,
) -> float:
    """Apparent sensitivity gap for a model that is *identical* in both groups.

    This is the noise floor of a subgroup comparison. A benchmark reporting a
    gap smaller than this has measured its own reference standard, not the
    model. Returned signed (group A minus group B).
    """
    a = apparent_sensitivity(se_model, sp_model, prevalence_a, se_ref, sp_ref)
    b = apparent_sensitivity(se_model, sp_model, prevalence_b, se_ref, sp_ref)
    return a - b


def readers_required(
    reported_gap: float,
    prevalence_a: float,
    prevalence_b: float,
    alpha: float,
    beta: float,
    se_model: float = 0.90,
    sp_model: float = 0.90,
    max_readers: int = 199,
) -> int | None:
    """Smallest odd panel size whose artifact floor falls below ``reported_gap``.

    The operational question this module exists to answer: *how many readers
    per case does a study need before a subgroup gap of this size means
    anything?* Returns None if no panel up to ``max_readers`` suffices, which
    happens when readers are barely better than chance.
    """
    if alpha <= CHANCE or beta <= CHANCE:
        return None
    for readers in range(1, max_readers + 1, 2):
        se_ref, sp_ref = majority_reference_quality(alpha, beta, readers)
        floor = artifact_floor(prevalence_a, prevalence_b, se_ref, sp_ref, se_model, sp_model)
        if abs(floor) < abs(reported_gap):
            return readers
    return None

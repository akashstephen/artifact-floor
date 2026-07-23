"""Estimate reader accuracy from LIDC-IDRI, and test the assumption behind it.

Four radiologists, 1016 scans, one binary question: is there a nodule >= 3 mm?
That gives a 2^4 = 16-cell response table -- 15 free cells against 9 parameters
(prevalence, plus a sensitivity and a specificity per reader), leaving
**6 degrees of freedom**. K=4 is the smallest panel where the conditional-
independence assumption can be tested rather than assumed, which is why this
dataset is worth the trouble.

Two outputs:

1. Measured reader sensitivity/specificity, so the artifact floor in floor.py
   stops being a parameter someone guessed and becomes a number from real
   radiologists on a real task.
2. A goodness-of-fit test of conditional independence.

On (2), state the caveat before the number: LIDC used a two-phase protocol --
a blinded read, then an unblinded revision in which each radiologist saw the
other three's anonymised marks. The released annotations are the phase-2 ones.
So the reads are dependent *by protocol design*, and a rejection here is not a
discovery about radiologists. It is a demonstration that the canonical public
multi-reader dataset violates the assumption that every latent-class treatment
of it requires -- including every consensus label built from it.
"""

from __future__ import annotations

import csv
import itertools
import sys
from pathlib import Path

import numpy as np
from scipy import stats

from floor import artifact_floor, majority_reference_quality

READS = Path(__file__).parent / "data" / "lidc_reads.csv"
READERS = 4


def load_pattern_counts() -> tuple[np.ndarray, np.ndarray]:
    """Return (patterns, counts) over the 2^K response table."""
    rows = []
    with READS.open() as handle:
        for row in csv.DictReader(handle):
            rows.append([int(row[f"r{i}_positive"]) for i in range(1, READERS + 1)])
    observed = np.array(rows, dtype=int)
    patterns = np.array(list(itertools.product([0, 1], repeat=READERS)), dtype=int)
    counts = np.array([(observed == p).all(axis=1).sum() for p in patterns], dtype=float)
    return patterns, counts


def fit_latent_class(
    patterns: np.ndarray, counts: np.ndarray, seed: int = 0, iterations: int = 4000
) -> dict:
    """EM for a two-class model with conditionally independent readers."""
    rng = np.random.default_rng(seed)
    prevalence = 0.5
    # Break symmetry: class 1 is initialised as the more sensitive class so the
    # label switching inherent to mixtures resolves the same way every run.
    sens = rng.uniform(0.70, 0.95, READERS)
    spec = rng.uniform(0.70, 0.95, READERS)

    def pattern_likelihoods(sens: np.ndarray, spec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pos = np.prod(np.where(patterns == 1, sens, 1 - sens), axis=1)
        neg = np.prod(np.where(patterns == 1, 1 - spec, spec), axis=1)
        return pos, neg

    for _ in range(iterations):
        pos, neg = pattern_likelihoods(sens, spec)
        joint_pos = prevalence * pos
        joint_neg = (1 - prevalence) * neg
        total = joint_pos + joint_neg
        responsibility = np.divide(joint_pos, total, out=np.zeros_like(total), where=total > 0)

        weight_pos = counts * responsibility
        weight_neg = counts * (1 - responsibility)
        prevalence = weight_pos.sum() / counts.sum()
        for j in range(READERS):
            marked = patterns[:, j] == 1
            sens[j] = weight_pos[marked].sum() / max(weight_pos.sum(), 1e-12)
            spec[j] = weight_neg[~marked].sum() / max(weight_neg.sum(), 1e-12)

    pos, neg = pattern_likelihoods(sens, spec)
    expected = counts.sum() * (prevalence * pos + (1 - prevalence) * neg)
    return {"prevalence": prevalence, "sens": sens, "spec": spec, "expected": expected}


def goodness_of_fit(counts: np.ndarray, expected: np.ndarray, n_params: int = 9) -> dict:
    """Likelihood-ratio G^2 against the saturated table."""
    mask = counts > 0
    g2 = 2 * np.sum(counts[mask] * np.log(counts[mask] / expected[mask]))
    df = len(counts) - 1 - n_params
    return {"g2": g2, "df": df, "p": float(stats.chi2.sf(g2, df))}


def bootstrap_pvalue(
    patterns: np.ndarray, expected: np.ndarray, observed_g2: float, draws: int = 2000
) -> dict:
    """Parametric bootstrap null for G^2.

    The chi-square reference for G^2 is asymptotic and unreliable on sparse
    tables. Simulating from the fitted model and refitting each replicate gives
    a null that holds regardless. Reported alongside the asymptotic p so the two
    can be compared rather than one being taken on faith.
    """
    rng = np.random.default_rng(7)
    n = int(expected.sum())
    probabilities = expected / expected.sum()
    null = np.empty(draws)
    for i in range(draws):
        simulated = rng.multinomial(n, probabilities).astype(float)
        refit = min(
            (fit_latent_class(patterns, simulated, seed=s, iterations=600) for s in range(3)),
            key=lambda f: goodness_of_fit(simulated, f["expected"])["g2"],
        )
        null[i] = goodness_of_fit(simulated, refit["expected"])["g2"]
    exceeded = int((null >= observed_g2).sum())
    return {
        "median": float(np.median(null)),
        "p95": float(np.percentile(null, 95)),
        "exceeded": exceeded,
        "draws": draws,
        "p": (1 + exceeded) / (draws + 1),
    }


def main() -> None:
    patterns, counts = load_pattern_counts()
    n = int(counts.sum())

    best = min(
        (fit_latent_class(patterns, counts, seed=s) for s in range(12)),
        key=lambda f: goodness_of_fit(counts, f["expected"])["g2"],
    )
    fit = goodness_of_fit(counts, best["expected"])

    print("=" * 70)
    print(f"LIDC-IDRI  --  {n} scans, {READERS} radiologists, 'nodule >= 3 mm present?'")
    print("=" * 70)
    print(f"estimated prevalence .......... {best['prevalence']:.3f}")
    print(f"{'reader':>8} {'sensitivity':>13} {'specificity':>13}")
    for j in range(READERS):
        print(f"{j + 1:>8} {best['sens'][j]:>13.3f} {best['spec'][j]:>13.3f}")
    mean_sens = float(best["sens"].mean())
    mean_spec = float(best["spec"].mean())
    print(f"{'mean':>8} {mean_sens:>13.3f} {mean_spec:>13.3f}")

    print("\n" + "=" * 70)
    print("TEST OF CONDITIONAL INDEPENDENCE (the assumption, not an output)")
    print("=" * 70)
    print(f"G^2 = {fit['g2']:.1f} on {fit['df']} df,  asymptotic p = {fit['p']:.3g}")
    smallest = best["expected"].min()
    print(f"smallest expected cell count = {smallest:.2f} (cells < 5: "
          f"{int((best['expected'] < 5).sum())}/16)")
    if "--bootstrap" in sys.argv:
        boot = bootstrap_pvalue(patterns, best["expected"], fit["g2"])
        print(f"parametric bootstrap null: median {boot['median']:.1f}, "
              f"95th pct {boot['p95']:.1f}")
        print(f"  observed G^2 exceeded in {boot['exceeded']}/{boot['draws']} null draws "
              f"-> p <= {boot['p']:.4f}")
    else:
        print("(re-run with --bootstrap for the distribution-free null; ~4 min)")
    verdict = "REJECTED" if fit["p"] < 0.05 else "not rejected"
    print(f"conditional independence: {verdict}")
    print("\nCaveat stated before the conclusion: LIDC's phase-2 reads were made")
    print("with the other radiologists' marks visible, so dependence is expected")
    print("by design. The point is not that radiologists correlate -- it is that")
    print("the canonical public multi-reader dataset violates the assumption that")
    print("every consensus label built from it silently relies on.")

    print("\n" + "=" * 70)
    print("ARTIFACT FLOOR AT MEASURED READER ACCURACY (no longer a guess)")
    print("=" * 70)
    se_ref, sp_ref = majority_reference_quality(mean_sens, mean_spec, 3)
    print(f"3-reader majority reference: se={se_ref:.4f}  sp={sp_ref:.4f}")
    print(f"{'prevalence contrast':>22} {'artifact floor':>16}")
    for high, low in ((0.30, 0.10), (0.20, 0.10), (0.15, 0.10)):
        floor = artifact_floor(high, low, se_ref, sp_ref)
        print(f"{f'{high:.0%} vs {low:.0%}':>22} {floor:>16.4f}")
    print("\nA model identical in both subgroups, scored against a reference built")
    print("by three radiologists of the accuracy measured above.")


if __name__ == "__main__":
    main()

"""Headline numbers for the prevalence x reference-noise artifact.

Run: ../../backend/.venv/bin/python results.py
"""

from __future__ import annotations

import numpy as np

from floor import (
    adjudicated_pair_quality,
    artifact_floor,
    majority_reference_quality,
    readers_required,
)

RULE = "=" * 74


def field_standard_table() -> None:
    print(RULE)
    print("1. THE FIELD-STANDARD DESIGN: two readers + adjudication on disagreement")
    print("   (VinDr-Mammo, the CheXpert 1000-study test set, the published VISA")
    print("    protocol, and what VERITAS itself implements.)")
    print("   Algebraically identical to a 3-reader majority vote -- see floor.py.")
    print(RULE)
    print(f"{'reader acc':>11} {'se_ref':>8}   artifact floor, by prevalence contrast")
    print(f"{'':>11} {'':>8} {'30% vs 10%':>14} {'20% vs 10%':>14} {'15% vs 10%':>14}")
    for accuracy in (0.95, 0.90, 0.85, 0.80, 0.75):
        se_ref, sp_ref = adjudicated_pair_quality(accuracy, accuracy)
        floors = [artifact_floor(a, 0.10, se_ref, sp_ref) for a in (0.30, 0.20, 0.15)]
        cells = " ".join(f"{f:>14.4f}" for f in floors)
        print(f"{accuracy:>11.2f} {se_ref:>8.4f} {cells}")


def readers_required_table() -> None:
    print(f"\n{RULE}")
    print("2. HOW MANY READERS BEFORE A REPORTED GAP MEANS ANYTHING?")
    print("   Smallest odd panel whose artifact floor falls below the reported gap.")
    print("   Prevalence 30% vs 10%; conditionally independent readers -- the BEST")
    print("   case, since shared image-driven error only makes the floor worse.")
    print(RULE)
    accuracies = (0.95, 0.90, 0.85, 0.80)
    header = " ".join(f"{'acc=' + format(a, '.2f'):>10}" for a in accuracies)
    print(f"{'reported gap':>13} {header}")
    for gap in (0.20, 0.15, 0.10, 0.05, 0.02, 0.01):
        cells = []
        for accuracy in accuracies:
            needed = readers_required(gap, 0.30, 0.10, accuracy, accuracy)
            cells.append("none" if needed is None else str(needed))
        print(f"{gap:>13.2f} " + " ".join(f"{c:>10}" for c in cells))


def variance_versus_bias() -> None:
    print(f"\n{RULE}")
    print("3. WHAT MORE CASES BUY YOU (nothing that matters)")
    print(RULE)
    se_ref, sp_ref = majority_reference_quality(0.90, 0.90, 3)
    floor = artifact_floor(0.30, 0.10, se_ref, sp_ref)
    print("   3-reader panel, readers 90% accurate, prevalence 30% vs 10%")
    print("   true subgroup gap ............ 0.0000")
    print(f"   closed-form apparent gap ..... {floor:.4f}   <- independent of n")

    rng = np.random.default_rng(20260721)

    def measured_gap(n: int, repeats: int = 60) -> tuple[float, float]:
        draws = []
        for _ in range(repeats):
            per_group = []
            for prevalence in (0.30, 0.10):
                truth = rng.random(n) < prevalence
                model = np.where(truth, rng.random(n) < 0.90, rng.random(n) >= 0.90)
                reads = np.where(
                    truth[:, None], rng.random((n, 3)) < 0.90, rng.random((n, 3)) >= 0.90
                )
                reference = reads.sum(axis=1) > 1.5
                per_group.append(model[reference].mean())
            draws.append(per_group[0] - per_group[1])
        return float(np.mean(draws)), 1.96 * float(np.std(draws))

    for n in (500, 200_000):
        mean, half_width = measured_gap(n)
        print(f"   n={n:<9,} measured {mean:.4f}   95% CI half-width {half_width:.4f}")
    print("\n   The interval tightens 19-fold around a number that is not the answer.")


if __name__ == "__main__":
    field_standard_table()
    readers_required_table()
    variance_versus_bias()

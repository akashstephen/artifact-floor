"""Emit SVG polyline coordinates for the artifact-floor decay figure.

Kept so the figure in the write-up can be regenerated rather than trusted.
"""

from floor import artifact_floor, majority_reference_quality

WIDTH, HEIGHT = 640, 300
LEFT, RIGHT, TOP, BOTTOM = 52, 16, 16, 38
PANELS = list(range(1, 22, 2))
Y_MAX = 0.30


def px(readers: int) -> float:
    return LEFT + (readers - 1) / 20 * (WIDTH - LEFT - RIGHT)


def py(value: float) -> float:
    return TOP + (1 - min(value, Y_MAX) / Y_MAX) * (HEIGHT - TOP - BOTTOM)


if __name__ == "__main__":
    for accuracy in (0.85, 0.90, 0.95):
        points = []
        for readers in PANELS:
            se_ref, sp_ref = majority_reference_quality(accuracy, accuracy, readers)
            points.append(f"{px(readers):.1f},{py(abs(artifact_floor(0.30, 0.10, se_ref, sp_ref))):.1f}")
        print(f'acc{int(accuracy * 100)} = "{" ".join(points)}"')
    print("# gridlines:", " ".join(f"{v}:{py(v):.1f}" for v in (0, 0.05, 0.10, 0.20, 0.30)))

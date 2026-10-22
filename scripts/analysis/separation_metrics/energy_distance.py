import numpy as np

from scripts.analysis.separation_metrics.base import PairData, SeparationMetric


def _chordal_distances(
    a: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    # ||u - v|| = sqrt(2 - 2 u·v) for unit vectors; float64 avoids
    # cancellation for near-identical vectors
    dots = a.astype(np.float64) @ b.astype(np.float64).T
    return np.sqrt(np.clip(2.0 - 2.0 * dots, 0.0, None))


def compute(
    data: PairData,
    rng: np.random.Generator,  # ruff: ignore[unused-function-argument]
) -> float:
    """Unbiased (U-statistic) energy distance between the two classes, with
    chordal distance as the base metric:
    2 E d(X, Y) - E d(X, X') - E d(Y, Y'), within-class terms over distinct
    pairs only.
    """
    x = data.embeddings[data.labels == 0]
    y = data.embeddings[data.labels == 1]
    n, m = len(x), len(y)
    if n < 2 or m < 2:
        raise ValueError("Energy distance needs at least 2 tokens per class")
    between = _chordal_distances(x, y).mean()
    # Diagonals are 0, so the sums run over distinct pairs only
    within_x = _chordal_distances(x, x).sum() / (n * (n - 1))
    within_y = _chordal_distances(y, y).sum() / (m * (m - 1))
    return float(2.0 * between - within_x - within_y)


SMETRIC = SeparationMetric(
    name="energy",
    label="Energy distance",
    description=(
        "Energy distance (unbiased U-statistic, chordal base distance); "
        "within-language comparisons only"
    ),
    compute=compute,
    chance_level=None,
)

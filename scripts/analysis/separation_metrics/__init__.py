"""Separation metrics, one module each. A module defines
`compute(data: PairData, rng: np.random.Generator) -> float` and a
`SMETRIC = SeparationMetric(...)`; registering it below makes it available to
`run_separation_metrics.py --metric <name>`.
"""

from scripts.analysis.separation_metrics import (
    dowker_rips_distance,
    energy_distance,
    knn_purity,
    linear_separability,
)
from scripts.analysis.separation_metrics.base import PairData, SeparationMetric

SEPARATION_METRICS: dict[str, SeparationMetric] = {  # ruff: ignore[non-empty-init-module]
    metric.name: metric
    for metric in (
        linear_separability.SMETRIC,
        knn_purity.SMETRIC,
        energy_distance.SMETRIC,
        dowker_rips_distance.SMETRIC,
    )
}

__all__ = ["SEPARATION_METRICS", "PairData", "SeparationMetric"]

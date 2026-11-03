import numpy as np
from drc import DowkerRipsComplex

from scripts.analysis.separation_metrics.base import PairData, SeparationMetric


def compute(
    data: PairData,
    rng: np.random.Generator,  # ruff: ignore[unused-function-argument]
) -> float:
    # TODO: write dosctring
    x, labels = data.embeddings, data.labels
    vertices, witnesses = x[labels == 0], x[labels == 1]
    drc = DowkerRipsComplex(
        max_dimension=0,
        metric="cosine",
        swap=True,
    )
    persistence_zero_dim = drc.fit_transform([vertices, witnesses])[0]
    births = persistence_zero_dim[:, 0]
    return float(np.mean(births))


SMETRIC = SeparationMetric(
    name="dowker_rips_distance",
    label="Dowker-Rips distance",
    description=(
        "Dowker-Rips distance: average birth time in a Dowker-Rips "
        "persistence diagram, computed from the two class point clouds"
    ),
    compute=compute,
    chance_level=None,
)

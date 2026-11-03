from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PairData:
    """The tokens of one class pair (e.g. ADJ vs. NOUN) in one subsample and
    layer: the input of every separation metric.
    """

    # (n, hidden_size) float32, mean-centred and L2-normalized
    embeddings: np.ndarray
    # (n,) 0 for tokens of the pair's first class, 1 for the second
    labels: np.ndarray
    # (n,) normalized word form (word type) of each token
    forms: np.ndarray
    # (n,) id of the sentence each token comes from
    sentence_ids: np.ndarray


@dataclass(frozen=True)
class SeparationMetric:
    """A separation metric. `compute` maps one class pair to a scalar; `rng`
    is a generator reserved for this metric, class pair and subsample (the
    same for all layers, so e.g. cross-validation folds are identical across
    layers). Deterministic metrics ignore it.
    """

    # Identifier in output paths and tables
    name: str
    # Short human-readable name, e.g. for axis titles
    label: str
    description: str
    compute: Callable[[PairData, np.random.Generator], float]
    # Value expected for unseparated classes, if known (e.g. 0.5 for a
    # balanced accuracy); None if it depends on the geometry
    chance_level: float | None
    # Theoretical (lower, upper) bounds of the value, if any (e.g. (0, 1) for
    # an accuracy); together with chance_level, fixes the plotted y-range
    bounds: tuple[float, float] | None = None

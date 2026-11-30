import numpy as np

from scripts.analysis.separation_metrics.base import PairData, SeparationMetric

NUM_NEIGHBOURS = 10


def admissible_neighbours(
    data: PairData,
    num_neighbours: int,
) -> np.ndarray:
    """Indices (2N x k, unordered within a row) of each token's k nearest
    neighbours (chordal distance) among the pair's tokens, excluding tokens
    of the same word type (including the token itself) and from the same
    sentence.
    """
    x = data.embeddings
    # On L2-normalized vectors, chordal distance is monotone in the dot
    # product, so the nearest neighbours are those with the largest one
    similarity = x @ x.T
    excluded = (data.forms[:, None] == data.forms[None, :]) | (
        data.sentence_ids[:, None] == data.sentence_ids[None, :]
    )
    similarity[excluded] = -np.inf
    n_candidates = (~excluded).sum(axis=1)
    if n_candidates.min() < num_neighbours:
        raise ValueError(
            f"A token has only {n_candidates.min()} admissible neighbours, "
            f"fewer than k = {num_neighbours}"
        )
    return np.argpartition(-similarity, num_neighbours - 1, axis=1)[
        :, :num_neighbours
    ]


def compute(
    data: PairData,
    rng: np.random.Generator,  # ruff: ignore[unused-function-argument]
) -> float:
    """Mean share, over all tokens of the pair, of a token's k nearest
    neighbours (see `admissible_neighbours`) that belong to its class.
    """
    neighbours = admissible_neighbours(data, NUM_NEIGHBOURS)
    same_class = data.labels[neighbours] == data.labels[:, None]
    return float(same_class.mean())


SMETRIC = SeparationMetric(
    name="knn_purity",
    label="Neighborhood purity",
    description=(
        f"kNN purity: share of a token's {NUM_NEIGHBOURS} nearest neighbours "
        "of its own class (other word types and sentences only)"
    ),
    compute=compute,
    chance_level=0.5,
    bounds=(0.0, 1.0),
)

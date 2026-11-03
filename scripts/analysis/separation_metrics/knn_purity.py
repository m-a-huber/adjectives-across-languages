import numpy as np

from scripts.analysis.separation_metrics.base import PairData, SeparationMetric

NUM_NEIGHBOURS = 10


def compute(
    data: PairData,
    rng: np.random.Generator,  # ruff: ignore[unused-function-argument]
) -> float:
    """Mean share, over all tokens of the pair, of a token's k nearest
    neighbours (chordal distance) that belong to its class. Neighbours are
    searched among the pair's tokens only, excluding tokens of the same word
    type (including the token itself) and from the same sentence.
    """
    x, labels = data.embeddings, data.labels
    # On L2-normalized vectors, chordal distance is monotone in the dot
    # product, so the nearest neighbours are those with the largest one
    similarity = x @ x.T
    excluded = (data.forms[:, None] == data.forms[None, :]) | (
        data.sentence_ids[:, None] == data.sentence_ids[None, :]
    )
    similarity[excluded] = -np.inf
    n_candidates = (~excluded).sum(axis=1)
    if n_candidates.min() < NUM_NEIGHBOURS:
        raise ValueError(
            f"A token has only {n_candidates.min()} admissible neighbours, "
            f"fewer than k = {NUM_NEIGHBOURS}"
        )
    neighbours = np.argpartition(-similarity, NUM_NEIGHBOURS - 1, axis=1)[
        :, :NUM_NEIGHBOURS
    ]
    same_class = labels[neighbours] == labels[:, None]
    return float(same_class.mean())


SMETRIC = SeparationMetric(
    name="knn_purity",
    label="kNN purity",
    description=(
        f"kNN purity: share of a token's {NUM_NEIGHBOURS} nearest neighbours "
        "of its own class (other word types and sentences only)"
    ),
    compute=compute,
    chance_level=0.5,
    bounds=(0.0, 1.0),
)

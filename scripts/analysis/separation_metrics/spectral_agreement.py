import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score

from scripts.analysis.separation_metrics.base import PairData, SeparationMetric
from scripts.analysis.separation_metrics.knn_purity import (
    NUM_NEIGHBOURS,
    admissible_neighbours,
)

# One cluster per class of the pair
NUM_CLUSTERS = 2


def knn_graph(
    data: PairData,
) -> csr_matrix:
    """Symmetrized kNN connectivity graph over the pair's tokens, built from
    the same admissible neighbours as kNN purity (k = NUM_NEIGHBOURS, no
    edges between tokens of the same word type or sentence). Edge weight 1
    if the neighbour relation holds in both directions, 1/2 if in one.
    """
    n = len(data.labels)
    neighbours = admissible_neighbours(data, NUM_NEIGHBOURS)
    rows = np.repeat(np.arange(n), NUM_NEIGHBOURS)
    adjacency = csr_matrix(
        (np.ones(rows.size), (rows, neighbours.ravel())), shape=(n, n)
    )
    return 0.5 * (adjacency + adjacency.T)


def compute(
    data: PairData,
    rng: np.random.Generator,
) -> float:
    """Adjusted Rand index between the class labels and a spectral
    partition (normalized cut, k = 2) of the pair's kNN graph. Like k-means
    agreement, the labels are not used to find the partition; unlike it, the
    value is high if the class boundary is the weakest bottleneck of the
    neighbourhood graph rather than the split of largest variance.
    """
    graph = knn_graph(data)
    num_components, _ = connected_components(graph, directed=False)
    if num_components > 1:
        raise ValueError(
            f"kNN graph has {num_components} connected components; the "
            "spectral partition would follow them"
        )
    clustering = SpectralClustering(
        n_clusters=NUM_CLUSTERS,
        affinity="precomputed",
        # Deterministic given the embedding, unlike k-means label assignment
        assign_labels="cluster_qr",
        # Starting vector of the eigensolver
        random_state=int(rng.integers(2**31 - 1)),
    )
    clusters = clustering.fit_predict(graph)
    return float(adjusted_rand_score(data.labels, clusters))


SMETRIC = SeparationMetric(
    name="spectral_ari",
    label="spectral agreement (ARI)",
    description=(
        "spectral agreement: adjusted Rand index between the class labels and "
        f"a normalized-cut partition (k = {NUM_CLUSTERS}) of the "
        f"{NUM_NEIGHBOURS}-NN graph (other word types and sentences only)"
    ),
    compute=compute,
    chance_level=0.0,
    # The ARI of two partitions is at least -0.5
    bounds=(-0.5, 1.0),
)

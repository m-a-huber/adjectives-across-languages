import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from scripts.analysis.separation_metrics.base import PairData, SeparationMetric

# One cluster per class of the pair
NUM_CLUSTERS = 2
# Restarts from k-means++ seeds; the partition with the lowest inertia wins
NUM_INIT = 10


def compute(
    data: PairData,
    rng: np.random.Generator,
) -> float:
    """Adjusted Rand index between the class labels and a k-means partition
    (k = 2) of the pair's tokens. Unlike the other metrics, the labels are
    not used to find the partition: the value is high only if the class
    boundary is the dominant split of the point cloud. On the L2-normalized
    embeddings, Euclidean k-means is close to clustering by chordal (cosine)
    distance.
    """
    kmeans = KMeans(
        n_clusters=NUM_CLUSTERS,
        n_init=NUM_INIT,
        random_state=int(rng.integers(2**31 - 1)),
    )
    clusters = kmeans.fit_predict(data.embeddings.astype(np.float64))
    return float(adjusted_rand_score(data.labels, clusters))


SMETRIC = SeparationMetric(
    name="kmeans_ari",
    label="k-means agreement (ARI)",
    description=(
        "k-means agreement: adjusted Rand index between the class labels "
        f"and an unsupervised k-means partition (k = {NUM_CLUSTERS})"
    ),
    compute=compute,
    chance_level=0.0,
    # The ARI of two partitions is at least -0.5
    bounds=(-0.5, 1.0),
)

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedGroupKFold

from scripts.analysis.separation_metrics.base import PairData, SeparationMetric

# Type-disjoint outer folds (held-out accuracy) and inner folds (choice of
# the regularization strength)
NUM_FOLDS = 5
NUM_INNER_FOLDS = 3
C_GRID = np.logspace(-4, 2, 7)
MAX_ITER = 1000


def _random_state(
    rng: np.random.Generator,
) -> int:
    return int(rng.integers(2**31 - 1))


def compute(
    data: PairData,
    rng: np.random.Generator,
) -> float:
    """Mean held-out accuracy of an L2-regularized logistic regression over
    type-disjoint, class-stratified folds; C is chosen by type-disjoint inner
    cross-validation on each training split.
    """
    x, y, groups = data.embeddings, data.labels, data.forms
    outer = StratifiedGroupKFold(
        n_splits=NUM_FOLDS, shuffle=True, random_state=_random_state(rng)
    )
    accuracies = []
    for train, test in outer.split(x, y, groups):
        inner = StratifiedGroupKFold(
            n_splits=NUM_INNER_FOLDS,
            shuffle=True,
            random_state=_random_state(rng),
        )
        inner_splits = list(inner.split(x[train], y[train], groups[train]))
        classifier = LogisticRegressionCV(
            Cs=C_GRID,
            cv=inner_splits,
            penalty="l2",
            solver="lbfgs",
            max_iter=MAX_ITER,
            scoring="accuracy",
        )
        with warnings.catch_warnings():
            # Weakly regularized fits on (nearly) separable training data
            # converge slowly; they are rarely selected and only affect C
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            classifier.fit(x[train], y[train])
        accuracies.append(classifier.score(x[test], y[test]))
    return float(np.mean(accuracies))


SMETRIC = SeparationMetric(
    name="linsep",
    label="Linear separability",
    description=(
        "Linear separability: held-out accuracy of L2 logistic regression "
        "on type-disjoint folds"
    ),
    compute=compute,
    chance_level=0.5,
    bounds=(0.0, 1.0),
)

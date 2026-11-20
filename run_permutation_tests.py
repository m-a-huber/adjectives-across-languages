import argparse

from config import (
    ADMISSIBLE_LANGS,
    CORPUS_SIZE,
    MIN_FREQ,
    NUM_PERMUTATIONS,
    NUM_SUBSAMPLES,
    PERMUTATION_NUM_SUBSAMPLES,
    SEEDS,
    SUBSAMPLE_SIZE,
    TYPE_CAP,
    W2V_ARCHITECTURES,
)
from scripts.analysis.permutation_test import compute_permutation_metrics
from scripts.utils.model_setup import MODEL_FAMILIES, make_setup


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compute the tested separation metrics (spectral ARI, linear "
            "separability, kNN purity) on subsamples drawn after permuting "
            "the word types' class labels, for all class pairs and tested "
            "layers of one model (permutation tests against chance)"
        )
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=MODEL_FAMILIES,
        default="modernbert",
        help="Model family",
    )
    parser.add_argument(
        "--arch",
        type=str,
        choices=W2V_ARCHITECTURES,
        default=None,
        help="word2vec architecture (word2vec only)",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=None,
        help="word2vec context-window size (word2vec only)",
    )
    parser.add_argument(
        "--lang",
        type=str,
        choices=ADMISSIBLE_LANGS,
        required=True,
        help="Language of the model and probe data",
    )
    parser.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
        required=True,
        help="Master seed of the repetition",
    )
    parser.add_argument(
        "--num-permutations",
        type=int,
        default=NUM_PERMUTATIONS,
        help="Number of permutations (B)",
    )
    parser.add_argument(
        "--num-subsamples",
        type=int,
        default=PERMUTATION_NUM_SUBSAMPLES,
        help="Permuted subsamples per permutation and seed (S)",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Parallel worker processes (-1: all cores)",
    )
    parser.add_argument(
        "-o",
        "--overwrite",
        action="store_true",
        help="Overwrite existing results",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Verbose output",
    )
    return parser.parse_args()


def main(args):
    setup = make_setup(
        family=args.model,
        corpus_size=CORPUS_SIZE,
        min_freq=MIN_FREQ,
        num_epochs=None,
        subsample_size=SUBSAMPLE_SIZE,
        type_cap=TYPE_CAP,
        num_subsamples=NUM_SUBSAMPLES,
        arch=args.arch,
        window=args.window,
    )
    compute_permutation_metrics(
        setup=setup,
        lang=args.lang,
        seed=args.seed,
        num_permutations=args.num_permutations,
        num_subsamples=args.num_subsamples,
        n_jobs=args.n_jobs,
        overwrite=args.overwrite,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main(parse_args())

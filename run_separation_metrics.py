import argparse

from config import (
    ADMISSIBLE_LANGS,
    CORPUS_SIZE,
    MIN_FREQ,
    NUM_SUBSAMPLES,
    SEEDS,
    SUBSAMPLE_SIZE,
    TYPE_CAP,
    W2V_ARCHITECTURES,
)
from scripts.analysis.separation_metrics import SEPARATION_METRICS
from scripts.analysis.sm_computation import compute_separation_metric
from scripts.utils.model_setup import MODEL_FAMILIES, make_setup


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compute one separation metric for all probe sets, class pairs, "
            "layers and subsamples of one model"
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
        "--metric",
        type=str,
        choices=list(SEPARATION_METRICS),
        required=True,
        help="; ".join(
            f"{name}: {metric.description}"
            for name, metric in SEPARATION_METRICS.items()
        ),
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
        "--epoch",
        type=int,
        default=None,
        help=(
            "Use the intermediate model after this epoch (robustness check; "
            "default: the final model)"
        ),
    )
    parser.add_argument(
        "--corpus-size",
        type=int,
        default=CORPUS_SIZE,
        help="Training corpus size of the model (number of tokens)",
    )
    parser.add_argument(
        "--min-freq",
        type=int,
        default=MIN_FREQ,
        help="Minimum frequency of the model's tokenizer",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=None,
        help=(
            "Number of epochs the model was trained for (default: "
            "the model family's configured number)"
        ),
    )
    parser.add_argument(
        "--subsample-size",
        type=int,
        default=SUBSAMPLE_SIZE,
        help="Tokens per class in each subsample (N)",
    )
    parser.add_argument(
        "--type-cap",
        type=int,
        default=TYPE_CAP,
        help="Maximum occurrences per word type in the sampling pool (c)",
    )
    parser.add_argument(
        "--num-subsamples",
        type=int,
        default=NUM_SUBSAMPLES,
        help="Number of subsamples (R)",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help=(
            "Parallel worker processes over class pairs and subsamples "
            "(-1: all cores; results don't depend on it)"
        ),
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
        corpus_size=args.corpus_size,
        min_freq=args.min_freq,
        num_epochs=args.num_epochs,
        subsample_size=args.subsample_size,
        type_cap=args.type_cap,
        num_subsamples=args.num_subsamples,
        arch=args.arch,
        window=args.window,
    )
    compute_separation_metric(
        metric_name=args.metric,
        setup=setup,
        lang=args.lang,
        seed=args.seed,
        epoch=args.epoch,
        n_jobs=args.n_jobs,
        overwrite=args.overwrite,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    args = parse_args()
    main(args)

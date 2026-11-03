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
from scripts.analysis.subsampling import make_subsamples
from scripts.utils.model_setup import MODEL_FAMILIES, make_setup


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Draw the stratified, type-capped subsamples of one repetition "
            "(language and seed) from the extracted target metadata"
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
        help="Language of the probe data",
    )
    parser.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
        required=True,
        help="Master seed of the repetition",
    )
    parser.add_argument(
        "--corpus-size",
        type=int,
        default=CORPUS_SIZE,
        help="Training corpus size of the models (number of tokens)",
    )
    parser.add_argument(
        "--min-freq",
        type=int,
        default=MIN_FREQ,
        help="Minimum frequency of the models' tokenizer",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=None,
        help=(
            "Number of epochs the models were trained for (default: "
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
        "-o",
        "--overwrite",
        action="store_true",
        help="Overwrite existing subsamples",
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
    make_subsamples(
        setup=setup,
        lang=args.lang,
        seed=args.seed,
        overwrite=args.overwrite,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    args = parse_args()
    main(args)

import argparse

from config import (
    ADMISSIBLE_LANGS,
    CORPUS_SIZE,
    MIN_FREQ,
    NUM_EPOCHS,
    NUM_SUBSAMPLES,
    SEEDS,
    SUBSAMPLE_SIZE,
    TYPE_CAP,
)
from scripts.analysis.subsampling import make_subsamples


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Draw the stratified, type-capped subsamples of one repetition "
            "(language and seed) from the extracted target metadata"
        )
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
        default=NUM_EPOCHS,
        help="Number of epochs the models were trained for",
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
    make_subsamples(
        lang=args.lang,
        corpus_size=args.corpus_size,
        min_freq=args.min_freq,
        num_epochs=args.num_epochs,
        seed=args.seed,
        subsample_size=args.subsample_size,
        type_cap=args.type_cap,
        num_subsamples=args.num_subsamples,
        overwrite=args.overwrite,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    args = parse_args()
    main(args)

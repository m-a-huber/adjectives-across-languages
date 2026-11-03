import argparse

from config import (
    ADMISSIBLE_LANGS,
    CORPUS_SIZE,
    MIN_FREQ,
    SEEDS,
    W2V_ARCHITECTURES,
    W2V_NUM_EPOCHS,
)
from scripts.probing.word2vec_extraction import extract_w2v_embeddings


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Look up the static vectors of the target tokens of a language's "
            "probe data in one word2vec model, plus centering statistics"
        )
    )
    parser.add_argument(
        "--lang",
        type=str,
        choices=ADMISSIBLE_LANGS,
        required=True,
        help="Language of the model and probe data",
    )
    parser.add_argument(
        "--arch",
        type=str,
        choices=W2V_ARCHITECTURES,
        required=True,
        help="Architecture of the model",
    )
    parser.add_argument(
        "--window",
        type=int,
        required=True,
        help="Context-window size of the model",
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
        help="Training corpus size of the model (number of tokens)",
    )
    parser.add_argument(
        "--min-freq",
        type=int,
        default=MIN_FREQ,
        help="Minimum frequency of the tokenizer whose vocabulary is used",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=W2V_NUM_EPOCHS,
        help="Number of epochs the model was trained for",
    )
    parser.add_argument(
        "--epoch",
        type=int,
        default=None,
        help=(
            "Use the separate shorter run with this many epochs (robustness "
            "check; default: the --num-epochs model)"
        ),
    )
    parser.add_argument(
        "-o",
        "--overwrite",
        action="store_true",
        help="Overwrite existing embeddings",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Verbose output",
    )
    return parser.parse_args()


def main(args):
    extract_w2v_embeddings(
        lang=args.lang,
        corpus_size=args.corpus_size,
        min_freq=args.min_freq,
        arch=args.arch,
        window=args.window,
        num_epochs=args.num_epochs,
        seed=args.seed,
        epoch=args.epoch,
        overwrite=args.overwrite,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    args = parse_args()
    main(args)

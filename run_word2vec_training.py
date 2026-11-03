import argparse

from config import (
    ADMISSIBLE_LANGS,
    CORPUS_SIZE,
    MIN_FREQ,
    SEEDS,
    W2V_ARCHITECTURES,
    W2V_NUM_EPOCHS,
)
from scripts.model_training.word2vec_training import train_word2vec


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Train a word2vec model (gensim) for one language, architecture, "
            "window size and seed"
        )
    )
    parser.add_argument(
        "--lang",
        type=str,
        choices=ADMISSIBLE_LANGS,
        required=True,
        help="Language of the training corpus",
    )
    parser.add_argument(
        "--arch",
        type=str,
        choices=W2V_ARCHITECTURES,
        required=True,
        help="Skip-gram with negative sampling or CBOW",
    )
    parser.add_argument(
        "--window",
        type=int,
        required=True,
        help="Maximum context-window size",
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
        help="Size of training corpus to train on (number of tokens)",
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
        help=(
            "Number of training epochs (part of the model directory name, so "
            "short test runs never collide with the real models)"
        ),
    )
    parser.add_argument(
        "--epoch",
        type=int,
        default=None,
        help=(
            "Train a separate, shorter run with this many epochs (robustness "
            "check; default: --num-epochs)"
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Training threads (default: all cores)",
    )
    parser.add_argument(
        "-o",
        "--overwrite",
        action="store_true",
        help="Retrain an existing model (the input file is never rewritten)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Verbose output",
    )
    return parser.parse_args()


def main(args):
    train_word2vec(
        lang=args.lang,
        corpus_size=args.corpus_size,
        min_freq=args.min_freq,
        arch=args.arch,
        window=args.window,
        num_epochs=args.num_epochs,
        seed=args.seed,
        epoch=args.epoch,
        workers=args.workers,
        overwrite=args.overwrite,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    args = parse_args()
    main(args)

import argparse
import warnings

warnings.simplefilter("ignore", category=FutureWarning)

from config import (  # ruff:ignore[module-import-not-at-top-of-file]
    ADMISSIBLE_LANGS,
    CORPUS_SIZE,
    MIN_FREQ,
    MODERNBERT_NUM_EPOCHS,
    SEEDS,
)
from scripts.probing.embedding_extraction import (  # ruff:ignore[module-import-not-at-top-of-file]
    extract_embeddings,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Extract the hidden states of the target tokens of a language's "
            "probe data from one trained model, plus centering statistics"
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
        help="Minimum frequency of the model's tokenizer",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=MODERNBERT_NUM_EPOCHS,
        help="Number of epochs the model was trained for",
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
        "--attn-implementation",
        type=str,
        choices=("flash_attention_2", "sdpa", "eager"),
        default="flash_attention_2",
        help="Attention implementation",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Sentences per forward pass (affects speed and memory only)",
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
    extract_embeddings(
        lang=args.lang,
        corpus_size=args.corpus_size,
        min_freq=args.min_freq,
        num_epochs=args.num_epochs,
        seed=args.seed,
        epoch=args.epoch,
        attn_implementation=args.attn_implementation,
        batch_size=args.batch_size,
        overwrite=args.overwrite,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    args = parse_args()
    main(args)

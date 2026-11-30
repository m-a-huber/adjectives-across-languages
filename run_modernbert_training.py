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
from scripts.model_training.modernbert_training import (  # ruff:ignore[module-import-not-at-top-of-file]
    train_model,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a modernBERT-style MLM encoder for one language "
        "and seed"
    )
    parser.add_argument(
        "--lang",
        type=str,
        choices=ADMISSIBLE_LANGS,
        required=True,
        help="Language of the training corpus",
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
        help="Minimum frequency of the tokenizer to load",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=MODERNBERT_NUM_EPOCHS,
        help=(
            "Number of training epochs (part of the model directory name, so "
            "short test runs never collide with the real models)"
        ),
    )
    parser.add_argument(
        "--attn-implementation",
        type=str,
        choices=("flash_attention_2", "sdpa", "eager"),
        default="flash_attention_2",
        help=(
            "Attention implementation (non-default values only for testing on "
            "hardware without FlashAttention 2)"
        ),
    )
    parser.add_argument(
        "--per-device-batch-size",
        type=int,
        default=128,
        help=(
            "Per-device batch size; must divide the effective batch size of "
            "256 (the rest is gradient accumulation)"
        ),
    )
    parser.add_argument(
        "--num-proc",
        type=int,
        default=None,
        help="Processes for data preparation and loading (default: up to 8)",
    )
    parser.add_argument(
        "-o",
        "--overwrite",
        action="store_true",
        help=(
            "Delete and retrain an existing model (the tokenizer is never "
            "retrained)"
        ),
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Verbose output",
    )
    return parser.parse_args()


def main(args):
    train_model(
        lang=args.lang,
        corpus_size=args.corpus_size,
        min_freq=args.min_freq,
        num_epochs=args.num_epochs,
        seed=args.seed,
        attn_implementation=args.attn_implementation,
        per_device_batch_size=args.per_device_batch_size,
        num_proc=args.num_proc,
        overwrite=args.overwrite,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    args = parse_args()
    main(args)

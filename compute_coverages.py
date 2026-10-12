import argparse

from config import ADMISSIBLE_LANGS, CORPUS_SIZE
from scripts.coverage_computation import compute_coverage


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compute type/token coverage of UD probing corpora against "
            "training-corpus vocabulary"
        )
    )
    parser.add_argument(
        "--lang",
        type=str,
        choices=ADMISSIBLE_LANGS,
        required=True,
        help="Language of corpus/UD pair",
    )
    parser.add_argument(
        "--corpus-size",
        type=int,
        default=CORPUS_SIZE,
        help="Size of training corpus to process (number of tokens)",
    )
    parser.add_argument(
        "--min-freq",
        type=int,
        default=1,
        help=(
            "Minimum frequency threshold for training corpus vocabulary; also "
            "the min_frequency of the tokenizer that is trained/loaded"
        ),
    )
    parser.add_argument(
        "--top-k-oov",
        type=int,
        default=25,
        help="Number of top OOV types to store per split",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Verbose logging",
    )
    parser.add_argument(
        "-o",
        "--overwrite",
        action="store_true",
        help="Overwrite output files in the process (including tokenizer)",
    )
    return parser.parse_args()


def run(
    lang: str,
    corpus_size: int,
    min_freq: int,
    top_k_oov: int,
    overwrite: bool,
    verbose: bool,
) -> None:
    compute_coverage(
        lang=lang,
        corpus_size=corpus_size,
        min_freq=min_freq,
        top_k_oov=top_k_oov,
        overwrite=overwrite,
        verbose=verbose,
    )


def main(args):
    run(
        lang=args.lang,
        corpus_size=args.corpus_size,
        min_freq=args.min_freq,
        top_k_oov=args.top_k_oov,
        overwrite=args.overwrite,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    args = parse_args()
    main(args)

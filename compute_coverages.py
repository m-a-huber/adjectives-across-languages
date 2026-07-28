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
        "--ud_split",
        type=str,
        choices=("train", "dev", "test", "all"),
        default="all",
        help="UD splits to evaluate",
    )
    parser.add_argument(
        "--freq-thresh",
        type=int,
        default=1,
        help="Minimum frequency threshold for training corpus vocabulary",
    )
    parser.add_argument(
        "--top-k-oov",
        type=int,
        default=25,
        help="Number of top OOV types to store per split",
    )
    parser.add_argument(
        "-o",
        "--overwrite",
        action="store_true",
        help="Overwrite output file if it exists",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Verbose logging",
    )
    return parser.parse_args()


def run(
    lang: str,
    corpus_size: int,
    ud_split: str,
    freq_thresh: int,
    top_k_oov: int,
    overwrite: bool,
    verbose: bool,
) -> None:
    compute_coverage(
        lang=lang,
        corpus_size=corpus_size,
        ud_split=ud_split,
        freq_thresh=freq_thresh,
        top_k_oov=top_k_oov,
        overwrite=overwrite,
        verbose=verbose,
    )


def main(args):
    run(
        lang=args.lang,
        corpus_size=args.corpus_size,
        ud_split=args.ud_split,
        freq_thresh=args.freq_thresh,
        top_k_oov=args.top_k_oov,
        overwrite=args.overwrite,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    args = parse_args()
    main(args)

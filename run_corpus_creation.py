import argparse
import warnings

warnings.simplefilter("ignore", category=FutureWarning)

from config import (  # ruff:ignore[module-import-not-at-top-of-file]
    ADMISSIBLE_LANGS,
    CORPUS_SIZE,
)
from scripts.corpus_creation.corpus_creation import (  # ruff:ignore[module-import-not-at-top-of-file]
    make_corpus,
    make_stats_file,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Create training corpora and their corresponding statistics files"
        )
    )
    parser.add_argument(
        "--lang",
        type=str,
        choices=ADMISSIBLE_LANGS,
        required=True,
        help="Language of corpus to create",
    )
    parser.add_argument(
        "--corpus-size",
        type=int,
        default=CORPUS_SIZE,
        help="Size of training corpus to create (number of tokens)",
    )
    parser.add_argument(
        "-o",
        "--overwrite",
        action="store_true",
        help="Overwrite existing files",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Verbose output",
    )
    return parser.parse_args()


def run(
    lang: str,
    corpus_size: int,
    overwrite: bool,
    verbose: bool,
) -> None:
    make_corpus(
        lang=lang,
        corpus_size=corpus_size,
        overwrite=overwrite,
        verbose=verbose,
    )
    make_stats_file(
        lang=lang,
        corpus_size=corpus_size,
        overwrite=overwrite,
        verbose=verbose,
    )


def main(args):
    run(
        lang=args.lang,
        corpus_size=args.corpus_size,
        overwrite=args.overwrite,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    args = parse_args()
    main(args)

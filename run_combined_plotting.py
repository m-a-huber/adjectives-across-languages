import argparse

from config import (
    CORPUS_SIZE,
    MIN_FREQ,
    MODERNBERT_NUM_EPOCHS,
    NUM_SUBSAMPLES,
    SUBSAMPLE_SIZE,
    TYPE_CAP,
    W2V_ARCHITECTURES,
    W2V_NUM_EPOCHS,
)
from scripts.analysis.result_plotting import plot_combined_results


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Plot the kNN-purity and linear-separability curves and triangle "
            "quantities of word2vec and ModernBERT, each with a summary of "
            "the other family for reference, and write the plotted values as "
            "CSV tables"
        )
    )
    parser.add_argument(
        "--arch",
        type=str,
        nargs="+",
        choices=W2V_ARCHITECTURES,
        default=list(W2V_ARCHITECTURES),
        help="word2vec architectures to plot",
    )
    parser.add_argument(
        "-o",
        "--overwrite",
        action="store_true",
        help="Overwrite existing figures",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Verbose output",
    )
    return parser.parse_args()


def main(args):
    plot_combined_results(
        corpus_size=CORPUS_SIZE,
        min_freq=MIN_FREQ,
        modernbert_num_epochs=MODERNBERT_NUM_EPOCHS,
        w2v_num_epochs=W2V_NUM_EPOCHS,
        subsample_size=SUBSAMPLE_SIZE,
        type_cap=TYPE_CAP,
        num_subsamples=NUM_SUBSAMPLES,
        archs=args.arch,
        overwrite=args.overwrite,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    args = parse_args()
    main(args)

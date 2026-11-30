import argparse

from config import (
    CORPUS_SIZE,
    MIN_FREQ,
    MODERNBERT_NUM_EPOCHS,
    NUM_SUBSAMPLES,
    SEEDS,
    SUBSAMPLE_SIZE,
    TYPE_CAP,
    W2V_ARCHITECTURES,
    W2V_NUM_EPOCHS,
    W2V_WINDOWS,
)
from scripts.analysis.result_plotting import plot_results, plot_w2v_results
from scripts.utils.model_setup import MODEL_FAMILIES


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Plot the separation-metric curves (all languages and metrics), "
            "the training-length robustness check and PCA/UMAP projections, "
            "and write the plotted values as CSV tables"
        )
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=MODEL_FAMILIES,
        default="modernbert",
        help=(
            "Model family; word2vec gets one figure set per architecture, "
            "over window sizes"
        ),
    )
    parser.add_argument(
        "--arch",
        type=str,
        nargs="+",
        choices=W2V_ARCHITECTURES,
        default=list(W2V_ARCHITECTURES),
        help="word2vec architectures to plot (word2vec only)",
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
        help="Minimum frequency of the models' tokenizers",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=None,
        help=(
            "Number of epochs the models were trained for (default: the model "
            "family's configured number)"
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
        "--visual-seed",
        type=int,
        choices=SEEDS,
        default=SEEDS[0],
        help="Seed of the model shown in the PCA/UMAP projections",
    )
    parser.add_argument(
        "--visual-subsample",
        type=int,
        default=0,
        help="Subsample shown in the PCA/UMAP projections",
    )
    parser.add_argument(
        "--visual-layers",
        type=int,
        nargs="+",
        default=[0, 4, 8],
        help="Layers shown in the PCA/UMAP projections (modernBERT only)",
    )
    parser.add_argument(
        "--visual-windows",
        type=int,
        nargs="+",
        default=list(W2V_WINDOWS),
        help="Window sizes shown in the PCA/UMAP projections (word2vec only)",
    )
    parser.add_argument(
        "--skip-point-clouds",
        action="store_true",
        help="Only plot the separation-metric curves (fast)",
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
    params = {
        "corpus_size": args.corpus_size,
        "min_freq": args.min_freq,
        "subsample_size": args.subsample_size,
        "type_cap": args.type_cap,
        "num_subsamples": args.num_subsamples,
        "visual_seed": args.visual_seed,
        "visual_subsample": args.visual_subsample,
        "skip_point_clouds": args.skip_point_clouds,
        "overwrite": args.overwrite,
        "verbose": args.verbose,
    }
    if args.model == "modernbert":
        plot_results(
            num_epochs=args.num_epochs or MODERNBERT_NUM_EPOCHS,
            visual_layers=args.visual_layers,
            **params,
        )
        return
    for arch in args.arch:
        plot_w2v_results(
            num_epochs=args.num_epochs or W2V_NUM_EPOCHS,
            arch=arch,
            visual_windows=args.visual_windows,
            **params,
        )


if __name__ == "__main__":
    args = parse_args()
    main(args)

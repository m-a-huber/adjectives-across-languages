import argparse
from pathlib import Path

import polars as pl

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
from scripts.analysis.result_plotting import (
    COMBINED_METRICS,
    WINDOW_AXIS,
    get_figure_dir,
    get_w2v_figure_dir,
    layer_axis,
    plot_sm_curves,
    plot_triangle,
    write,
)

PAPER_FIGURE_DIR = Path("outfiles_figures_paper")

# The unsupervised metric of the clustering check, plotted in a figure of its
# own so that it is not read on the same scale as the supervised metrics
CLUSTERING_METRIC = "spectral_ari"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Write the per-layer and per-window figures for the paper: the "
            "kNN-purity and linear-separability curves, the spectral-"
            "clustering ARI curves and the triangle quantities of each model "
            "family, without figure titles (these "
            "go into the captions). Reads the tables written by "
            "run_result_plotting.py"
        )
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Verbose output",
    )
    return parser.parse_args()


# The figures span the full text width of the paper, at which the default
# font sizes would be too small
PAPER_FONT_SIZE = 21


def _untitled(fig):
    """Drop the figure title, move the legend up into its place and enlarge
    all fonts.
    """
    height = fig.layout.height
    has_legend = any(trace.showlegend is not False for trace in fig.data)
    fig.update_layout(
        title=None,
        # Room for the line-end labels at the larger font size
        margin={"t": 105 if has_legend else 55, "r": 95},
        font={"size": PAPER_FONT_SIZE},
        legend={"y": 1 - 12 / height, "font": {"size": PAPER_FONT_SIZE}},
    )
    for annotation in fig.layout.annotations:
        annotation.font.size = PAPER_FONT_SIZE
    return fig


def main(args):
    analysis_params = {
        "corpus_size": CORPUS_SIZE,
        "min_freq": MIN_FREQ,
        "subsample_size": SUBSAMPLE_SIZE,
        "type_cap": TYPE_CAP,
        "num_subsamples": NUM_SUBSAMPLES,
    }
    families = {
        "modernbert": (
            get_figure_dir(
                num_epochs=MODERNBERT_NUM_EPOCHS, **analysis_params
            ),
            MODERNBERT_NUM_EPOCHS,
            None,
        ),
        **{
            arch: (
                get_w2v_figure_dir(
                    arch=arch, num_epochs=W2V_NUM_EPOCHS, **analysis_params
                ),
                W2V_NUM_EPOCHS,
                WINDOW_AXIS,
            )
            for arch in W2V_ARCHITECTURES
        },
    }
    for family, (figure_dir, num_epochs, axis) in families.items():
        all_curves = pl.read_csv(Path(figure_dir) / "sm_curves.csv")
        sm_curves = all_curves.filter(pl.col("sm").is_in(COMBINED_METRICS))
        ari_curves = all_curves.filter(pl.col("sm") == CLUSTERING_METRIC)
        triangle_curves = pl.read_csv(Path(figure_dir) / "triangle_curves.csv")
        if axis is None:
            axis = layer_axis(sm_curves["layer"].n_unique())
        write(
            _untitled(
                plot_sm_curves(
                    sm_curves, num_epochs, axis, min_label_gap=0.045
                )
            ),
            PAPER_FIGURE_DIR / f"sm_curves_{family}",
            args.verbose,
        )
        write(
            _untitled(
                plot_sm_curves(
                    ari_curves, num_epochs, axis, min_label_gap=0.045
                )
            ),
            PAPER_FIGURE_DIR / f"ari_curves_{family}",
            args.verbose,
        )
        write(
            _untitled(plot_triangle(triangle_curves, num_epochs, axis)),
            PAPER_FIGURE_DIR / f"triangle_{family}",
            args.verbose,
        )


if __name__ == "__main__":
    main(parse_args())

import argparse
from pathlib import Path

import polars as pl

from config import MODERNBERT_VS_W2V_DIR, W2V_VS_MODERNBERT_DIR
from scripts.analysis.result_plotting import (
    W2V_ARCH_LABELS,
    plot_triangle_map,
    write,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Plot the triangle map: per model family, the position and "
            "distinctness of ADJ relative to NOUN and VERB, summarized over "
            "the contextual layers (ModernBERT) or the windows (word2vec). "
            "Reads the reference tables written by run_combined_plotting.py"
        )
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Verbose output",
    )
    return parser.parse_args()


def main(args):
    references = {
        "ModernBERT (layers 1–8)": pl.read_csv(  # ruff: ignore[ambiguous-unicode-character-string]
            Path(W2V_VS_MODERNBERT_DIR) / "modernbert_triangle_reference.csv"
        ),
        **{
            f"word2vec {label} (windows)": pl.read_csv(
                Path(MODERNBERT_VS_W2V_DIR) / f"{arch}_triangle_reference.csv"
            )
            for arch, label in W2V_ARCH_LABELS.items()
        },
    }
    write(
        plot_triangle_map(references),
        Path(MODERNBERT_VS_W2V_DIR).parent / "triangle_map",
        args.verbose,
    )


if __name__ == "__main__":
    main(parse_args())

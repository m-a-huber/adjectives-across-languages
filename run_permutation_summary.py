import argparse
from pathlib import Path

import polars as pl

from config import (
    ADMISSIBLE_LANGS,
    CORPUS_SIZE,
    MIN_FREQ,
    NUM_PERMUTATIONS,
    NUM_SUBSAMPLES,
    PERMUTATION_NUM_SUBSAMPLES,
    PERMUTATION_OUT_DIR,
    SEEDS,
    SUBSAMPLE_SIZE,
    TYPE_CAP,
    W2V_ARCHITECTURES,
    W2V_WINDOWS,
)
from scripts.analysis.permutation_test import summarize_permutation_tests
from scripts.utils.model_setup import ModelSetup, make_setup


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Summarize the permutation tests against chance: per model "
            "family, probe set, pair and metric, the table value, the tested "
            "statistic, its permutation distribution and the p-value. "
            "Requires run_all_permutation_tests.sh"
        )
    )
    parser.add_argument(
        "--num-permutations",
        type=int,
        default=NUM_PERMUTATIONS,
        help="Number of permutations (B)",
    )
    parser.add_argument(
        "--num-subsamples",
        type=int,
        default=PERMUTATION_NUM_SUBSAMPLES,
        help="Permuted subsamples per permutation and seed (S)",
    )
    parser.add_argument(
        "--langs",
        nargs="+",
        choices=ADMISSIBLE_LANGS,
        default=list(ADMISSIBLE_LANGS),
        help="Languages to summarize",
    )
    return parser.parse_args()


def main(args):
    def setup(
        family: str,
        arch: str | None = None,
        window: int | None = None,
    ) -> ModelSetup:
        return make_setup(
            family=family,
            corpus_size=CORPUS_SIZE,
            min_freq=MIN_FREQ,
            num_epochs=None,
            subsample_size=SUBSAMPLE_SIZE,
            type_cap=TYPE_CAP,
            num_subsamples=NUM_SUBSAMPLES,
            arch=arch,
            window=window,
        )

    families: dict[str, tuple[str, list[tuple[int | None, ModelSetup]]]] = {
        "modernbert": ("layer", [(None, setup("modernbert"))]),
        **{
            arch: (
                "window",
                [
                    (window, setup("word2vec", arch, window))
                    for window in W2V_WINDOWS
                ],
            )
            for arch in W2V_ARCHITECTURES
        },
    }
    summary = summarize_permutation_tests(
        families=families,
        langs=tuple(args.langs),
        seeds=SEEDS,
        num_permutations=args.num_permutations,
        num_subsamples=args.num_subsamples,
    )
    out_path = Path(
        f"{PERMUTATION_OUT_DIR}/summary_B_{args.num_permutations}_S_"
        f"{args.num_subsamples}.csv"
    )
    summary.write_csv(out_path)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=3):
        print(
            summary.select(
                "family", "probe_set", "pair", "sm", "table", "statistic",
                "null_mean", "null_max", "p_value",
            )
        )
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main(parse_args())

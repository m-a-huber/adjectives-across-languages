"""Position and distinctness of the adjective class relative to nouns and
verbs, from the energy distances of one probe set.

Energy distance is twice the squared MMD for the distance-induced kernel
(Sejdinovic et al. 2013), so with E_XY = ||x - y||^2 for the kernel mean
embeddings x, y of two classes, the classes A, N, V form a Euclidean
triangle. With n at the origin and the axis from n to v:

    t = <a - n, v - n> / ||v - n||^2 = (E_AN - E_AV + E_NV) / (2 E_NV)
    h^2 / ||v - n||^2 = E_AN / E_NV - t^2

t is the position of A on the noun-verb axis (0 at N, 1 at V); h is its
distance from the axis. If A were distributed as a mixture
lambda * V + (1 - lambda) * N, then t = lambda and h = 0.

Ratios are taken of means, not means of ratios: the energy distances are
first averaged over the subsamples of a model (seed, epoch) and layer, then
combined, so that small, noisy per-subsample values of E_NV don't dominate.
The seed-level values are then aggregated over seeds like the separation
metrics, as each model has its own geometry.

As subsample draws are shared by the classes of a probe set, the three
energy distances of one subsample come from the same tokens.

At layer 0, E_NV is several times smaller than E_AN and E_AV, so t and h are
ill-conditioned there (visible as wide ranges over seeds) and not
interpreted.
"""

import polars as pl

# Energy-distance metric the triangle is built from
ENERGY_METRIC = "energy"

ID_COLUMNS = ["lang", "probe_set", "seed", "epoch", "layer"]


def _id_columns(
    x: str,
) -> list[str]:
    return [x if column == "layer" else column for column in ID_COLUMNS]


def triangle_seed_level(
    seed_values: pl.DataFrame,
    x: str = "layer",
) -> pl.DataFrame:
    """Position t and distinctness h of the adjective class per (probe set,
    seed, epoch, layer), from the subsample means of the energy distances in
    `seed_values` (as produced by `result_plotting.seed_level`). `x`: the
    column the curves run over (layer or window size).

    Columns: the ids, the mean energy distances E_AN, E_AV, E_NV, `t`, `h2`
    (= h^2 / E_NV, can be slightly negative due to estimation noise) and `h`
    (signed square root of h2, so values near 0 aren't biased upwards).
    """
    energy = seed_values.filter(pl.col("sm") == ENERGY_METRIC)
    if energy.is_empty():
        raise ValueError(
            f"No '{ENERGY_METRIC}' results; the triangle quantities are "
            "derived from the energy distance"
        )
    return (
        energy.pivot(on="pair", index=_id_columns(x), values="value")
        .rename({"AN": "E_AN", "AV": "E_AV", "NV": "E_NV"})
        .with_columns(
            t=(pl.col("E_AN") - pl.col("E_AV") + pl.col("E_NV"))
            / (2 * pl.col("E_NV"))
        )
        .with_columns(h2=pl.col("E_AN") / pl.col("E_NV") - pl.col("t") ** 2)
        .with_columns(h=pl.col("h2").sign() * pl.col("h2").abs().sqrt())
        .sort(_id_columns(x))
    )


def triangle_curves(
    triangle_values: pl.DataFrame,
    epoch: int,
    x: str = "layer",
) -> pl.DataFrame:
    """Mean and range (min-max) over seeds of t and h per (probe set,
    layer) at `epoch`.
    """
    return (
        triangle_values.filter(pl.col("epoch") == epoch)
        .group_by(["lang", "probe_set", x])
        .agg(
            *(
                expr
                for quantity in ("t", "h")
                for expr in (
                    pl.col(quantity).mean().alias(f"{quantity}_mean"),
                    pl.col(quantity).min().alias(f"{quantity}_min"),
                    pl.col(quantity).max().alias(f"{quantity}_max"),
                )
            ),
            pl.col("seed").n_unique().alias("num_seeds"),
        )
        .sort(["probe_set", x])
    )

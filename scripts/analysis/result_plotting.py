from dataclasses import dataclass
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from tqdm import tqdm
from umap import UMAP

from config import (
    ADMISSIBLE_LANGS,
    BALANCED_BINS,
    MODERNBERT_ANALYSIS_OUT_DIR,
    PROBE_SETS,
    ROBUSTNESS_SEED,
    TRACKED_CLASSES,
    W2V_ANALYSIS_OUT_DIR,
    W2V_WINDOWS,
)
from scripts.analysis.separation_metrics import SEPARATION_METRICS
from scripts.analysis.sm_computation import PAIRS, preprocess
from scripts.analysis.subsampling import (
    get_subsample_path,
    load_subsamples,
)
from scripts.analysis.triangle_geometry import (
    ENERGY_METRIC,
    triangle_curves,
    triangle_seed_level,
)
from scripts.probing.embedding_extraction import (
    CENTERING_FILE,
    EMBEDDINGS_FILE,
    METADATA_FILE,
)
from scripts.utils.model_setup import ModelSetup, make_setup
from scripts.utils.plotting import cs_wong
from scripts.utils.seeding import keyed_rng

# First three colours of the Wong colour-blind-safe palette (black, orange,
# sky blue). Lines are also direct-labelled, and every figure has a table
# view (CSV)
SERIES_COLORS = tuple(
    "#{:02x}{:02x}{:02x}".format(*rgb) for rgb in cs_wong.rgbs[:3]
)
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID_COLOR = "#e4e3df"
CHANCE_COLOR = "#8a8984"
SURFACE = "#ffffff"
BAND_OPACITY = 0.18
FONT_FAMILY = "Arial, Helvetica, sans-serif"

# NV (the noun-verb baseline) in black; the two adjective pairs in colour
PAIR_COLORS = {
    "AN": SERIES_COLORS[1],
    "AV": SERIES_COLORS[2],
    "NV": SERIES_COLORS[0],
}
PAIR_LABELS = {
    pair: f"{role_a} vs {role_b}" for pair, (role_a, role_b) in PAIRS.items()
}
ROLE_COLORS = {
    "NOUN": SERIES_COLORS[0],
    "ADJ": SERIES_COLORS[1],
    "VERB": SERIES_COLORS[2],
}
# Within a balanced adjective bin, components are told apart by symbol
COMPONENT_SYMBOLS = ("circle", "diamond", "square", "triangle-up")
# Line styles of the training-length robustness check, latest epoch solid
EPOCH_DASHES = ("dot", "dash", "solid")

STATIC_FORMATS = ("pdf", "png")

PROJECTIONS = ("PCA", "UMAP", "t-SNE")

# Buffer around fixed y-ranges, as a fraction of the range
Y_RANGE_BUFFER = 0.03

W2V_ARCH_LABELS = {"sgns": "SGNS", "cbow": "CBOW"}


@dataclass(frozen=True)
class XAxis:
    """What the curves run over: the layers of the ModernBERT models, or the
    window sizes of the word2vec models of one architecture. Values are
    plotted at the evenly spaced positions 0, 1, ...
    """

    # Column of the results holding the x value
    column: str
    # Axis title, also used in hover labels and panel titles
    title: str
    values: tuple[int, ...]
    # Whether ticks are labelled with the values (otherwise the positions,
    # which for layers are the values)
    labelled: bool = False

    def positions(
        self,
        xs: list[int],
    ) -> list[int]:
        return [self.values.index(x) for x in xs]

    def hover(self) -> str:
        """Hover-label part for the x value of a point."""
        placeholder = "%{text}" if self.labelled else "%{x}"
        return f"{self.title} {placeholder}"

    def text(
        self,
        xs: list[int],
    ) -> list[str] | None:
        return [str(x) for x in xs] if self.labelled else None


def layer_axis(
    num_layers: int,
) -> XAxis:
    return XAxis(
        column="layer", title="Layer", values=tuple(range(num_layers))
    )


WINDOW_AXIS = XAxis(
    column="window",
    title="Window size",
    values=W2V_WINDOWS,
    labelled=True,
)


def get_figure_dir(
    corpus_size: int,
    min_freq: int,
    num_epochs: int,
    subsample_size: int,
    type_cap: int,
    num_subsamples: int,
) -> Path:
    return Path(
        f"{MODERNBERT_ANALYSIS_OUT_DIR}/figures/figures_{corpus_size:_}_"
        f"min_freq_{min_freq}_epochs_{num_epochs}_N_{subsample_size}_cap_"
        f"{type_cap}_R_{num_subsamples}"
    )


def get_w2v_figure_dir(
    corpus_size: int,
    min_freq: int,
    arch: str,
    num_epochs: int,
    subsample_size: int,
    type_cap: int,
    num_subsamples: int,
) -> Path:
    """Figures of all window sizes of one word2vec architecture."""
    return Path(
        f"{W2V_ANALYSIS_OUT_DIR}/figures/figures_{corpus_size:_}_min_freq_"
        f"{min_freq}_{arch}_epochs_{num_epochs}_N_{subsample_size}_cap_"
        f"{type_cap}_R_{num_subsamples}"
    )


def probe_set_order() -> list[str]:
    return [
        probe_set
        for lang in ADMISSIBLE_LANGS
        for probe_set in PROBE_SETS[lang]
    ]


def _language_of(
    probe_set: str,
) -> str:
    return next(
        lang for lang in ADMISSIBLE_LANGS if probe_set in PROBE_SETS[lang]
    )


def _read_results(
    setup: ModelSetup,
    verbose: bool,
) -> list[pl.DataFrame]:
    frames = []
    for lang in ADMISSIBLE_LANGS:
        sm_dir = setup.analysis_dir(lang) / "separation_metrics"
        paths = sorted(sm_dir.glob("*/*.parquet"))
        paths = [p for p in paths if ".tmp" not in p.name]
        if verbose:
            tqdm.write(f"{lang}: {len(paths)} result files in {sm_dir}")
        frames.extend(pl.read_parquet(p) for p in paths)
    return frames


def load_results(
    setup: ModelSetup,
    verbose: bool,
) -> pl.DataFrame:
    """All separation-metric values of all languages and metrics found on
    disk, in the long format written by the metric runner.
    """
    frames = _read_results(setup=setup, verbose=verbose)
    if not frames:
        raise FileNotFoundError(
            "No separation-metric results found; run the metrics first"
        )
    return pl.concat(frames)


def load_w2v_results(
    setups: dict[int, ModelSetup],
    verbose: bool,
) -> pl.DataFrame:
    """Like `load_results`, for the word2vec models of one architecture
    (`setups` by window size): the single layer is replaced by a `window`
    column.
    """
    frames = []
    for window, setup in setups.items():
        for frame in _read_results(setup=setup, verbose=verbose):
            if (frame["layer"] != 0).any():
                raise ValueError("word2vec results must have a single layer")
            frames.append(
                frame.drop("layer").with_columns(
                    window=pl.lit(window, dtype=pl.Int64)
                )
            )
    if not frames:
        raise FileNotFoundError(
            "No separation-metric results found; run the metrics first"
        )
    return pl.concat(frames)


def seed_level(
    results: pl.DataFrame,
    x: str = "layer",
) -> pl.DataFrame:
    """Mean over the subsamples of each (probe set, seed, epoch, layer, pair,
    metric): the seed-level values, the only independent replications. `x`:
    the column the curves run over (layer or window size).
    """
    return (
        results.group_by(
            ["lang", "probe_set", "seed", "epoch", x, "pair", "sm"]
        )
        .agg(
            pl.col("value").mean().alias("value"),
            pl.col("value").std().alias("subsample_sd"),
            pl.len().alias("num_subsamples"),
        )
        .sort(["sm", "probe_set", "pair", "epoch", "seed", x])
    )


def curves(
    seed_values: pl.DataFrame,
    epoch: int,
    x: str = "layer",
) -> pl.DataFrame:
    """Mean and range (min-max) of the seed-level values per (probe set,
    layer, pair, metric) at `epoch`.
    """
    return (
        seed_values.filter(pl.col("epoch") == epoch)
        .group_by(["lang", "probe_set", x, "pair", "sm"])
        .agg(
            pl.col("value").mean().alias("mean"),
            pl.col("value").min().alias("min"),
            pl.col("value").max().alias("max"),
            pl.col("seed").n_unique().alias("num_seeds"),
        )
        .sort(["sm", "probe_set", "pair", x])
    )


def _rgba(
    hex_color: str,
    alpha: float,
) -> str:
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def _style(
    fig: go.Figure,
    width: int,
    height: int,
) -> None:
    fig.update_layout(
        width=width,
        height=height,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font={"family": FONT_FAMILY, "size": 13, "color": TEXT_PRIMARY},
        # Title, then the legend below it, both above the subplot titles
        title_x=0.01,
        title_xanchor="left",
        title_yref="container",
        title_y=1 - 18 / height,
        title_yanchor="top",
        legend={
            "orientation": "h",
            "xref": "container",
            "x": 0.01,
            "xanchor": "left",
            "yref": "container",
            "y": 1 - 52 / height,
            "yanchor": "top",
            "font": {"color": TEXT_SECONDARY},
        },
        hoverlabel={"font": {"family": FONT_FAMILY}},
        margin={"l": 80, "r": 60, "t": 130, "b": 60},
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=GRID_COLOR,
        ticks="outside",
        tickcolor=GRID_COLOR,
        tickfont={"color": TEXT_SECONDARY},
        title_font={"color": TEXT_SECONDARY},
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=GRID_COLOR,
        zeroline=False,
        linecolor=GRID_COLOR,
        tickfont={"color": TEXT_SECONDARY},
        title_font={"color": TEXT_SECONDARY},
    )
    # Subplot titles are annotations; set their font explicitly
    for annotation in fig.layout.annotations:
        annotation.font = {"color": TEXT_PRIMARY, "size": 14}


def _write(
    fig: go.Figure,
    path_stem: Path,
    verbose: bool,
) -> None:
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(f"{path_stem}.html", include_plotlyjs="cdn")
    for fmt in STATIC_FORMATS:
        fig.write_image(f"{path_stem}.{fmt}", scale=2 if fmt == "png" else 1)
    if verbose:
        tqdm.write(
            f"Saved {path_stem.name} "
            f"({', '.join(('html', *STATIC_FORMATS))}) to {path_stem.parent}"
        )


def _spread(
    labels: list[tuple[float, str, int]],
    min_gap: float,
) -> list[tuple[float, str, int]]:
    """Nudge label y-positions apart so neighbouring labels are at least
    `min_gap` apart, keeping their order and staying centred on the data.
    """
    labels = sorted(labels)
    ys = [y for y, _, _ in labels]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    shift = (sum(y for y, _, _ in labels) - sum(ys)) / len(ys)
    return [(y + shift, pair, x) for y, (_, pair, x) in zip(ys, labels)]


def _add_chance_lines(
    fig: go.Figure,
    metrics: list[str],
    num_cols: int,
) -> None:
    for row, metric in enumerate(metrics, start=1):
        chance = SEPARATION_METRICS[metric].chance_level
        if chance is None:
            continue
        for col in range(1, num_cols + 1):
            fig.add_hline(
                y=chance,
                line={"color": CHANCE_COLOR, "width": 1, "dash": "dash"},
                row=row,
                col=col,
            )


def _set_x_ticks(
    fig: go.Figure,
    axis: XAxis,
) -> None:
    num_values = len(axis.values)
    fig.update_xaxes(
        tickmode="array",
        tickvals=list(range(num_values)),
        range=[-0.3, num_values - 0.7],
    )
    if axis.labelled:
        fig.update_xaxes(ticktext=[str(value) for value in axis.values])


def _label_axes(
    fig: go.Figure,
    metrics: list[str],
    num_cols: int,
    axis: XAxis,
) -> None:
    for row, metric in enumerate(metrics, start=1):
        fig.update_yaxes(
            title_text=SEPARATION_METRICS[metric].label, row=row, col=1
        )
    for col in range(1, num_cols + 1):
        fig.update_xaxes(title_text=axis.title, row=len(metrics), col=col)
    _set_x_ticks(fig, axis)


def _set_bounded_ranges(
    fig: go.Figure,
    metrics: list[str],
    num_cols: int,
    curve_values: pl.DataFrame,
) -> None:
    """For metrics with a chance level and an upper bound (e.g. accuracies),
    fix the y-range from chance to the upper bound plus a small buffer, so
    rows are comparable and the chance line is visible; extended downwards
    if some value lies below chance, so nothing is clipped.
    """
    for row, metric in enumerate(metrics, start=1):
        sm = SEPARATION_METRICS[metric]
        if sm.chance_level is None or sm.bounds is None:
            # Fixing the range of some axes switches autorange off for the
            # others, so re-enable it explicitly
            fig.update_yaxes(autorange=True, row=row)
            continue
        upper = sm.bounds[1]
        buffer = Y_RANGE_BUFFER * (upper - sm.chance_level)
        lowest = curve_values.filter(pl.col("sm") == metric)["min"].to_numpy()
        lower = min(sm.chance_level, lowest.min()) - buffer
        for col in range(1, num_cols + 1):
            fig.update_yaxes(range=[lower, upper + buffer], row=row, col=col)


def plot_sm_curves(
    curve_values: pl.DataFrame,
    num_epochs: int,
    axis: XAxis,
    title_prefix: str = "",
) -> go.Figure:
    """One row per metric, one column per probe set: per class pair, the
    mean of the seed-level values over layers (or window sizes), with their
    range as a band.
    """
    metrics = [m for m in SEPARATION_METRICS if m in set(curve_values["sm"])]
    probe_sets = [
        p for p in probe_set_order() if p in set(curve_values["probe_set"])
    ]
    fig = make_subplots(
        rows=len(metrics),
        cols=len(probe_sets),
        shared_yaxes="rows",
        subplot_titles=probe_sets,
        horizontal_spacing=0.025,
        vertical_spacing=0.07,
    )
    end_labels: dict[int, list[tuple[float, str, int]]] = {}
    for row, metric in enumerate(metrics, start=1):
        for col, probe_set in enumerate(probe_sets, start=1):
            panel = curve_values.filter(
                (pl.col("sm") == metric) & (pl.col("probe_set") == probe_set)
            )
            for pair in PAIRS:
                d = panel.filter(pl.col("pair") == pair).sort(axis.column)
                if d.is_empty():
                    continue
                xs = d[axis.column].to_list()
                layers = axis.positions(xs)
                color = PAIR_COLORS[pair]
                group = pair
                # Band: upper bound, then lower bound filled up to it
                fig.add_trace(
                    go.Scatter(
                        x=layers,
                        y=d["max"].to_list(),
                        mode="lines",
                        line={"width": 0},
                        hoverinfo="skip",
                        showlegend=False,
                        legendgroup=group,
                    ),
                    row=row,
                    col=col,
                )
                fig.add_trace(
                    go.Scatter(
                        x=layers,
                        y=d["min"].to_list(),
                        mode="lines",
                        line={"width": 0},
                        fill="tonexty",
                        fillcolor=_rgba(color, BAND_OPACITY),
                        hoverinfo="skip",
                        showlegend=False,
                        legendgroup=group,
                    ),
                    row=row,
                    col=col,
                )
                fig.add_trace(
                    go.Scatter(
                        x=layers,
                        y=d["mean"].to_list(),
                        mode="lines+markers",
                        line={"color": color, "width": 2},
                        marker={
                            "size": 7,
                            "color": color,
                            "line": {"color": SURFACE, "width": 1.5},
                        },
                        name=PAIR_LABELS[pair],
                        legendgroup=group,
                        showlegend=row == 1 and col == 1,
                        text=axis.text(xs),
                        customdata=np.stack(
                            [d["min"], d["max"], d["num_seeds"]], axis=1
                        ),
                        hovertemplate=(
                            f"<b>{probe_set}</b> · {PAIR_LABELS[pair]}<br>"
                            f"{axis.hover()}: %{{y:.3f}}<br>"
                            "Seed range %{customdata[0]:.3f}-"
                            "%{customdata[1]:.3f} "
                            "(%{customdata[2]} seeds)<extra></extra>"
                        ),
                    ),
                    row=row,
                    col=col,
                )
                # Direct labels at the line ends of the last column only
                if col == len(probe_sets):
                    end_labels.setdefault(row, []).append(
                        (float(d["mean"][-1]), pair, layers[-1])
                    )
    for row, labels in end_labels.items():
        metric_values = curve_values.filter(pl.col("sm") == metrics[row - 1])
        span = (
            metric_values["max"].to_numpy().max()
            - metric_values["min"].to_numpy().min()
        )
        for y, pair, x in _spread(labels, min_gap=0.06 * span):
            fig.add_annotation(
                x=x,
                y=y,
                text=pair,
                showarrow=False,
                xanchor="left",
                xshift=8,
                font={"color": TEXT_SECONDARY, "size": 12},
                row=row,
                col=len(probe_sets),
            )
    _add_chance_lines(fig, metrics, len(probe_sets))
    _label_axes(fig, metrics, len(probe_sets), axis)
    _set_bounded_ranges(fig, metrics, len(probe_sets), curve_values)
    fig.update_layout(
        title={
            "text": (
                f"{title_prefix}Separation of word classes by "
                f"{axis.title.lower()} (epoch {num_epochs}; "
                "line: mean over seeds, band: min-max over seeds; "
                "dashed: chance)"
            ),
            "font": {"size": 15},
        }
    )
    _style(
        fig, width=300 * len(probe_sets) + 140, height=300 * len(metrics) + 170
    )
    return fig


def plot_robustness(
    seed_values: pl.DataFrame,
    seed: int,
    epochs: list[int],
    axis: XAxis,
    title_prefix: str = "",
) -> go.Figure:
    """Like the main curves, for one seed at several training lengths (mean
    over subsamples): line style encodes the epoch, colour the class pair.
    """
    data = seed_values.filter(
        (pl.col("seed") == seed) & pl.col("epoch").is_in(epochs)
    )
    metrics = [m for m in SEPARATION_METRICS if m in set(data["sm"])]
    probe_sets = [p for p in probe_set_order() if p in set(data["probe_set"])]
    dashes = dict(zip(sorted(epochs), EPOCH_DASHES[-len(epochs) :]))
    fig = make_subplots(
        rows=len(metrics),
        cols=len(probe_sets),
        shared_yaxes="rows",
        subplot_titles=probe_sets,
        horizontal_spacing=0.025,
        vertical_spacing=0.07,
    )
    for row, metric in enumerate(metrics, start=1):
        for col, probe_set in enumerate(probe_sets, start=1):
            panel = data.filter(
                (pl.col("sm") == metric) & (pl.col("probe_set") == probe_set)
            )
            for pair in PAIRS:
                for epoch in sorted(epochs):
                    d = panel.filter(
                        (pl.col("pair") == pair) & (pl.col("epoch") == epoch)
                    ).sort(axis.column)
                    if d.is_empty():
                        continue
                    xs = d[axis.column].to_list()
                    fig.add_trace(
                        go.Scatter(
                            x=axis.positions(xs),
                            y=d["value"].to_list(),
                            mode="lines",
                            line={
                                "color": PAIR_COLORS[pair],
                                "width": 2,
                                "dash": dashes[epoch],
                            },
                            name=f"{PAIR_LABELS[pair]}, epoch {epoch}",
                            showlegend=False,
                            text=axis.text(xs),
                            hovertemplate=(
                                f"<b>{probe_set}</b> · {PAIR_LABELS[pair]}, "
                                f"epoch {epoch}<br>"
                                f"{axis.hover()}: %{{y:.3f}}<extra></extra>"
                            ),
                        ),
                        row=row,
                        col=col,
                    )
    # Legend: colour = pair, line style = epoch (neutral ink)
    for pair in PAIRS:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines",
                line={"color": PAIR_COLORS[pair], "width": 2},
                name=PAIR_LABELS[pair],
            ),
            row=1,
            col=1,
        )
    for epoch in sorted(epochs):
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines",
                line={
                    "color": TEXT_SECONDARY,
                    "width": 2,
                    "dash": dashes[epoch],
                },
                name=f"epoch {epoch}",
            ),
            row=1,
            col=1,
        )
    _add_chance_lines(fig, metrics, len(probe_sets))
    _label_axes(fig, metrics, len(probe_sets), axis)
    fig.update_layout(
        title={
            "text": (
                f"{title_prefix}Robustness to training length (seed {seed}; "
                "mean over "
                "subsamples; dashed grey: chance)"
            ),
            "font": {"size": 15},
        }
    )
    _style(
        fig, width=300 * len(probe_sets) + 140, height=300 * len(metrics) + 170
    )
    return fig


def _add_band_line(
    fig: go.Figure,
    row: int,
    col: int,
    axis: XAxis,
    data: pl.DataFrame,
    mean: str,
    low: str,
    high: str,
    color: str,
    name: str,
    show_legend: bool,
    hover: str,
) -> None:
    """Mean line with markers over layers (or window sizes), with a min-max
    band behind it.
    """
    xs = data[axis.column].to_list()
    layers = axis.positions(xs)
    for bound, fill in ((high, None), (low, "tonexty")):
        fig.add_trace(
            go.Scatter(
                x=layers,
                y=data[bound].to_list(),
                mode="lines",
                line={"width": 0},
                fill=fill,
                fillcolor=_rgba(color, BAND_OPACITY),
                hoverinfo="skip",
                showlegend=False,
                legendgroup=name,
            ),
            row=row,
            col=col,
        )
    fig.add_trace(
        go.Scatter(
            x=layers,
            y=data[mean].to_list(),
            mode="lines+markers",
            line={"color": color, "width": 2},
            marker={
                "size": 7,
                "color": color,
                "line": {"color": SURFACE, "width": 1.5},
            },
            name=name,
            legendgroup=name,
            showlegend=show_legend,
            text=axis.text(xs),
            customdata=np.stack([data[low], data[high]], axis=1),
            hovertemplate=hover,
        ),
        row=row,
        col=col,
    )


def plot_triangle(
    triangle_curve_values: pl.DataFrame,
    num_epochs: int,
    axis: XAxis,
    title_prefix: str = "",
) -> go.Figure:
    """Rows: position t of the adjective class on the noun-verb axis and
    its distinctness h (distance from the axis, relative to the noun-verb
    distance); columns: probe sets. The energy distances they are computed
    from are in the energy row of the separation-metric curves.
    """
    probe_sets = [
        p
        for p in probe_set_order()
        if p in set(triangle_curve_values["probe_set"])
    ]
    adj_color = ROLE_COLORS["ADJ"]
    fig = make_subplots(
        rows=2,
        cols=len(probe_sets),
        shared_yaxes="rows",
        subplot_titles=probe_sets,
        horizontal_spacing=0.025,
        vertical_spacing=0.12,
    )
    for col, probe_set in enumerate(probe_sets, start=1):
        d = triangle_curve_values.filter(
            pl.col("probe_set") == probe_set
        ).sort(axis.column)
        for row, quantity, label in (
            (1, "t", "position"),
            (2, "h", "distinctness"),
        ):
            _add_band_line(
                fig,
                row=row,
                col=col,
                axis=axis,
                data=d,
                mean=f"{quantity}_mean",
                low=f"{quantity}_min",
                high=f"{quantity}_max",
                color=adj_color,
                name=label,
                show_legend=False,
                hover=(
                    f"<b>{probe_set}</b> · ADJ {label}<br>"
                    f"{axis.hover()}: %{{y:.3f}}<br>"
                    "Seed range %{customdata[0]:.3f}-%{customdata[1]:.3f}"
                    "<extra></extra>"
                ),
            )
        # Reference lines: NOUN (0), midpoint, VERB (1); on the axis (0)
        for y, dash in ((0.0, "solid"), (0.5, "dot"), (1.0, "solid")):
            fig.add_hline(
                y=y,
                line={"color": CHANCE_COLOR, "width": 1, "dash": dash},
                row=1,
                col=col,
            )
        fig.add_hline(
            y=0.0,
            line={"color": CHANCE_COLOR, "width": 1},
            row=2,
            col=col,
        )
    # Name the ends of the noun-verb axis next to the last column
    for y, text in ((0.0, "NOUN"), (1.0, "VERB")):
        fig.add_annotation(
            x=len(axis.values) - 1,
            y=y,
            text=text,
            showarrow=False,
            xanchor="left",
            xshift=10,
            font={"color": TEXT_SECONDARY, "size": 12},
            row=1,
            col=len(probe_sets),
        )
    fig.update_yaxes(title_text="Position of ADJ on N-V axis", row=1, col=1)
    fig.update_yaxes(title_text="Distinctness of ADJ", row=2, col=1)
    for col in range(1, len(probe_sets) + 1):
        fig.update_xaxes(title_text=axis.title, row=2, col=col)
    _set_x_ticks(fig, axis)
    fig.update_layout(
        title={
            "text": (
                f"{title_prefix}Adjectives relative to nouns and verbs (epoch "
                f"{num_epochs}; from energy distances averaged over "
                "subsamples; line: mean over seeds, band: min-max over "
                "seeds)"
            ),
            "font": {"size": 15},
        }
    )
    _style(fig, width=300 * len(probe_sets) + 140, height=2 * 300 + 150)
    # No legend (single series), so less space above the subplots
    fig.update_layout(margin_t=90)
    return fig


def plot_point_clouds(
    lang: str,
    probe_set: str,
    seed: int,
    subsample: int,
    panels: list[tuple[int, ModelSetup, int]],
    axis: XAxis,
    title_prefix: str = "",
) -> go.Figure:
    """PCA, UMAP and t-SNE projections of one subsample's tokens (all three
    classes of the probe set), one row per (x value, setup, layer) in
    `panels`:
    the layers of one model, or the single layer of the word2vec models of
    several window sizes. Qualitative only.
    """
    first_setup = panels[0][1]
    subsamples, _ = load_subsamples(
        get_subsample_path(
            analysis_dir=first_setup.analysis_dir(lang), seed=seed
        )
    )
    # The targets (and so the metadata) are the same for all setups
    metadata = pl.read_parquet(
        first_setup.embedding_dir(
            lang=lang, seed=seed, epoch=first_setup.num_epochs
        )
        / METADATA_FILE
    )

    roles = PROBE_SETS[lang][probe_set]
    role_rows = {
        role: subsamples[name][subsample] for role, name in roles.items()
    }
    rows = np.concatenate(list(role_rows.values()))
    role_of_row = np.concatenate(
        [[role] * len(r) for role, r in role_rows.items()]
    )
    tags = metadata["tag"].to_numpy()[rows]
    forms = metadata["form"].to_numpy()[rows]
    # Components of a balanced adjective bin, told apart by symbol
    components = BALANCED_BINS[lang].get(roles["ADJ"], (roles["ADJ"],))

    titles = []
    for x_value, _, _ in panels:
        titles += [
            f"{axis.title} {x_value} · PCA",
            f"{axis.title} {x_value} · UMAP",
            f"{axis.title} {x_value} · t-SNE",
        ]
    fig = make_subplots(
        rows=len(panels),
        cols=len(PROJECTIONS),
        subplot_titles=titles,
        horizontal_spacing=0.06,
        vertical_spacing=0.06,
    )
    for i, (x_value, setup, layer) in enumerate(panels, start=1):
        embedding_dir = setup.embedding_dir(
            lang=lang, seed=seed, epoch=setup.num_epochs
        )
        embeddings = np.load(embedding_dir / EMBEDDINGS_FILE, mmap_mode="r")
        with np.load(embedding_dir / CENTERING_FILE) as centering:
            means = centering["mean"]
        x = preprocess(
            layer_embeddings=np.asarray(embeddings[layer, rows]),
            mean=means[layer],
        )
        pca = PCA(n_components=2)
        projections = {"PCA": pca.fit_transform(x)}
        variance = pca.explained_variance_ratio_
        # One stream per method, probe set, subsample and layer (or window
        # size); library defaults otherwise
        umap_state, tsne_state = (
            int(
                keyed_rng(
                    seed, method, lang, probe_set, subsample, x_value
                ).integers(2**31 - 1)
            )
            for method in ("umap", "tsne")
        )
        # Set n_jobs=-1 to avoid UMAP warning
        projections["UMAP"] = UMAP(
            n_components=2, random_state=umap_state, n_jobs=1
        ).fit_transform(x)
        projections["t-SNE"] = TSNE(
            n_components=2, random_state=tsne_state
        ).fit_transform(x)
        fig.layout.annotations[len(PROJECTIONS) * (i - 1)].text = (
            f"{axis.title} {x_value} · PCA (PC1 {variance[0]:.0%}, "
            f"PC2 {variance[1]:.0%})"
        )
        for j, xy in enumerate(projections.values(), start=1):
            for role in ("NOUN", "VERB", "ADJ"):
                mask = role_of_row == role
                groups = (
                    [
                        (
                            component,
                            mask
                            & np.isin(tags, TRACKED_CLASSES[lang][component]),
                            COMPONENT_SYMBOLS[k],
                        )
                        for k, component in enumerate(components)
                    ]
                    if role == "ADJ" and len(components) > 1
                    else [(roles[role], mask, "circle")]
                )
                for name, group_mask, symbol in groups:
                    fig.add_trace(
                        go.Scatter(
                            x=xy[group_mask, 0],
                            y=xy[group_mask, 1],
                            mode="markers",
                            marker={
                                "size": 6,
                                "color": ROLE_COLORS[role],
                                "symbol": symbol,
                                "opacity": 0.75,
                                "line": {"color": SURFACE, "width": 0.5},
                            },
                            name=name,
                            legendgroup=name,
                            showlegend=i == 1 and j == 1,
                            customdata=np.stack(
                                [forms[group_mask], tags[group_mask]], axis=1
                            ),
                            hovertemplate=(
                                f"<b>%{{customdata[0]}}</b> "
                                f"(%{{customdata[1]}}, {name})"
                                "<extra></extra>"
                            ),
                        ),
                        row=i,
                        col=j,
                    )
    fig.update_layout(
        title={
            "text": (
                f"{title_prefix}{probe_set}: seed {seed}, subsample "
                f"{subsample} ({len(role_rows['NOUN'])} tokens per class; "
                "qualitative)"
            ),
            "font": {"size": 15},
        }
    )
    _style(fig, width=1300, height=380 * len(panels) + 150)
    # Projection coordinates have no meaningful scale
    fig.update_xaxes(showticklabels=False, ticks="", showgrid=False)
    fig.update_yaxes(showticklabels=False, showgrid=False)
    return fig


def _plot_all(
    results: pl.DataFrame,
    axis: XAxis,
    num_epochs: int,
    robustness_epochs: tuple[int, ...],
    figure_dir: Path,
    title_prefix: str,
    point_cloud_panels: list[tuple[int, ModelSetup, int]],
    visual_seed: int,
    visual_subsample: int,
    skip_point_clouds: bool,
    overwrite: bool,
    verbose: bool,
) -> None:
    seed_values = seed_level(results, x=axis.column)
    curve_values = curves(seed_values, epoch=num_epochs, x=axis.column)
    figure_dir.mkdir(parents=True, exist_ok=True)
    # Table views of the plotted values
    seed_values.write_csv(figure_dir / "sm_seed_level.csv")
    curve_values.write_csv(figure_dir / "sm_curves.csv")

    stem = figure_dir / "sm_curves"
    if overwrite or not Path(f"{stem}.html").exists():
        _write(
            plot_sm_curves(curve_values, num_epochs, axis, title_prefix),
            stem,
            verbose,
        )
    # Position and distinctness of the adjective class (energy-based)
    if ENERGY_METRIC in set(seed_values["sm"]):
        triangle_values = triangle_seed_level(seed_values, x=axis.column)
        triangle_curve_values = triangle_curves(
            triangle_values, epoch=num_epochs, x=axis.column
        )
        triangle_values.write_csv(figure_dir / "triangle_seed_level.csv")
        triangle_curve_values.write_csv(figure_dir / "triangle_curves.csv")
        stem = figure_dir / "triangle"
        if overwrite or not Path(f"{stem}.html").exists():
            _write(
                plot_triangle(
                    triangle_curve_values, num_epochs, axis, title_prefix
                ),
                stem,
                verbose,
            )
    stem = figure_dir / f"robustness_seed_{ROBUSTNESS_SEED}"
    if overwrite or not Path(f"{stem}.html").exists():
        _write(
            plot_robustness(
                seed_values,
                ROBUSTNESS_SEED,
                [*robustness_epochs, num_epochs],
                axis,
                title_prefix,
            ),
            stem,
            verbose,
        )
    if skip_point_clouds:
        return
    for probe_set in probe_set_order():
        stem = (
            figure_dir
            / "point_clouds"
            / f"{probe_set}_seed_{visual_seed}_subsample_{visual_subsample}"
        )
        if not overwrite and Path(f"{stem}.html").exists():
            continue
        if verbose:
            tqdm.write(f"Projecting {probe_set}...")
        fig = plot_point_clouds(
            lang=_language_of(probe_set),
            probe_set=probe_set,
            seed=visual_seed,
            subsample=visual_subsample,
            panels=point_cloud_panels,
            axis=axis,
            title_prefix=title_prefix,
        )
        _write(fig, stem, verbose)


def plot_results(
    corpus_size: int,
    min_freq: int,
    num_epochs: int,
    subsample_size: int,
    type_cap: int,
    num_subsamples: int,
    visual_seed: int,
    visual_subsample: int,
    visual_layers: list[int],
    skip_point_clouds: bool,
    overwrite: bool,
    verbose: bool,
) -> None:
    """Figures and tables of the ModernBERT models, over layers."""
    analysis_params = {
        "corpus_size": corpus_size,
        "min_freq": min_freq,
        "num_epochs": num_epochs,
        "subsample_size": subsample_size,
        "type_cap": type_cap,
        "num_subsamples": num_subsamples,
    }
    setup = make_setup(
        family="modernbert",
        corpus_size=corpus_size,
        min_freq=min_freq,
        num_epochs=num_epochs,
        subsample_size=subsample_size,
        type_cap=type_cap,
        num_subsamples=num_subsamples,
    )
    results = load_results(setup=setup, verbose=verbose)
    _plot_all(
        results=results,
        axis=layer_axis(results["layer"].n_unique()),
        num_epochs=num_epochs,
        robustness_epochs=setup.robustness_epochs,
        figure_dir=get_figure_dir(**analysis_params),
        title_prefix="",
        point_cloud_panels=[(layer, setup, layer) for layer in visual_layers],
        visual_seed=visual_seed,
        visual_subsample=visual_subsample,
        skip_point_clouds=skip_point_clouds,
        overwrite=overwrite,
        verbose=verbose,
    )


def plot_w2v_results(
    corpus_size: int,
    min_freq: int,
    num_epochs: int,
    subsample_size: int,
    type_cap: int,
    num_subsamples: int,
    arch: str,
    visual_seed: int,
    visual_subsample: int,
    visual_windows: list[int],
    skip_point_clouds: bool,
    overwrite: bool,
    verbose: bool,
) -> None:
    """Figures and tables of the word2vec models of one architecture, over
    window sizes; otherwise as for ModernBERT.
    """
    analysis_params = {
        "corpus_size": corpus_size,
        "min_freq": min_freq,
        "num_epochs": num_epochs,
        "subsample_size": subsample_size,
        "type_cap": type_cap,
        "num_subsamples": num_subsamples,
    }
    setups = {
        window: make_setup(
            family="word2vec",
            corpus_size=corpus_size,
            min_freq=min_freq,
            num_epochs=num_epochs,
            subsample_size=subsample_size,
            type_cap=type_cap,
            num_subsamples=num_subsamples,
            arch=arch,
            window=window,
        )
        for window in WINDOW_AXIS.values
    }
    _plot_all(
        results=load_w2v_results(setups=setups, verbose=verbose),
        axis=WINDOW_AXIS,
        num_epochs=num_epochs,
        robustness_epochs=setups[WINDOW_AXIS.values[0]].robustness_epochs,
        figure_dir=get_w2v_figure_dir(arch=arch, **analysis_params),
        title_prefix=f"word2vec {W2V_ARCH_LABELS[arch]} · ",
        point_cloud_panels=[
            (window, setups[window], 0) for window in visual_windows
        ],
        visual_seed=visual_seed,
        visual_subsample=visual_subsample,
        skip_point_clouds=skip_point_clouds,
        overwrite=overwrite,
        verbose=verbose,
    )

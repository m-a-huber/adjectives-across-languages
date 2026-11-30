from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots
from pypdf import PdfWriter
from pypdf.generic import NameObject
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from tqdm import tqdm
from umap import UMAP

from config import (
    ADMISSIBLE_LANGS,
    BALANCED_BINS,
    MODERNBERT_ANALYSIS_OUT_DIR,
    MODERNBERT_VS_W2V_DIR,
    PROBE_SETS,
    ROBUSTNESS_SEED,
    TRACKED_CLASSES,
    W2V_ANALYSIS_OUT_DIR,
    W2V_VS_MODERNBERT_DIR,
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
# Abbreviations of the word classes in figure labels, as in the paper
ROLE_ABBREVIATIONS = {"ADJ": "A", "NOUN": "N", "VERB": "V"}
PAIR_LABELS = {
    pair: f"{ROLE_ABBREVIATIONS[role_a]}–{ROLE_ABBREVIATIONS[role_b]}"  # ruff: ignore[ambiguous-unicode-character-string]
    for pair, (role_a, role_b) in PAIRS.items()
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

# Metrics comparable across word2vec and modernBERT (not the energy distance)
COMBINED_METRICS = ("knn_purity", "linsep")
# The embedding output: a static lookup per word type, unlike the layers above
STATIC_LAYER = 0
# The slot of the reference family, right of the last x value (in x-axis
# positions, for the window sizes; scaled up for longer axes): the separator's
# distance to the slot's first range bar, the distance between neighbouring
# range bars and the margin after the last one
REFERENCE_SLOT_GAP = 0.4
REFERENCE_BAR_SPACING = 0.4
REFERENCE_SLOT_MARGIN = 0.3
REFERENCE_NUM_BARS = len(PAIRS)
REFERENCE_BAR_OPACITY = 0.4
# Line-end labels must stay apart on the panels' fixed y-range, which the
# word2vec curves fill only partly
REFERENCE_LABEL_GAP = 0.03


@dataclass(frozen=True)
class XAxis:
    """What the curves run over: the layers of the modernBERT models, or the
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


def _untag_pdf(
    path: Path,
) -> None:
    """Remove the accessibility tags (structure tree) that Kaleido's
    Chromium backend adds to PDFs. dvipdfmx (used by XeLaTeX) can't embed
    them and warns "PDF file is tagged... Ignoring tags." for every figure.
    """
    writer = PdfWriter(clone_from=path)
    root = writer.root_object
    for key in ("/StructTreeRoot", "/MarkInfo"):
        root.pop(NameObject(key), None)
    for page in writer.pages:
        page.pop(NameObject("/StructParents"), None)
    # Drop the now unreferenced structure elements
    writer.compress_identical_objects(
        remove_duplicates=False, remove_unreferenced=True
    )
    writer.write(path)


def write(
    fig: go.Figure,
    path_stem: Path,
    verbose: bool,
) -> None:
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(f"{path_stem}.html", include_plotlyjs="cdn")
    for fmt in STATIC_FORMATS:
        fig.write_image(f"{path_stem}.{fmt}", scale=2 if fmt == "png" else 1)
        if fmt == "pdf":
            _untag_pdf(Path(f"{path_stem}.pdf"))
    if verbose:
        tqdm.write(
            f"Saved {path_stem.name} "
            f"({', '.join(('html', *STATIC_FORMATS))}) to {path_stem.parent}"
        )


def _spread(
    labels: list[tuple[float, str, int]],
    min_gap: float,
    floor: float | None = None,
) -> list[tuple[float, str, int]]:
    """Nudge label y-positions apart so neighbouring labels are at least
    `min_gap` apart, keeping their order and staying centred on the data,
    but not below `floor` (if given), so that no label leaves the plot.
    """
    labels = sorted(labels)
    ys = [y for y, _, _ in labels]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    shift = (sum(y for y, _, _ in labels) - sum(ys)) / len(ys)
    if floor is not None:
        shift = max(shift, floor - ys[0])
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
    min_label_gap: float | None = None,
) -> go.Figure:
    """One row per metric, one column per probe set: per class pair, the
    mean of the seed-level values over layers (or window sizes), with their
    range as a band. `min_label_gap`: minimum distance on the y-axis between
    line-end labels (default: relative to the span of the plotted values).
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
        min_gap = 0.06 * span if min_label_gap is None else min_label_gap
        floor = metric_values["min"].to_numpy().min()
        for y, pair, x in _spread(labels, min_gap=min_gap, floor=floor):
            fig.add_annotation(
                x=x,
                y=y,
                text=PAIR_LABELS[pair],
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
                    f"<b>{probe_set}</b> · A {label}<br>"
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
    for y, text in ((0.0, "N"), (1.0, "V")):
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
    fig.update_yaxes(
        title_text="Position of A on N–V axis",  # ruff: ignore[ambiguous-unicode-character-string]
        row=1,
        col=1,
    )
    fig.update_yaxes(title_text="Distinctness of A", row=2, col=1)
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
        write(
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
            write(
                plot_triangle(
                    triangle_curve_values, num_epochs, axis, title_prefix
                ),
                stem,
                verbose,
            )
    stem = figure_dir / f"robustness_seed_{ROBUSTNESS_SEED}"
    if overwrite or not Path(f"{stem}.html").exists():
        write(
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
        write(fig, stem, verbose)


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
    """Figures and tables of the modernBERT models, over layers."""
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
    window sizes; otherwise as for modernBERT.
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


@dataclass(frozen=True)
class Reference:
    """Summary over x values of the family shown in the slot of a figure."""

    # One row per quantity, from `summarize_over`
    values: pl.DataFrame
    # Name of the model family, as the slot's tick label
    name: str
    # What the summary runs over, in legends and hover labels
    span: str
    # Column of the x value the summary runs over
    column: str


def summarize_over(
    curve_values: pl.DataFrame,
    x: str,
    keys: list[str],
) -> pl.DataFrame:
    """Per combination of `keys`: the median, minimum and maximum over the x
    values of `x` of the means over seeds (column `mean`).
    """
    return (
        curve_values.group_by(keys)
        .agg(
            median=pl.col("mean").median(),
            min=pl.col("mean").min(),
            max=pl.col("mean").max(),
            **{
                f"min_{x}": pl.col(x).sort_by("mean").first(),
                f"max_{x}": pl.col(x).sort_by("mean").last(),
                f"num_{x}s": pl.len(),
            },
        )
        .sort(keys)
    )


def modernbert_reference(
    curve_values: pl.DataFrame,
    keys: list[str],
) -> pl.DataFrame:
    """`summarize_over` the contextual layers, and the mean at the static
    layer, which is of another kind and kept apart.
    """
    static = curve_values.filter(pl.col("layer") == STATIC_LAYER).select(
        *keys, pl.col("mean").alias("static_layer")
    )
    return summarize_over(
        curve_values.filter(pl.col("layer") != STATIC_LAYER),
        x="layer",
        keys=keys,
    ).join(static, on=keys, validate="1:1", maintain_order="left")


def _triangle_long(
    triangle_curve_values: pl.DataFrame,
    x: str,
) -> pl.DataFrame:
    """`triangle_curves` with one row per quantity (`t`, `h`), its mean over
    seeds in the column `mean`.
    """
    frames = []
    for quantity in ("t", "h"):
        frames.append(
            triangle_curve_values.select(
                "lang",
                "probe_set",
                x,
                pl.lit(quantity).alias("quantity"),
                pl.col(f"{quantity}_mean").alias("mean"),
            )
        )
    return pl.concat(frames)


def _reference_slot(
    axis: XAxis,
) -> tuple[float, list[float], float]:
    """Positions of the separator and the range bars of the reference slot,
    and the end of the x-axis, with the slot taking up the same share of it
    for all axes.
    """
    scale = (len(axis.values) - 1) / (len(WINDOW_AXIS.values) - 1)
    separator = len(axis.values) - 1 + REFERENCE_SLOT_GAP * scale
    first_bar = separator + REFERENCE_SLOT_GAP * scale
    bars = [
        first_bar + i * REFERENCE_BAR_SPACING * scale
        for i in range(REFERENCE_NUM_BARS)
    ]
    return separator, bars, bars[-1] + REFERENCE_SLOT_MARGIN * scale


def _add_reference_marks(
    fig: go.Figure,
    row: int,
    col: int,
    x: float,
    reference: Reference,
    values: dict,
    color: str,
    heading: str,
    legendgroup: str | None,
) -> None:
    """Range bar and median tick of the reference family, and, if `values`
    has it, the static layer as a circle.
    """
    d = values
    column = reference.column
    has_static = "static_layer" in d
    static_hover = (
        f"<br>Layer {STATIC_LAYER}: {d['static_layer']:.3f}"
        if has_static
        else ""
    )
    hover = (
        f"{heading}<br>"
        f"{reference.name} {reference.span}: median {d['median']:.3f}, "
        f"min {d['min']:.3f} ({column} {d[f'min_{column}']}), "
        f"max {d['max']:.3f} ({column} {d[f'max_{column}']})"
        f"{static_hover}<extra></extra>"
    )
    common = {"showlegend": False, "legendgroup": legendgroup}
    fig.add_trace(
        go.Scatter(
            x=[x, x],
            y=[d["min"], d["max"]],
            mode="lines",
            line={
                "color": _rgba(color, REFERENCE_BAR_OPACITY),
                "width": 8,
            },
            hoverinfo="skip",
            **common,
        ),
        row=row,
        col=col,
    )
    fig.add_trace(
        go.Scatter(
            x=[x],
            y=[d["median"]],
            mode="markers",
            marker={
                "symbol": "line-ew",
                "size": 14,
                "line": {"color": color, "width": 2.5},
            },
            hovertemplate=hover,
            **common,
        ),
        row=row,
        col=col,
    )
    if not has_static:
        return
    fig.add_trace(
        go.Scatter(
            x=[x],
            y=[d["static_layer"]],
            mode="markers",
            marker={
                "symbol": "circle-open",
                "size": 8,
                "color": color,
                "line": {"width": 2},
            },
            hovertemplate=hover,
            **common,
        ),
        row=row,
        col=col,
    )


def _add_reference_legend(
    fig: go.Figure,
    reference: Reference,
    color: str,
) -> None:
    """Legend keys of the reference marks, whose traces have none."""
    entries = [
        (
            f"{reference.name} {reference.span}: range",
            {
                "mode": "lines",
                "line": {
                    "color": _rgba(color, REFERENCE_BAR_OPACITY),
                    "width": 8,
                },
            },
        ),
        (
            f"{reference.name} {reference.span}: median",
            {
                "mode": "markers",
                "marker": {
                    "symbol": "line-ew",
                    "size": 14,
                    "line": {"color": color, "width": 2.5},
                },
            },
        ),
    ]
    if "static_layer" in reference.values.columns:
        entries.append(
            (
                f"{reference.name} layer {STATIC_LAYER}",
                {
                    "mode": "markers",
                    "marker": {
                        "symbol": "circle-open",
                        "size": 8,
                        "color": color,
                        "line": {"width": 2},
                    },
                },
            )
        )
    for name, style in entries:
        fig.add_trace(
            # A group of its own, for a horizontal legend
            go.Scatter(
                x=[None], y=[None], name=name, legendgroup=name, **style
            ),
            row=1,
            col=1,
        )


def _set_reference_axis(
    fig: go.Figure,
    axis: XAxis,
    reference: Reference,
    num_cols: int,
) -> None:
    """Extend the x-axes by the reference slot and widen the figure for it."""
    _, bars, end = _reference_slot(axis)
    fig.update_xaxes(
        tickvals=[*range(len(axis.values)), bars[1]],
        ticktext=[*map(str, axis.values), reference.name],
        range=[-0.3, end],
    )
    fig.update_layout(width=(300 + 15 * len(axis.values)) * num_cols + 140)


def plot_sm_curves_with_reference(
    curve_values: pl.DataFrame,
    reference: Reference,
    axis: XAxis,
    num_epochs: int,
    title_prefix: str,
) -> go.Figure:
    """The curves of `plot_sm_curves`, with a slot for the other model family
    right of the last x value in every panel: it doesn't run over the same
    x values, and one range bar per pair side by side keeps the pairs'
    ranges, which overlap, apart.
    """
    fig = plot_sm_curves(
        curve_values,
        num_epochs,
        axis,
        title_prefix,
        min_label_gap=REFERENCE_LABEL_GAP,
    )
    metrics = [m for m in SEPARATION_METRICS if m in set(curve_values["sm"])]
    probe_sets = [
        p for p in probe_set_order() if p in set(curve_values["probe_set"])
    ]
    separator, bars, _ = _reference_slot(axis)
    for row, metric in enumerate(metrics, start=1):
        for col, probe_set in enumerate(probe_sets, start=1):
            fig.add_vline(
                x=separator,
                line={"color": GRID_COLOR, "width": 1},
                row=row,
                col=col,
            )
            panel = reference.values.filter(
                (pl.col("sm") == metric) & (pl.col("probe_set") == probe_set)
            )
            for pair, x in zip(PAIRS, bars, strict=True):
                rows = panel.filter(pl.col("pair") == pair).to_dicts()
                if not rows:
                    continue
                _add_reference_marks(
                    fig,
                    row=row,
                    col=col,
                    x=x,
                    reference=reference,
                    values=rows[0],
                    color=PAIR_COLORS[pair],
                    heading=f"<b>{probe_set}</b> · {PAIR_LABELS[pair]}",
                    legendgroup=pair,
                )
    # Neutral, as the keys apply to all pairs
    _add_reference_legend(fig, reference, CHANCE_COLOR)
    _set_reference_axis(fig, axis, reference, len(probe_sets))
    fig.update_layout(
        title={
            "text": (
                f"{title_prefix}Separation of word classes by "
                f"{axis.title.lower()}, with {reference.name} for reference "
                f"(epoch {num_epochs}; line: mean over seeds, band: min-max "
                "over seeds; dashed: chance)"
            ),
            "font": {"size": 15},
        },
    )
    return fig


def plot_triangle_with_reference(
    triangle_curve_values: pl.DataFrame,
    reference: Reference,
    axis: XAxis,
    num_epochs: int,
    title_prefix: str,
) -> go.Figure:
    """The curves of `plot_triangle`, with a slot for the other model family
    right of the last x value in every panel.
    """
    fig = plot_triangle(triangle_curve_values, num_epochs, axis, title_prefix)
    probe_sets = [
        p
        for p in probe_set_order()
        if p in set(triangle_curve_values["probe_set"])
    ]
    separator, bars, end = _reference_slot(axis)
    adj_color = ROLE_COLORS["ADJ"]
    for row, quantity, label in (
        (1, "t", "position"),
        (2, "h", "distinctness"),
    ):
        for col, probe_set in enumerate(probe_sets, start=1):
            fig.add_vline(
                x=separator,
                line={"color": GRID_COLOR, "width": 1},
                row=row,
                col=col,
            )
            rows = reference.values.filter(
                (pl.col("quantity") == quantity)
                & (pl.col("probe_set") == probe_set)
            ).to_dicts()
            _add_reference_marks(
                fig,
                row=row,
                col=col,
                x=bars[1],
                reference=reference,
                values=rows[0],
                color=adj_color,
                heading=f"<b>{probe_set}</b> · A {label}",
                legendgroup=None,
            )
    _add_reference_legend(fig, reference, adj_color)
    _set_reference_axis(fig, axis, reference, len(probe_sets))
    # Past the end of the axis, as the reference lines now reach it
    fig.for_each_annotation(
        lambda annotation: annotation.update(x=end),
        selector=lambda annotation: annotation.text in ("N", "V"),
    )
    fig.update_layout(
        title={
            "text": (
                f"{title_prefix}Adjectives relative to nouns and verbs, with "
                f"{reference.name} for reference (epoch {num_epochs}; from "
                "energy distances averaged over subsamples; line: mean over "
                "seeds, band: min-max over seeds)"
            ),
            "font": {"size": 15},
        },
        # With a legend, unlike `plot_triangle`
        margin_t=130,
        showlegend=True,
    )
    return fig


def write_if_needed(
    fig: Callable[[], go.Figure],
    stem: Path,
    overwrite: bool,
    verbose: bool,
) -> None:
    if overwrite or not Path(f"{stem}.html").exists():
        write(fig(), stem, verbose)


def plot_combined_results(
    corpus_size: int,
    min_freq: int,
    modernbert_num_epochs: int,
    w2v_num_epochs: int,
    subsample_size: int,
    type_cap: int,
    num_subsamples: int,
    archs: list[str],
    overwrite: bool,
    verbose: bool,
) -> None:
    """Per word2vec architecture, the curves of each model family with a
    summary of the other one for reference: of the metrics in
    `COMBINED_METRICS`, and of the triangle quantities, which as ratios of
    energy distances don't depend on their scale. The triangle figures leave
    out the static layer, where these are ill-conditioned and not interpreted.
    Also writes tables of the plotted values.
    """
    is_combined = pl.col("sm").is_in(COMBINED_METRICS)
    sm_keys = ["lang", "probe_set", "pair", "sm"]
    triangle_keys = ["lang", "probe_set", "quantity"]
    setup = make_setup(
        family="modernbert",
        corpus_size=corpus_size,
        min_freq=min_freq,
        num_epochs=modernbert_num_epochs,
        subsample_size=subsample_size,
        type_cap=type_cap,
        num_subsamples=num_subsamples,
    )
    results = load_results(setup, verbose)
    seed_values = seed_level(results)
    modernbert_curves = curves(
        seed_values.filter(is_combined), epoch=modernbert_num_epochs
    )
    modernbert_triangle = triangle_curves(
        triangle_seed_level(seed_values), epoch=modernbert_num_epochs
    ).filter(pl.col("layer") != STATIC_LAYER)
    modernbert_sm_reference = Reference(
        values=modernbert_reference(modernbert_curves, keys=sm_keys),
        name="modernBERT",
        span=f"layers above {STATIC_LAYER}",
        column="layer",
    )
    modernbert_triangle_reference = Reference(
        values=summarize_over(
            _triangle_long(modernbert_triangle, x="layer"),
            x="layer",
            keys=triangle_keys,
        ),
        name="modernBERT",
        span=f"layers above {STATIC_LAYER}",
        column="layer",
    )
    layers = layer_axis(results["layer"].n_unique())
    contextual_layers = XAxis(
        column="layer",
        title="Layer",
        values=tuple(v for v in layers.values if v != STATIC_LAYER),
        labelled=True,
    )

    w2v_dir = Path(W2V_VS_MODERNBERT_DIR)
    modernbert_dir = Path(MODERNBERT_VS_W2V_DIR)
    w2v_dir.mkdir(parents=True, exist_ok=True)
    modernbert_dir.mkdir(parents=True, exist_ok=True)
    modernbert_sm_reference.values.write_csv(
        w2v_dir / "modernbert_reference.csv"
    )
    modernbert_triangle_reference.values.write_csv(
        w2v_dir / "modernbert_triangle_reference.csv"
    )
    modernbert_curves.write_csv(modernbert_dir / "sm_curves_modernbert.csv")
    modernbert_triangle.write_csv(
        modernbert_dir / "triangle_curves_modernbert.csv"
    )

    for arch in archs:
        setups = {
            window: make_setup(
                family="word2vec",
                corpus_size=corpus_size,
                min_freq=min_freq,
                num_epochs=w2v_num_epochs,
                subsample_size=subsample_size,
                type_cap=type_cap,
                num_subsamples=num_subsamples,
                arch=arch,
                window=window,
            )
            for window in WINDOW_AXIS.values
        }
        w2v_name = f"word2vec {W2V_ARCH_LABELS[arch]}"
        seed_values = seed_level(
            load_w2v_results(setups, verbose), x=WINDOW_AXIS.column
        )
        w2v_curves = curves(
            seed_values.filter(is_combined),
            epoch=w2v_num_epochs,
            x=WINDOW_AXIS.column,
        )
        w2v_triangle = triangle_curves(
            triangle_seed_level(seed_values, x=WINDOW_AXIS.column),
            epoch=w2v_num_epochs,
            x=WINDOW_AXIS.column,
        )
        w2v_sm_reference = Reference(
            values=summarize_over(
                w2v_curves, x=WINDOW_AXIS.column, keys=sm_keys
            ),
            name=w2v_name,
            span="windows",
            column=WINDOW_AXIS.column,
        )
        w2v_triangle_reference = Reference(
            values=summarize_over(
                _triangle_long(w2v_triangle, x=WINDOW_AXIS.column),
                x=WINDOW_AXIS.column,
                keys=triangle_keys,
            ),
            name=w2v_name,
            span="windows",
            column=WINDOW_AXIS.column,
        )
        for ours, theirs, keys in (
            (w2v_sm_reference, modernbert_sm_reference, sm_keys),
            (
                w2v_triangle_reference,
                modernbert_triangle_reference,
                triangle_keys,
            ),
        ):
            if not ours.values[keys].equals(theirs.values[keys]):
                raise ValueError(
                    f"{w2v_name} and modernBERT results cover different "
                    "probe sets, pairs, metrics or quantities"
                )

        w2v_curves.write_csv(w2v_dir / f"sm_curves_{arch}.csv")
        w2v_triangle.write_csv(w2v_dir / f"triangle_curves_{arch}.csv")
        w2v_sm_reference.values.write_csv(
            modernbert_dir / f"{arch}_reference.csv"
        )
        w2v_triangle_reference.values.write_csv(
            modernbert_dir / f"{arch}_triangle_reference.csv"
        )
        w2v_prefix = f"{w2v_name} · "
        for fig, stem in (
            (
                lambda: plot_sm_curves_with_reference(
                    w2v_curves,
                    modernbert_sm_reference,
                    WINDOW_AXIS,
                    w2v_num_epochs,
                    w2v_prefix,
                ),
                w2v_dir / f"sm_curves_{arch}_with_modernbert",
            ),
            (
                lambda: plot_triangle_with_reference(
                    w2v_triangle,
                    modernbert_triangle_reference,
                    WINDOW_AXIS,
                    w2v_num_epochs,
                    w2v_prefix,
                ),
                w2v_dir / f"triangle_{arch}_with_modernbert",
            ),
            (
                lambda: plot_sm_curves_with_reference(
                    modernbert_curves,
                    w2v_sm_reference,
                    layers,
                    modernbert_num_epochs,
                    "modernBERT · ",
                ),
                modernbert_dir / f"sm_curves_modernbert_with_{arch}",
            ),
            (
                lambda: plot_triangle_with_reference(
                    modernbert_triangle,
                    w2v_triangle_reference,
                    contextual_layers,
                    modernbert_num_epochs,
                    "modernBERT · ",
                ),
                modernbert_dir / f"triangle_modernbert_with_{arch}",
            ),
        ):
            write_if_needed(fig, stem, overwrite, verbose)


# The triangle map: per model family, the vertex of ADJ in the triangle with
# NOUN at (0, 0) and VERB at (1, 0), at the medians of t and h over layers or
# windows, with their ranges as error bars
TRIANGLE_MAP_COLORS = {
    probe_set: "#{:02x}{:02x}{:02x}".format(*cs_wong.dictionary[name])
    for probe_set, name in (
        ("en", "blue"),
        ("eu", "bluish_green"),
        ("zh_JJ+VA", "reddish_purple"),
        ("zh_JJ", "orange"),
        ("zh_VA", "vermillion"),
    )
}
# The sides from the lowest ADJ vertex to NOUN and VERB, kept faint so as not
# to compete with the markers
TRIANGLE_MAP_SIDE_COLOR = TEXT_SECONDARY
TRIANGLE_MAP_SIDE_OPACITY = 0.5
TRIANGLE_MAP_SYMBOLS = {
    "en": "circle",
    "eu": "square",
    "zh_JJ+VA": "diamond",
    "zh_JJ": "triangle-up",
    "zh_VA": "triangle-down",
}
TRIANGLE_MAP_LABELS = {
    "en": "English",
    "eu": "Basque",
    "zh_JJ+VA": "Chinese (JJ+VA)",
    "zh_JJ": "Chinese (JJ)",
    "zh_VA": "Chinese (VA)",
}
TRIANGLE_MAP_T_RANGE = (-0.1, 1.1)
# Starts below 0 so that the markers of NOUN and VERB at h = 0 are not cut off
TRIANGLE_MAP_H_RANGE = (-0.06, 1.55)


def plot_triangle_map(
    references: dict[str, pl.DataFrame],
) -> go.Figure:
    """One panel per model family (keys of `references`, in order), each
    with one point per probe set at the medians of t and h and error bars
    spanning their minima and maxima. `references` holds tables from
    `summarize_over` of `_triangle_long`. The panels share their axes and
    have an equal aspect ratio, so that the triangle is not distorted.
    """
    names = list(references)
    probe_sets = probe_set_order()
    fig = make_subplots(
        rows=1,
        cols=len(names),
        subplot_titles=names,
        horizontal_spacing=0.04,
        shared_yaxes=True,
    )
    for col, name in enumerate(names, start=1):
        values = references[name]
        x_axis = "x" if col == 1 else f"x{col}"
        fig.add_trace(
            go.Scatter(
                x=[0.0, 1.0],
                y=[0.0, 0.0],
                mode="lines+markers",
                line={"color": TEXT_PRIMARY, "width": 2},
                marker={"color": TEXT_PRIMARY, "size": 8},
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=col,
        )
        fig.add_shape(
            type="line",
            x0=0.5,
            x1=0.5,
            y0=TRIANGLE_MAP_H_RANGE[0],
            y1=TRIANGLE_MAP_H_RANGE[1],
            line={"color": CHANCE_COLOR, "width": 1, "dash": "dash"},
            row=1,
            col=col,
        )
        stats = {}
        for probe_set in probe_sets:
            stats[probe_set] = {}
            for quantity in ("t", "h"):
                rows = values.filter(
                    (pl.col("probe_set") == probe_set)
                    & (pl.col("quantity") == quantity)
                )
                if rows.height != 1:
                    raise ValueError(
                        f"{name}: expected one row for {probe_set}, "
                        f"{quantity}, got {rows.height}"
                    )
                stats[probe_set][quantity] = rows.row(0, named=True)
        # Faint sides from the lowest ADJ vertex to NOUN and VERB, completing
        # its triangle as an illustration (the other vertices' triangles are
        # left out to avoid clutter); added before all markers so that they
        # lie beneath them
        lowest = min(probe_sets, key=lambda ps: stats[ps]["h"]["median"])
        fig.add_trace(
            go.Scatter(
                x=[0.0, stats[lowest]["t"]["median"], 1.0],
                y=[0.0, stats[lowest]["h"]["median"], 0.0],
                mode="lines",
                line={"color": TRIANGLE_MAP_SIDE_COLOR, "width": 1.5},
                opacity=TRIANGLE_MAP_SIDE_OPACITY,
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=col,
        )
        for probe_set in probe_sets:
            t, h = stats[probe_set]["t"], stats[probe_set]["h"]
            color = TRIANGLE_MAP_COLORS[probe_set]
            fig.add_trace(
                go.Scatter(
                    x=[t["median"]],
                    y=[h["median"]],
                    mode="markers",
                    marker={
                        "color": color,
                        "symbol": TRIANGLE_MAP_SYMBOLS[probe_set],
                        "size": 10,
                    },
                    error_x={
                        "type": "data",
                        "symmetric": False,
                        "array": [t["max"] - t["median"]],
                        "arrayminus": [t["median"] - t["min"]],
                        "color": color,
                        "thickness": 1.5,
                        "width": 3,
                    },
                    error_y={
                        "type": "data",
                        "symmetric": False,
                        "array": [h["max"] - h["median"]],
                        "arrayminus": [h["median"] - h["min"]],
                        "color": color,
                        "thickness": 1.5,
                        "width": 3,
                    },
                    name=TRIANGLE_MAP_LABELS[probe_set],
                    legendgroup=probe_set,
                    showlegend=col == 1,
                    hovertemplate=(
                        f"{name} · {TRIANGLE_MAP_LABELS[probe_set]}<br>"
                        f"t: median {t['median']:.3f} "
                        f"[{t['min']:.3f}, {t['max']:.3f}]<br>"
                        f"h: median {h['median']:.3f} "
                        f"[{h['min']:.3f}, {h['max']:.3f}]<extra></extra>"
                    ),
                ),
                row=1,
                col=col,
            )
        fig.update_xaxes(
            range=TRIANGLE_MAP_T_RANGE,
            # NOUN and VERB sit at t = 0 and t = 1
            tickvals=[0, 0.25, 0.5, 0.75, 1],
            ticktext=["<b>N</b>", "0.25", "0.5", "0.75", "<b>V</b>"],
            title_text="Position t",
            row=1,
            col=col,
        )
        fig.update_yaxes(
            range=TRIANGLE_MAP_H_RANGE,
            scaleanchor=x_axis,
            scaleratio=1,
            row=1,
            col=col,
        )
    fig.update_yaxes(title_text="Distinctness h", row=1, col=1)
    # Sized for the full text width of the paper, hence the larger fonts
    width, height = 900, 480
    _style(fig, width=width, height=height)
    fig.update_layout(font={"size": 16})
    fig.update_xaxes(tickfont={"size": 15}, title_font={"size": 17})
    fig.update_yaxes(tickfont={"size": 15}, title_font={"size": 17})
    for annotation in fig.layout.annotations:
        annotation.font = {"color": TEXT_PRIMARY, "size": 17}
    fig.update_layout(
        margin={"l": 70, "r": 15, "t": 40, "b": 100},
        legend={
            "orientation": "h",
            "xref": "paper",
            "x": 0.5,
            "xanchor": "center",
            "yref": "paper",
            "y": -0.24,
            "yanchor": "top",
            "font": {"color": TEXT_PRIMARY, "size": 16},
        },
    )
    return fig

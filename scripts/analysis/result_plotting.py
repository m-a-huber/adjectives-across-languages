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
    ANALYSIS_OUT_DIR,
    BALANCED_BINS,
    PROBE_SETS,
    ROBUSTNESS_EPOCHS,
    ROBUSTNESS_SEED,
    TRACKED_CLASSES,
)
from scripts.analysis.separation_metrics import SEPARATION_METRICS
from scripts.analysis.sm_computation import PAIRS, preprocess
from scripts.analysis.subsampling import (
    get_analysis_dir,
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
    get_embedding_dir,
)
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


def get_figure_dir(
    corpus_size: int,
    min_freq: int,
    num_epochs: int,
    subsample_size: int,
    type_cap: int,
    num_subsamples: int,
) -> Path:
    return Path(
        f"{ANALYSIS_OUT_DIR}/figures/figures_{corpus_size:_}_min_freq_"
        f"{min_freq}_epochs_{num_epochs}_N_{subsample_size}_cap_{type_cap}_"
        f"R_{num_subsamples}"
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


def load_results(
    analysis_params: dict,
    verbose: bool,
) -> pl.DataFrame:
    """All separation-metric values of all languages and metrics found on
    disk, in the long format written by the metric runner.
    """
    frames = []
    for lang in ADMISSIBLE_LANGS:
        sm_dir = (
            get_analysis_dir(lang=lang, **analysis_params)
            / "separation_metrics"
        )
        paths = sorted(sm_dir.glob("*/*.parquet"))
        paths = [p for p in paths if ".tmp" not in p.name]
        if verbose:
            tqdm.write(f"{lang}: {len(paths)} result files in {sm_dir}")
        frames.extend(pl.read_parquet(p) for p in paths)
    if not frames:
        raise FileNotFoundError(
            "No separation-metric results found; run the metrics first"
        )
    return pl.concat(frames)


def seed_level(
    results: pl.DataFrame,
) -> pl.DataFrame:
    """Mean over the subsamples of each (probe set, seed, epoch, layer, pair,
    metric): the seed-level values, the only independent replications.
    """
    return (
        results.group_by(
            ["lang", "probe_set", "seed", "epoch", "layer", "pair", "sm"]
        )
        .agg(
            pl.col("value").mean().alias("value"),
            pl.col("value").std().alias("subsample_sd"),
            pl.len().alias("num_subsamples"),
        )
        .sort(["sm", "probe_set", "pair", "epoch", "seed", "layer"])
    )


def curves(
    seed_values: pl.DataFrame,
    epoch: int,
) -> pl.DataFrame:
    """Mean and range (min-max) of the seed-level values per (probe set,
    layer, pair, metric) at `epoch`.
    """
    return (
        seed_values.filter(pl.col("epoch") == epoch)
        .group_by(["lang", "probe_set", "layer", "pair", "sm"])
        .agg(
            pl.col("value").mean().alias("mean"),
            pl.col("value").min().alias("min"),
            pl.col("value").max().alias("max"),
            pl.col("seed").n_unique().alias("num_seeds"),
        )
        .sort(["sm", "probe_set", "pair", "layer"])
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


def _label_axes(
    fig: go.Figure,
    metrics: list[str],
    num_cols: int,
    num_layers: int,
) -> None:
    for row, metric in enumerate(metrics, start=1):
        fig.update_yaxes(
            title_text=SEPARATION_METRICS[metric].label, row=row, col=1
        )
    for col in range(1, num_cols + 1):
        fig.update_xaxes(title_text="Layer", row=len(metrics), col=col)
    fig.update_xaxes(
        tickmode="array",
        tickvals=list(range(num_layers)),
        range=[-0.3, num_layers - 0.7],
    )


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
) -> go.Figure:
    """One row per metric, one column per probe set: per class pair, the
    mean of the seed-level values over layers, with their range as a band.
    """
    metrics = [m for m in SEPARATION_METRICS if m in set(curve_values["sm"])]
    probe_sets = [
        p for p in probe_set_order() if p in set(curve_values["probe_set"])
    ]
    num_layers = curve_values["layer"].n_unique()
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
                d = panel.filter(pl.col("pair") == pair).sort("layer")
                if d.is_empty():
                    continue
                layers = d["layer"].to_list()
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
                        customdata=np.stack(
                            [d["min"], d["max"], d["num_seeds"]], axis=1
                        ),
                        hovertemplate=(
                            f"<b>{probe_set}</b> · {PAIR_LABELS[pair]}<br>"
                            "Layer %{x}: %{y:.3f}<br>"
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
    _label_axes(fig, metrics, len(probe_sets), num_layers)
    _set_bounded_ranges(fig, metrics, len(probe_sets), curve_values)
    fig.update_layout(
        title={
            "text": (
                f"Separation of word classes by layer (epoch {num_epochs}; "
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
) -> go.Figure:
    """Like the main curves, for one seed at several training lengths (mean
    over subsamples): line style encodes the epoch, colour the class pair.
    """
    data = seed_values.filter(
        (pl.col("seed") == seed) & pl.col("epoch").is_in(epochs)
    )
    metrics = [m for m in SEPARATION_METRICS if m in set(data["sm"])]
    probe_sets = [p for p in probe_set_order() if p in set(data["probe_set"])]
    num_layers = data["layer"].n_unique()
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
                    ).sort("layer")
                    if d.is_empty():
                        continue
                    fig.add_trace(
                        go.Scatter(
                            x=d["layer"].to_list(),
                            y=d["value"].to_list(),
                            mode="lines",
                            line={
                                "color": PAIR_COLORS[pair],
                                "width": 2,
                                "dash": dashes[epoch],
                            },
                            name=f"{PAIR_LABELS[pair]}, epoch {epoch}",
                            showlegend=False,
                            hovertemplate=(
                                f"<b>{probe_set}</b> · {PAIR_LABELS[pair]}, "
                                f"epoch {epoch}<br>"
                                "Layer %{x}: %{y:.3f}<extra></extra>"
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
    _label_axes(fig, metrics, len(probe_sets), num_layers)
    fig.update_layout(
        title={
            "text": (
                f"Robustness to training length (seed {seed}; mean over "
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
    data: pl.DataFrame,
    mean: str,
    low: str,
    high: str,
    color: str,
    name: str,
    show_legend: bool,
    hover: str,
) -> None:
    """Mean line with markers over layers, with a min-max band behind it."""
    layers = data["layer"].to_list()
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
            customdata=np.stack([data[low], data[high]], axis=1),
            hovertemplate=hover,
        ),
        row=row,
        col=col,
    )


def plot_triangle(
    triangle_curve_values: pl.DataFrame,
    num_epochs: int,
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
    num_layers = triangle_curve_values["layer"].n_unique()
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
        ).sort("layer")
        for row, quantity, label in (
            (1, "t", "position"),
            (2, "h", "distinctness"),
        ):
            _add_band_line(
                fig,
                row=row,
                col=col,
                data=d,
                mean=f"{quantity}_mean",
                low=f"{quantity}_min",
                high=f"{quantity}_max",
                color=adj_color,
                name=label,
                show_legend=False,
                hover=(
                    f"<b>{probe_set}</b> · ADJ {label}<br>"
                    "Layer %{x}: %{y:.3f}<br>"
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
            x=num_layers - 1,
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
        fig.update_xaxes(title_text="Layer", row=2, col=col)
    fig.update_xaxes(
        tickmode="array",
        tickvals=list(range(num_layers)),
        range=[-0.3, num_layers - 0.7],
    )
    fig.update_layout(
        title={
            "text": (
                f"Adjectives relative to nouns and verbs (epoch "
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
    layers: list[int],
    analysis_params: dict,
) -> go.Figure:
    """PCA, UMAP and t-SNE projections of one subsample's tokens (all three
    classes of the probe set), one row per layer. Qualitative only.
    """
    num_epochs = analysis_params["num_epochs"]
    subsamples, _ = load_subsamples(
        get_subsample_path(
            analysis_dir=get_analysis_dir(lang=lang, **analysis_params),
            seed=seed,
        )
    )
    embedding_dir = get_embedding_dir(
        lang=lang,
        corpus_size=analysis_params["corpus_size"],
        min_freq=analysis_params["min_freq"],
        num_epochs=num_epochs,
        seed=seed,
        epoch=num_epochs,
    )
    metadata = pl.read_parquet(embedding_dir / METADATA_FILE)
    embeddings = np.load(embedding_dir / EMBEDDINGS_FILE, mmap_mode="r")
    with np.load(embedding_dir / CENTERING_FILE) as centering:
        means = centering["mean"]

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
    for layer in layers:
        titles += [
            f"Layer {layer} · PCA",
            f"Layer {layer} · UMAP",
            f"Layer {layer} · t-SNE",
        ]
    fig = make_subplots(
        rows=len(layers),
        cols=len(PROJECTIONS),
        subplot_titles=titles,
        horizontal_spacing=0.06,
        vertical_spacing=0.06,
    )
    for i, layer in enumerate(layers, start=1):
        x = preprocess(
            layer_embeddings=np.asarray(embeddings[layer, rows]),
            mean=means[layer],
        )
        pca = PCA(n_components=2)
        projections = {"PCA": pca.fit_transform(x)}
        variance = pca.explained_variance_ratio_
        # One stream per method, probe set, subsample and layer; library
        # defaults otherwise
        umap_state, tsne_state = (
            int(
                keyed_rng(
                    seed, method, lang, probe_set, subsample, layer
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
            f"Layer {layer} · PCA (PC1 {variance[0]:.0%}, "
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
                f"{probe_set}: seed {seed}, subsample {subsample} "
                f"({len(role_rows['NOUN'])} tokens per class; qualitative)"
            ),
            "font": {"size": 15},
        }
    )
    _style(fig, width=1300, height=380 * len(layers) + 150)
    # Projection coordinates have no meaningful scale
    fig.update_xaxes(showticklabels=False, ticks="", showgrid=False)
    fig.update_yaxes(showticklabels=False, showgrid=False)
    return fig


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
    analysis_params = {
        "corpus_size": corpus_size,
        "min_freq": min_freq,
        "num_epochs": num_epochs,
        "subsample_size": subsample_size,
        "type_cap": type_cap,
        "num_subsamples": num_subsamples,
    }
    figure_dir = get_figure_dir(**analysis_params)
    results = load_results(analysis_params=analysis_params, verbose=verbose)
    seed_values = seed_level(results)
    curve_values = curves(seed_values, epoch=num_epochs)
    figure_dir.mkdir(parents=True, exist_ok=True)
    # Table views of the plotted values
    seed_values.write_csv(figure_dir / "sm_seed_level.csv")
    curve_values.write_csv(figure_dir / "sm_curves.csv")

    stem = figure_dir / "sm_curves"
    if overwrite or not Path(f"{stem}.html").exists():
        _write(plot_sm_curves(curve_values, num_epochs), stem, verbose)
    # Position and distinctness of the adjective class (energy-based)
    if ENERGY_METRIC in set(seed_values["sm"]):
        triangle_values = triangle_seed_level(seed_values)
        triangle_curve_values = triangle_curves(
            triangle_values, epoch=num_epochs
        )
        triangle_values.write_csv(figure_dir / "triangle_seed_level.csv")
        triangle_curve_values.write_csv(figure_dir / "triangle_curves.csv")
        stem = figure_dir / "triangle"
        if overwrite or not Path(f"{stem}.html").exists():
            _write(
                plot_triangle(triangle_curve_values, num_epochs),
                stem,
                verbose,
            )
    robustness_epochs = [*ROBUSTNESS_EPOCHS, num_epochs]
    stem = figure_dir / f"robustness_seed_{ROBUSTNESS_SEED}"
    if overwrite or not Path(f"{stem}.html").exists():
        _write(
            plot_robustness(seed_values, ROBUSTNESS_SEED, robustness_epochs),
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
            layers=visual_layers,
            analysis_params=analysis_params,
        )
        _write(fig, stem, verbose)

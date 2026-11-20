"""Permutation tests of the separation metrics against chance.

Null hypothesis, per class pair (e.g. ADJ vs. NOUN of a language): the
class labels of the word types are unrelated to the representations. Under
it, the labels are exchangeable across word types, so a permutation of the
pair's word types over its classes (keeping the number of types per class)
yields data as likely as the observed one. Each permutation is pushed
through the same pipeline as the observed data: subsamples are drawn from
the permuted classes exactly as in `subsampling.draw_subsamples`, and the
metrics are computed on them exactly as in `sm_computation`.

The unit of permutation is the word type (more precisely, the occurrences of
one form within one class), not the token: occurrences of a type lie close
together (in word2vec they are even identical), so permuting tokens would
break this dependence and make the null distribution too narrow. Since the
labels are a property of the probe corpus, not of a model, each permutation
is shared by all seeds, model families, layers and windows.

The tested statistic of a table cell is its summary value (mean over the
subsamples, mean over the seeds, median over the layers or windows),
restricted to the first PERMUTATION_NUM_SUBSAMPLES subsamples of each seed to
keep the cost of linear separability (nested cross-validation) manageable. The
same permutations and permuted subsamples are used for all metrics.
"""

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from joblib import Parallel, delayed
from tqdm import tqdm

from config import BALANCED_BINS, PERMUTATION_OUT_DIR, TRACKED_CLASSES
from scripts.analysis.separation_metrics import SEPARATION_METRICS, PairData
from scripts.analysis.sm_computation import (
    _class_pairs,
    get_sm_path,
    preprocess,
)
from scripts.analysis.subsampling import _draw, metadata_fingerprint
from scripts.probing.embedding_extraction import (
    CENTERING_FILE,
    EMBEDDINGS_FILE,
    INFO_FILE,
    METADATA_FILE,
)
from scripts.utils.seeding import keyed_rng

if TYPE_CHECKING:
    from scripts.utils.model_setup import ModelSetup

# The metrics of the tables tested against chance
TESTED_METRICS: tuple[str, ...] = ("spectral_ari", "linsep", "knn_purity")
# Excluded from the summaries of the multi-layer models (cf. the tables)
STATIC_LAYER = 0

OUTPUT_SCHEMA = {
    "lang": pl.String,
    "class_a": pl.String,
    "class_b": pl.String,
    "seed": pl.Int64,
    "permutation": pl.Int64,
    "subsample": pl.Int64,
    "layer": pl.Int64,
    "sm": pl.String,
    "value": pl.Float64,
}


def _pair_key(
    class_a: str,
    class_b: str,
) -> str:
    return f"{class_a}|{class_b}"


def _components(
    lang: str,
    name: str,
) -> tuple[str, ...]:
    return BALANCED_BINS[lang].get(name, (name,))


def permuted_class_rows(
    lang: str,
    metadata: pl.DataFrame,
    class_a: str,
    class_b: str,
    permutation: int,
) -> dict[str, np.ndarray]:
    """Metadata rows of each component class of the pair after randomly
    reassigning its word types (one form within one class) to the component
    classes, keeping the number of types per class.
    """
    tags = metadata["tag"].to_numpy()
    forms = metadata["form"].to_numpy()
    rows = metadata["row"].to_numpy()
    components = [
        *_components(lang, class_a),
        *_components(lang, class_b),
    ]
    units: list[np.ndarray] = []
    num_units: list[int] = []
    for component in components:
        class_rows = rows[np.isin(tags, TRACKED_CLASSES[lang][component])]
        class_forms = forms[np.isin(tags, TRACKED_CLASSES[lang][component])]
        order = np.argsort(class_forms, kind="stable")
        class_rows, class_forms = class_rows[order], class_forms[order]
        _, starts = np.unique(class_forms, return_index=True)
        groups = np.split(class_rows, starts[1:])
        units.extend(groups)
        num_units.append(len(groups))
    rng = keyed_rng(permutation, "permutation", lang, class_a, class_b)
    shuffled = rng.permutation(len(units))
    bounds = np.cumsum([0, *num_units])
    return {
        component: np.sort(
            np.concatenate(
                [units[i] for i in shuffled[bounds[k] : bounds[k + 1]]]
            )
        )
        for k, component in enumerate(components)
    }


def draw_permuted_subsamples(
    lang: str,
    metadata: pl.DataFrame,
    seed: int,
    num_permutations: int,
    num_subsamples: int,
    subsample_size: int,
    type_cap: int,
) -> dict[str, np.ndarray]:
    """Per class pair: metadata rows of shape (num_permutations,
    num_subsamples, 2 * subsample_size), the first half from the permuted
    first class, the second from the permuted second class, each drawn as
    in `draw_subsamples` (balanced bins draw equally from their components).
    """
    forms = metadata["form"].to_numpy()
    out: dict[str, np.ndarray] = {}
    for class_a, class_b in _class_pairs(lang):
        draws = np.empty(
            (num_permutations, num_subsamples, 2 * subsample_size),
            dtype=np.int64,
        )
        for b in range(num_permutations):
            class_rows = permuted_class_rows(
                lang=lang,
                metadata=metadata,
                class_a=class_a,
                class_b=class_b,
                permutation=b,
            )
            for r in range(num_subsamples):
                sides = []
                for name in (class_a, class_b):
                    components = _components(lang, name)
                    size = subsample_size // len(components)
                    rng = keyed_rng(
                        seed,
                        "permutation_subsampling",
                        lang,
                        class_a,
                        class_b,
                        name,
                        b,
                        r,
                    )
                    sides.append(
                        np.concatenate(
                            [
                                _draw(
                                    rows=class_rows[component],
                                    forms=forms[class_rows[component]],
                                    size=size,
                                    type_cap=type_cap,
                                    rng=rng,
                                    name=component,
                                )
                                for component in components
                            ]
                        )
                    )
                side_a, side_b = sides
                if np.intersect1d(side_a, side_b).size:
                    raise ValueError(
                        f"Permuted subsample {b}, {r} of {class_a} and "
                        f"{class_b} share tokens"
                    )
                draws[b, r] = np.concatenate(sides)
        out[_pair_key(class_a, class_b)] = draws
    return out


def get_permuted_subsample_path(
    lang: str,
    seed: int,
    num_permutations: int,
    num_subsamples: int,
    subsample_size: int,
    type_cap: int,
) -> Path:
    return Path(
        f"{PERMUTATION_OUT_DIR}/{lang}/subsamples_N_{subsample_size}_cap_"
        f"{type_cap}_B_{num_permutations}_S_{num_subsamples}/seed_{seed}.npz"
    )


def get_permutation_result_path(
    setup: "ModelSetup",
    lang: str,
    seed: int,
    num_permutations: int,
    num_subsamples: int,
) -> Path:
    return Path(
        f"{PERMUTATION_OUT_DIR}/{lang}/{setup.analysis_dir(lang).name}/"
        f"B_{num_permutations}_S_{num_subsamples}/seed_{seed}.parquet"
    )


def load_or_draw_permuted_subsamples(
    setup: "ModelSetup",
    lang: str,
    seed: int,
    metadata: pl.DataFrame,
    num_permutations: int,
    num_subsamples: int,
    verbose: bool,
) -> dict[str, np.ndarray]:
    """The permuted subsamples are the same for all models of a language and
    seed, so they are drawn once and cached.
    """
    path = get_permuted_subsample_path(
        lang=lang,
        seed=seed,
        num_permutations=num_permutations,
        num_subsamples=num_subsamples,
        subsample_size=setup.subsample_size,
        type_cap=setup.type_cap,
    )
    fingerprint = metadata_fingerprint(metadata)
    if path.exists():
        with np.load(path) as data:
            if str(data["fingerprint"]) != fingerprint:
                raise ValueError(
                    f"Permuted subsamples at {path} were drawn from other "
                    "targets"
                )
            return {k: data[k] for k in data.files if k != "fingerprint"}
    if verbose:
        tqdm.write(f"Drawing permuted subsamples ({lang}, seed {seed})")
    subsamples = draw_permuted_subsamples(
        lang=lang,
        metadata=metadata,
        seed=seed,
        num_permutations=num_permutations,
        num_subsamples=num_subsamples,
        subsample_size=setup.subsample_size,
        type_cap=setup.type_cap,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.stem}.tmp.npz")
    try:
        np.savez(
            tmp_path,
            fingerprint=np.array(fingerprint),
            **subsamples,  # ty: ignore[invalid-argument-type]
        )
        tmp_path.rename(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return subsamples


def tested_layers(
    num_layers: int,
) -> list[int]:
    """The layers entering the summaries: all but the static layer of a
    multi-layer model, the only layer of a word2vec model.
    """
    if num_layers == 1:
        return [0]
    return [layer for layer in range(num_layers) if layer != STATIC_LAYER]


def _evaluate(
    embedding_path: Path,
    means: np.ndarray,
    layers: list[int],
    rows: np.ndarray,
    forms: np.ndarray,
    sentence_ids: np.ndarray,
    rng_keys: tuple,
) -> list[tuple[int, str, float]]:
    """All tested metrics on one permuted subsample, in every tested layer;
    as in `compute_separation_metric`, each metric's generator is the same
    for all layers.
    """
    embeddings = np.load(embedding_path, mmap_mode="r")
    labels = np.repeat([0, 1], len(rows) // 2).astype(np.int8)
    results = []
    for layer in layers:
        data = PairData(
            embeddings=preprocess(
                layer_embeddings=np.asarray(embeddings[layer, rows]),
                mean=means[layer],
            ),
            labels=labels,
            forms=forms,
            sentence_ids=sentence_ids,
        )
        for name in TESTED_METRICS:
            seed, *keys = rng_keys
            rng = keyed_rng(seed, name, *keys)
            results.append(
                (layer, name, SEPARATION_METRICS[name].compute(data, rng))
            )
    return results


def compute_permutation_metrics(
    setup: "ModelSetup",
    lang: str,
    seed: int,
    num_permutations: int,
    num_subsamples: int,
    n_jobs: int,
    overwrite: bool,
    verbose: bool,
) -> None:
    out_path = get_permutation_result_path(
        setup=setup,
        lang=lang,
        seed=seed,
        num_permutations=num_permutations,
        num_subsamples=num_subsamples,
    )
    if out_path.exists() and not overwrite:
        if verbose:
            tqdm.write(f"Found permutation results at {out_path}")
        return
    embedding_dir = setup.embedding_dir(
        lang=lang, seed=seed, epoch=setup.num_epochs
    )
    if not (embedding_dir / INFO_FILE).exists():
        raise FileNotFoundError(f"No complete extraction at {embedding_dir}")
    metadata = pl.read_parquet(embedding_dir / METADATA_FILE)
    subsamples = load_or_draw_permuted_subsamples(
        setup=setup,
        lang=lang,
        seed=seed,
        metadata=metadata,
        num_permutations=num_permutations,
        num_subsamples=num_subsamples,
        verbose=verbose,
    )
    embedding_path = embedding_dir / EMBEDDINGS_FILE
    num_layers = np.load(embedding_path, mmap_mode="r").shape[0]
    layers = tested_layers(num_layers)
    with np.load(embedding_dir / CENTERING_FILE) as centering:
        means = centering["mean"]
    forms = metadata["form"].to_numpy()
    sentence_ids = metadata["sentence_id"].to_numpy()

    tasks = []
    for class_a, class_b in _class_pairs(lang):
        draws = subsamples[_pair_key(class_a, class_b)]
        for b in range(num_permutations):
            for r in range(num_subsamples):
                rows = draws[b, r]
                keys = (seed, "permutation", lang, class_a, class_b, b, r)
                tasks.append(
                    (
                        (class_a, class_b, b, r),
                        delayed(_evaluate)(
                            embedding_path,
                            means,
                            layers,
                            rows,
                            forms[rows],
                            sentence_ids[rows],
                            keys,
                        ),
                    )
                )
    if verbose:
        tqdm.write(
            f"{setup.analysis_dir(lang).name}, seed {seed}: {len(tasks):_} "
            f"permuted subsamples x {len(layers)} layers"
        )
    values = Parallel(n_jobs=n_jobs, return_as="generator")(
        task for _, task in tasks
    )
    records = []
    for ((class_a, class_b, b, r), _), results in zip(
        tasks,
        tqdm(values, total=len(tasks), disable=not verbose, unit=" tasks"),
    ):
        for layer, name, value in results:
            records.append(
                {
                    "lang": lang,
                    "class_a": class_a,
                    "class_b": class_b,
                    "seed": seed,
                    "permutation": b,
                    "subsample": r,
                    "layer": layer,
                    "sm": name,
                    "value": value,
                }
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.stem}.tmp.parquet")
    try:
        pl.DataFrame(records, schema=OUTPUT_SCHEMA).write_parquet(tmp_path)
        tmp_path.rename(out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    info_path = out_path.with_suffix(".json")
    info_path.write_text(
        json.dumps(
            {
                "num_permutations": num_permutations,
                "num_subsamples": num_subsamples,
                "layers": layers,
                "metrics": list(TESTED_METRICS),
            },
            indent=2,
        )
    )
    if verbose:
        tqdm.write(f"Saved {len(records):_} permuted values to {out_path}")


def _summarize(
    values: pl.DataFrame,
    x: str,
    keys: list[str],
) -> pl.DataFrame:
    """The summary value of the tables: mean over the subsamples, mean over
    the seeds, median over `x` (layers or windows).
    """
    return (
        values.group_by([*keys, "seed", x])
        .agg(pl.col("value").mean())
        .group_by([*keys, x])
        .agg(pl.col("value").mean())
        .group_by(keys)
        .agg(pl.col("value").median())
    )


def _expand_to_probe_sets(
    values: pl.DataFrame,
    lang: str,
) -> pl.DataFrame:
    """Rows per class pair -> rows per (probe set, pair) using it."""
    mapping = pl.DataFrame(
        [
            {
                "class_a": class_a,
                "class_b": class_b,
                "probe_set": probe_set,
                "pair": pair,
            }
            for (class_a, class_b), uses in _class_pairs(lang).items()
            for probe_set, pair in uses
        ]
    )
    return values.join(mapping, on=["class_a", "class_b"])


def summarize_permutation_tests(
    families: dict[str, tuple[str, list[tuple[int | None, "ModelSetup"]]]],
    langs: tuple[str, ...],
    seeds: tuple[int, ...],
    num_permutations: int,
    num_subsamples: int,
) -> pl.DataFrame:
    """Per model family, probe set, pair and metric: the table value (all
    subsamples), the tested statistic (first `num_subsamples` subsamples),
    the mean and maximum of its permutation distribution, and the one-sided
    permutation p-value (1 + #{T_b >= T}) / (B + 1). `families` maps a
    family's label to the column its setups run over ("layer" or "window")
    and its setups, each with its value of that column (None for a single
    multi-layer setup, whose layers are the column's values).
    """
    keys = ["lang", "probe_set", "pair", "sm"]
    out = []
    for family, (x, setups) in families.items():
        observed, permuted = [], []
        for x_value, setup in setups:

            def tag(df: pl.DataFrame) -> pl.DataFrame:
                if x_value is None:
                    return df
                return df.with_columns(pl.lit(x_value).alias(x))

            for lang in langs:
                for seed in seeds:
                    for name in TESTED_METRICS:
                        path = get_sm_path(
                            analysis_dir=setup.analysis_dir(lang),
                            metric=name,
                            seed=seed,
                            epoch=setup.num_epochs,
                            num_epochs=setup.num_epochs,
                        )
                        observed.append(tag(pl.read_parquet(path)))
                    result = pl.read_parquet(
                        get_permutation_result_path(
                            setup=setup,
                            lang=lang,
                            seed=seed,
                            num_permutations=num_permutations,
                            num_subsamples=num_subsamples,
                        )
                    )
                    permuted.append(_expand_to_probe_sets(tag(result), lang))
        observed_df = pl.concat(observed, how="diagonal_relaxed")
        if x == "layer":
            layers = sorted(pl.concat(permuted)["layer"].unique().to_list())
            observed_df = observed_df.filter(pl.col("layer").is_in(layers))
        table = _summarize(observed_df, x, keys).rename({"value": "table"})
        statistic = _summarize(
            observed_df.filter(pl.col("subsample") < num_subsamples), x, keys
        ).rename({"value": "statistic"})
        null = _summarize(
            pl.concat(permuted, how="diagonal_relaxed"),
            x,
            [*keys, "permutation"],
        )
        found = null.group_by(keys).agg(pl.len().alias("num_permutations"))
        if (found["num_permutations"] != num_permutations).any():
            raise ValueError(f"{family}: incomplete permutation results")
        out.append(
            table.join(statistic, on=keys)
            .join(null, on=keys)
            .group_by(keys)
            .agg(
                pl.col("table").first(),
                pl.col("statistic").first(),
                pl.col("value").mean().alias("null_mean"),
                pl.col("value").max().alias("null_max"),
                (
                    (1 + (pl.col("value") >= pl.col("statistic")).sum())
                    / (num_permutations + 1)
                ).alias("p_value"),
            )
            .with_columns(pl.lit(family).alias("family"))
        )
    return pl.concat(out).sort(["family", "lang", "probe_set", "sm", "pair"])

from pathlib import Path

import numpy as np
import polars as pl
from joblib import Parallel, delayed
from tqdm import tqdm

from config import PROBE_SETS
from scripts.analysis.separation_metrics import (
    SEPARATION_METRICS,
    PairData,
)
from scripts.analysis.subsampling import (
    get_analysis_dir,
    get_subsample_path,
    load_subsamples,
    metadata_fingerprint,
)
from scripts.probing.embedding_extraction import (
    CENTERING_FILE,
    EMBEDDINGS_FILE,
    INFO_FILE,
    METADATA_FILE,
    get_embedding_dir,
)
from scripts.utils.seeding import keyed_rng

# Class pairs compared within each probe set, as (first role, second role)
PAIRS: dict[str, tuple[str, str]] = {
    "AN": ("ADJ", "NOUN"),
    "AV": ("ADJ", "VERB"),
    "NV": ("NOUN", "VERB"),
}

OUTPUT_SCHEMA = {
    "lang": pl.String,
    "probe_set": pl.String,
    "seed": pl.Int64,
    "epoch": pl.Int64,
    "layer": pl.Int64,
    "subsample": pl.Int64,
    "pair": pl.String,
    "class_a": pl.String,
    "class_b": pl.String,
    "sm": pl.String,
    "value": pl.Float64,
}


def get_sm_path(
    analysis_dir: Path,
    metric: str,
    seed: int,
    epoch: int,
    num_epochs: int,
) -> Path:
    name = (
        f"seed_{seed}.parquet"
        if epoch == num_epochs
        else f"seed_{seed}_epoch_{epoch}.parquet"
    )
    return analysis_dir / "separation_metrics" / metric / name


def _class_pairs(
    lang: str,
) -> dict[tuple[str, str], list[tuple[str, str]]]:
    """Distinct (class_a, class_b) pairs over all probe sets of `lang`, each
    with the (probe set, pair name) combinations that use it. Probe sets
    sharing a pair of classes (e.g. NV in the zh probe sets) share its
    values, which are computed once.
    """
    class_pairs: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for probe_set, roles in PROBE_SETS[lang].items():
        for pair_name, (role_a, role_b) in PAIRS.items():
            key = (roles[role_a], roles[role_b])
            class_pairs.setdefault(key, []).append((probe_set, pair_name))
    return class_pairs


def _preprocess(
    layer_embeddings: np.ndarray,
    mean: np.ndarray,
) -> np.ndarray:
    """Mean-centering with the run's pool mean, then L2 normalization."""
    x = layer_embeddings.astype(np.float32) - mean.astype(np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("Zero vector after centering; cannot L2-normalize")
    return x / norms


def compute_separation_metric(
    metric_name: str,
    lang: str,
    corpus_size: int,
    min_freq: int,
    num_epochs: int,
    seed: int,
    epoch: int | None,
    subsample_size: int,
    type_cap: int,
    num_subsamples: int,
    n_jobs: int,
    overwrite: bool,
    verbose: bool,
) -> None:
    metric = SEPARATION_METRICS[metric_name]
    epoch = num_epochs if epoch is None else epoch
    analysis_dir = get_analysis_dir(
        lang=lang,
        corpus_size=corpus_size,
        min_freq=min_freq,
        num_epochs=num_epochs,
        subsample_size=subsample_size,
        type_cap=type_cap,
        num_subsamples=num_subsamples,
    )
    out_path = get_sm_path(
        analysis_dir=analysis_dir,
        metric=metric.name,
        seed=seed,
        epoch=epoch,
        num_epochs=num_epochs,
    )
    if out_path.exists() and not overwrite:
        if verbose:
            tqdm.write(f"Found {metric.name} at {out_path}; not overwriting")
        return
    subsample_path = get_subsample_path(analysis_dir=analysis_dir, seed=seed)
    if not subsample_path.exists():
        raise FileNotFoundError(
            f"No subsamples at {subsample_path}; run the subsampling first"
        )
    subsamples, subsample_info = load_subsamples(subsample_path)
    embedding_dir = get_embedding_dir(
        lang=lang,
        corpus_size=corpus_size,
        min_freq=min_freq,
        num_epochs=num_epochs,
        seed=seed,
        epoch=epoch,
    )
    if not (embedding_dir / INFO_FILE).exists():
        raise FileNotFoundError(
            f"No complete extraction at {embedding_dir}; run the embedding "
            "extraction first"
        )
    metadata = pl.read_parquet(embedding_dir / METADATA_FILE)
    # The subsamples index metadata rows; for intermediate models (robustness
    # check) they come from the final model's metadata
    if (
        metadata_fingerprint(metadata)
        != subsample_info["metadata_fingerprint"]
    ):
        raise ValueError(
            f"Targets in {embedding_dir} differ from those the subsamples in "
            f"{subsample_path} were drawn from"
        )
    embeddings = np.load(embedding_dir / EMBEDDINGS_FILE, mmap_mode="r")
    with np.load(embedding_dir / CENTERING_FILE) as centering:
        means = centering["mean"]
    forms = metadata["form"].to_numpy()
    sentence_ids = metadata["sentence_id"].to_numpy()

    class_pairs = _class_pairs(lang)
    for class_a, class_b in class_pairs:
        for r in range(num_subsamples):
            if np.intersect1d(
                subsamples[class_a][r], subsamples[class_b][r]
            ).size:
                raise ValueError(
                    f"Subsample {r} of {class_a} and {class_b} share tokens"
                )
    # Only the rows in some subsample are needed
    needed = np.unique(
        np.concatenate([s.ravel() for s in subsamples.values()])
    )
    labels = np.repeat([0, 1], subsample_size).astype(np.int8)

    records: list[dict] = []
    num_layers = embeddings.shape[0]
    for layer in tqdm(
        range(num_layers),
        desc=f"{metric.name} ({lang}, seed {seed}, epoch {epoch})",
        unit=" layers",
        disable=not verbose,
    ):
        x = _preprocess(
            layer_embeddings=np.asarray(embeddings[layer, needed]),
            mean=means[layer],
        )
        tasks = []
        for class_a, class_b in class_pairs:
            for r in range(num_subsamples):
                rows = np.concatenate(
                    [subsamples[class_a][r], subsamples[class_b][r]]
                )
                data = PairData(
                    embeddings=x[np.searchsorted(needed, rows)],
                    labels=labels,
                    forms=forms[rows],
                    sentence_ids=sentence_ids[rows],
                )
                # Same stream for all layers (and epochs) of a pair and
                # subsample, so e.g. folds don't vary across layers
                rng = keyed_rng(seed, metric.name, lang, class_a, class_b, r)
                tasks.append(((class_a, class_b), r, data, rng))
        values = Parallel(n_jobs=n_jobs)(
            delayed(metric.compute)(data, rng) for _, _, data, rng in tasks
        )
        for ((class_a, class_b), r, _, _), value in zip(tasks, values):
            for probe_set, pair_name in class_pairs[class_a, class_b]:
                records.append(
                    {
                        "lang": lang,
                        "probe_set": probe_set,
                        "seed": seed,
                        "epoch": epoch,
                        "layer": layer,
                        "subsample": r,
                        "pair": pair_name,
                        "class_a": class_a,
                        "class_b": class_b,
                        "sm": metric.name,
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
    if verbose:
        tqdm.write(
            f"Saved {len(records):_} {metric.name} values to {out_path}"
        )

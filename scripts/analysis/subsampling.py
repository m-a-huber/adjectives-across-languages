import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from tqdm import tqdm

from config import (
    BALANCED_BINS,
    MODERNBERT_ANALYSIS_OUT_DIR,
    PROBE_SETS,
    TRACKED_CLASSES,
    W2V_ANALYSIS_OUT_DIR,
)
from scripts.probing.embedding_extraction import METADATA_FILE
from scripts.utils.probe_loading import check_binning_config
from scripts.utils.seeding import keyed_rng

if TYPE_CHECKING:
    from scripts.utils.model_setup import ModelSetup

# Key under which the subsampling parameters are stored in the output file
INFO_KEY = "info"


def get_analysis_dir(
    lang: str,
    corpus_size: int,
    min_freq: int,
    num_epochs: int,
    subsample_size: int,
    type_cap: int,
    num_subsamples: int,
) -> Path:
    """Directory of all analysis outputs that depend on a given set of
    subsamples (the subsamples themselves and the separation metrics).
    """
    return Path(
        f"{MODERNBERT_ANALYSIS_OUT_DIR}/{lang}/analysis_{lang}_"
        f"{corpus_size:_}_min_freq_{min_freq}_epochs_{num_epochs}_N_"
        f"{subsample_size}_cap_{type_cap}_R_{num_subsamples}"
    )


def get_w2v_analysis_dir(
    lang: str,
    corpus_size: int,
    min_freq: int,
    arch: str,
    window: int,
    num_epochs: int,
    subsample_size: int,
    type_cap: int,
    num_subsamples: int,
) -> Path:
    """Like `get_analysis_dir`, for one word2vec architecture and window."""
    return Path(
        f"{W2V_ANALYSIS_OUT_DIR}/{lang}/analysis_{lang}_{corpus_size:_}_"
        f"min_freq_{min_freq}_{arch}_w{window}_epochs_{num_epochs}_N_"
        f"{subsample_size}_cap_{type_cap}_R_{num_subsamples}"
    )


def get_subsample_path(
    analysis_dir: Path,
    seed: int,
) -> Path:
    return analysis_dir / "subsamples" / f"seed_{seed}.npz"


def metadata_fingerprint(
    metadata: pl.DataFrame,
) -> str:
    """Hash of the target metadata, so that subsamples (which index its rows)
    can only be applied to embeddings with exactly the same targets.
    """
    digest = hashlib.sha256()
    for column in ("row", "sentence_id", "position", "form", "tag"):
        values = metadata[column].cast(pl.String).to_list()
        digest.update("\x1f".join(values).encode("utf-8"))
        digest.update(b"\x1e")
    return digest.hexdigest()


def used_classes(
    lang: str,
) -> list[str]:
    """Classes and balanced bins used by at least one probe set of `lang`,
    in a fixed order.
    """
    used = {
        name for roles in PROBE_SETS[lang].values() for name in roles.values()
    }
    return sorted(used)


def _capped_pool(
    rows: np.ndarray,
    forms: np.ndarray,
    type_cap: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """All rows of a class, with at most `type_cap` random occurrences kept
    per word type.
    """
    order = np.lexsort((rows, forms))
    rows, forms = rows[order], forms[order]
    _, starts = np.unique(forms, return_index=True)
    groups = np.split(rows, starts[1:])
    return np.concatenate(
        [rng.permutation(group)[:type_cap] for group in groups]
    )


def _draw(
    rows: np.ndarray,
    forms: np.ndarray,
    size: int,
    type_cap: int,
    rng: np.random.Generator,
    name: str,
) -> np.ndarray:
    pool = _capped_pool(rows=rows, forms=forms, type_cap=type_cap, rng=rng)
    if len(pool) < size:
        raise ValueError(
            f"Class {name!r} has {len(pool)} capped eligible tokens, fewer "
            f"than the {size} to draw"
        )
    return np.sort(rng.choice(pool, size=size, replace=False))


def draw_subsamples(
    lang: str,
    metadata: pl.DataFrame,
    seed: int,
    subsample_size: int,
    type_cap: int,
    num_subsamples: int,
) -> dict[str, np.ndarray]:
    """Metadata rows of each subsample, per class or balanced bin used by
    the probe sets: arrays of shape (num_subsamples, subsample_size).
    """
    tags = metadata["tag"].to_numpy()
    forms = metadata["form"].to_numpy()
    rows = metadata["row"].to_numpy()
    class_rows = {
        name: np.flatnonzero(np.isin(tags, class_tags))
        for name, class_tags in TRACKED_CLASSES[lang].items()
    }
    subsamples: dict[str, np.ndarray] = {}
    for name in used_classes(lang):
        # A balanced bin draws subsample_size / k tokens from each of its k
        # component classes, each with its own type cap
        components = BALANCED_BINS[lang].get(name, (name,))
        if subsample_size % len(components):
            raise ValueError(
                f"Subsample size {subsample_size} is not divisible by the "
                f"{len(components)} components of {name!r}"
            )
        size = subsample_size // len(components)
        draws = []
        for r in range(num_subsamples):
            # One stream per (class or bin, subsample), so draws don't depend
            # on which other classes are drawn or on num_subsamples
            rng = keyed_rng(seed, "subsampling", lang, name, r)
            draws.append(
                np.concatenate(
                    [
                        _draw(
                            rows=rows[class_rows[component]],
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
        subsamples[name] = np.stack(draws)
    return subsamples


def load_subsamples(
    path: Path,
) -> tuple[dict[str, np.ndarray], dict]:
    with np.load(path) as data:
        info = json.loads(str(data[INFO_KEY]))
        subsamples = {
            name: data[name] for name in data.files if name != INFO_KEY
        }
    return subsamples, info


def make_subsamples(
    setup: "ModelSetup",
    lang: str,
    seed: int,
    overwrite: bool,
    verbose: bool,
) -> None:
    check_binning_config(lang)
    analysis_dir = setup.analysis_dir(lang)
    out_path = get_subsample_path(analysis_dir=analysis_dir, seed=seed)
    if out_path.exists() and not overwrite:
        if verbose:
            tqdm.write(f"Found subsamples at {out_path}; not overwriting")
        return
    # Subsamples come from the final model's metadata; the targets are the
    # same for all models of a language (same tokenizer and probe data), which
    # the separation-metric computation checks via the fingerprint
    metadata_path = (
        setup.embedding_dir(lang=lang, seed=seed, epoch=setup.num_epochs)
        / METADATA_FILE
    )
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"No extraction metadata at {metadata_path}; run the embedding "
            "extraction first"
        )
    metadata = pl.read_parquet(metadata_path)
    subsamples = draw_subsamples(
        lang=lang,
        metadata=metadata,
        seed=seed,
        subsample_size=setup.subsample_size,
        type_cap=setup.type_cap,
        num_subsamples=setup.num_subsamples,
    )
    info = {
        "language": lang,
        "seed": seed,
        "subsample_size": setup.subsample_size,
        "type_cap": setup.type_cap,
        "num_subsamples": setup.num_subsamples,
        "classes": {
            name: list(BALANCED_BINS[lang].get(name, (name,)))
            for name in subsamples
        },
        "metadata": str(metadata_path),
        "metadata_fingerprint": metadata_fingerprint(metadata),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.stem}.tmp.npz")
    try:
        arrays = {INFO_KEY: np.array(json.dumps(info)), **subsamples}
        np.savez(tmp_path, **arrays)  # ty: ignore[invalid-argument-type]
        tmp_path.rename(out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    if verbose:
        tqdm.write(
            f"Saved {setup.num_subsamples} subsamples of "
            f"{setup.subsample_size} tokens "
            f"for {', '.join(subsamples)} to {out_path}"
        )

"""Target-token embeddings of a word2vec model, in the format of the
ModernBERT extraction (embedding_extraction.py) with a single "layer": the
static vector of each target token's word type.

With the tokenizer's vocabulary, the admissible sentences and targets are
those of the ModernBERT extraction; the metadata is checked against it, so
that both analyses use the same (paired) subsamples.
"""

import json
from collections import Counter
from pathlib import Path

import gensim
import numpy as np
import polars as pl
from gensim.models import KeyedVectors
from tqdm import tqdm

from config import MODERNBERT_NUM_EPOCHS, W2V_PROBING_OUT_DIR
from scripts.analysis.subsampling import metadata_fingerprint
from scripts.model_training.word2vec_training import (
    TRAINING_INFO_FILE,
    VECTORS_FILE,
    get_w2v_model_dir,
)
from scripts.probing.embedding_extraction import (
    CENTERING_FILE,
    EMBEDDINGS_FILE,
    INFO_FILE,
    METADATA_FILE,
    OUTPUT_FILES,
    _metadata_frame,
    _select_sentences_and_targets,
    get_embedding_dir,
)
from scripts.utils.probe_loading import (
    check_binning_config,
    load_probe_sections,
    tracked_tags,
)
from scripts.utils.tokenizer_creation import SPECIAL_TOKENS, get_tokenizer


def get_w2v_embedding_dir(
    lang: str,
    corpus_size: int,
    min_freq: int,
    arch: str,
    window: int,
    num_epochs: int,
    seed: int,
    epoch: int,
) -> Path:
    seed_dir = Path(
        f"{W2V_PROBING_OUT_DIR}/{lang}/embeddings_{lang}_{corpus_size:_}_"
        f"min_freq_{min_freq}_{arch}_w{window}_epochs_{num_epochs}/"
        f"seed_{seed}"
    )
    return seed_dir if epoch == num_epochs else seed_dir / f"epoch_{epoch}"


def _check_paired_targets(
    metadata: pl.DataFrame,
    lang: str,
    corpus_size: int,
    min_freq: int,
    seed: int,
    verbose: bool,
) -> None:
    reference = (
        get_embedding_dir(
            lang=lang,
            corpus_size=corpus_size,
            min_freq=min_freq,
            num_epochs=MODERNBERT_NUM_EPOCHS,
            seed=seed,
            epoch=MODERNBERT_NUM_EPOCHS,
        )
        / METADATA_FILE
    )
    if not reference.exists():
        if verbose:
            tqdm.write(
                f"No ModernBERT metadata at {reference}; targets not checked "
                "against it"
            )
        return
    if metadata_fingerprint(metadata) != metadata_fingerprint(
        pl.read_parquet(reference)
    ):
        raise RuntimeError(
            f"word2vec targets differ from the ModernBERT targets in "
            f"{reference}; the subsamples would not be paired"
        )


def extract_w2v_embeddings(
    lang: str,
    corpus_size: int,
    min_freq: int,
    arch: str,
    window: int,
    num_epochs: int,
    seed: int,
    epoch: int | None,
    overwrite: bool,
    verbose: bool,
) -> None:
    epoch = num_epochs if epoch is None else epoch
    check_binning_config(lang)
    target_tags = tracked_tags(lang)
    model_dir = get_w2v_model_dir(
        lang=lang,
        corpus_size=corpus_size,
        min_freq=min_freq,
        arch=arch,
        window=window,
        num_epochs=num_epochs,
        seed=seed,
        epoch=epoch,
    )
    if not (model_dir / TRAINING_INFO_FILE).exists():
        raise FileNotFoundError(f"No trained word2vec model at {model_dir}")
    out_dir = get_w2v_embedding_dir(
        lang=lang,
        corpus_size=corpus_size,
        min_freq=min_freq,
        arch=arch,
        window=window,
        num_epochs=num_epochs,
        seed=seed,
        epoch=epoch,
    )
    if (out_dir / INFO_FILE).exists() and not overwrite:
        if verbose:
            tqdm.write(f"Found embeddings at {out_dir}; not overwriting")
        return

    tokenizer = get_tokenizer(
        lang=lang,
        corpus_size=corpus_size,
        min_frequency=min_freq,
        overwrite=False,
        verbose=False,
    )
    vocab = set(tokenizer.get_vocab()) - set(SPECIAL_TOKENS)
    sections = load_probe_sections(
        lang=lang,
        backend=tokenizer.backend_tokenizer,
        verbose=verbose,
    )
    all_sentences = [s for section in sections.values() for s in section]
    sentences, targets = _select_sentences_and_targets(
        sentences=all_sentences,
        vocab=vocab,
        tags=tuple(target_tags),
    )
    metadata = _metadata_frame(sentences=sentences, targets=targets)
    _check_paired_targets(
        metadata=metadata,
        lang=lang,
        corpus_size=corpus_size,
        min_freq=min_freq,
        seed=seed,
        verbose=verbose,
    )
    if verbose:
        tqdm.write(
            f"{len(sentences):_} of {len(all_sentences):_} sentences "
            f"admissible; {len(targets):_} target tokens"
        )

    vectors = KeyedVectors.load(str(model_dir / VECTORS_FILE))
    # (1, targets, dim): a single "layer"
    embeddings = vectors[metadata["form"].to_list()][None].astype(np.float16)
    if not np.isfinite(embeddings).all():
        raise RuntimeError("Embedding values overflow float16 storage")
    # Centering statistics over all in-vocabulary word tokens of the
    # admissible sentences, as for ModernBERT
    counts = Counter(form for sentence in sentences for form in sentence.forms)
    pool_forms = [form for form in counts if form in vocab]
    weights = np.array([counts[form] for form in pool_forms], dtype=np.float64)
    pool = vectors[pool_forms].astype(np.float64)
    token_count = int(weights.sum())
    mean = weights @ pool / token_count
    variance = np.clip(weights @ pool**2 / token_count - mean**2, 0.0, None)

    out_dir.mkdir(parents=True, exist_ok=True)
    for name in OUTPUT_FILES:
        (out_dir / name).unlink(missing_ok=True)
    tmp_embeddings_path = out_dir / f"{EMBEDDINGS_FILE}.tmp"
    try:
        with open(tmp_embeddings_path, "wb") as f_out:
            np.save(f_out, embeddings)
        tmp_embeddings_path.rename(out_dir / EMBEDDINGS_FILE)
    except BaseException:
        tmp_embeddings_path.unlink(missing_ok=True)
        raise
    np.savez(
        out_dir / CENTERING_FILE,
        mean=mean[None],
        var=variance[None],
        count=np.array(token_count),
    )
    metadata.write_parquet(out_dir / METADATA_FILE)
    info = {
        "language": lang,
        "architecture": arch,
        "window": window,
        "seed": seed,
        "epoch": epoch,
        "model": str(model_dir),
        "stored_dtype": "float16",
        "num_layers": 1,
        "hidden_size": int(embeddings.shape[2]),
        "sentence_count": len(all_sentences),
        "admissible_sentence_count": len(sentences),
        "centering_token_count": token_count,
        "target_count": len(targets),
        "extraction_tags": sorted(target_tags),
        "gensim_version": gensim.__version__,
    }
    with open(out_dir / INFO_FILE, "w", encoding="utf-8") as f_out:
        json.dump(info, f_out, indent=2)
    if verbose:
        tqdm.write(f"Saved embeddings to {out_dir}")

"""word2vec models (gensim) trained on the same corpora as the ModernBERT
models, as a static, purely distributional reference.

The input is the full training corpus, one paragraph per line, normalized and
pre-tokenized by the language's tokenizer, with out-of-vocabulary words
replaced by [UNK] (as in ModernBERT's input, so context windows don't
silently span removed words). Its word counts are therefore those the
tokenizer's vocabulary was built from, and min_count = min_freq reproduces
that vocabulary exactly (checked before training). ModernBERT trains on a
99.5 % split of the same paragraphs, truncated to 510 words.
"""

import json
import os
import time
import zlib
from pathlib import Path

import gensim
from gensim.models import Word2Vec
from gensim.models.callbacks import CallbackAny2Vec
from tqdm import tqdm

from config import CORPUS_OUT_DIR, W2V_MODEL_OUT_DIR
from scripts.model_training.modernbert_training import HIDDEN_SIZE
from scripts.utils.probe_loading import split_into_tokens
from scripts.utils.tokenizer_creation import (
    SPECIAL_TOKENS,
    UNK_TOKEN,
    get_tokenizer,
)

ARCHITECTURES = ("sgns", "cbow")

# Same dimension as ModernBERT's hidden states, so that the dimension-
# sensitive separation metrics are comparable
VECTOR_SIZE = HIDDEN_SIZE
NEGATIVE = 5
NS_EXPONENT = 0.75
# Downsampling threshold for frequent words
SAMPLE = 1e-3
# Initial learning rates of the original word2vec tool, decayed linearly to
# MIN_ALPHA over all epochs
LEARNING_RATES = {"sgns": 0.025, "cbow": 0.05}
MIN_ALPHA = 1e-4
# CBOW averages (rather than sums) the context vectors
CBOW_MEAN = 1
# Effective window drawn uniformly from 1..window per centre word
SHRINK_WINDOWS = True

# gensim silently truncates longer input lines
MAX_LINE_TOKENS = 10_000

VECTORS_FILE = "vectors.kv"
# Written last; its presence marks a complete training run
TRAINING_INFO_FILE = "training_info.json"


def get_w2v_input_path(
    lang: str,
    corpus_size: int,
    min_freq: int,
) -> Path:
    return Path(
        f"{W2V_MODEL_OUT_DIR}/{lang}/w2v_input_{lang}_{corpus_size:_}_"
        f"min_freq_{min_freq}.txt"
    )


def get_w2v_model_dir(
    lang: str,
    corpus_size: int,
    min_freq: int,
    arch: str,
    window: int,
    num_epochs: int,
    seed: int,
    epoch: int,
) -> Path:
    """Directory of one model; models with fewer epochs than `num_epochs`
    (robustness check) are separate runs stored below the seed directory.
    """
    seed_dir = Path(
        f"{W2V_MODEL_OUT_DIR}/{lang}/models_{lang}_{corpus_size:_}_min_freq_"
        f"{min_freq}_{arch}_w{window}_epochs_{num_epochs}/seed_{seed}"
    )
    return seed_dir if epoch == num_epochs else seed_dir / f"epoch_{epoch}"


def _stable_hash(
    text: str,
) -> int:
    # gensim seeds each initial vector with hashfxn(word + str(seed)); the
    # default, Python's hash, is randomized per process
    return zlib.crc32(text.encode("utf-8"))


def _write_input(
    lang: str,
    corpus_size: int,
    min_freq: int,
    out_path: Path,
    verbose: bool,
) -> None:
    corpus_path = Path(
        f"{CORPUS_OUT_DIR}/{lang}/corpus_{lang}_{corpus_size:_}.jsonl"
    )
    if not corpus_path.exists():
        raise FileNotFoundError(f"Training corpus not found at {corpus_path}")
    tokenizer = get_tokenizer(
        lang=lang,
        corpus_size=corpus_size,
        min_frequency=min_freq,
        overwrite=False,
        verbose=verbose,
    )
    backend = tokenizer.backend_tokenizer
    vocab = set(tokenizer.get_vocab()) - set(SPECIAL_TOKENS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp")
    num_lines = num_tokens = num_unk = 0
    try:
        with (
            open(corpus_path, encoding="utf-8") as f_in,
            open(tmp_path, "w", encoding="utf-8") as f_out,
        ):
            for line in tqdm(
                f_in,
                desc=f"Writing word2vec input ({lang})",
                unit=" docs",
                disable=not verbose,
            ):
                for paragraph in json.loads(line)["text"].split("\n"):
                    if not paragraph.strip():
                        continue
                    tokens = [
                        token if token in vocab else UNK_TOKEN
                        for token in split_into_tokens(
                            text=paragraph, backend=backend
                        )
                    ]
                    if not tokens:
                        continue
                    if len(tokens) > MAX_LINE_TOKENS:
                        raise ValueError(
                            f"Paragraph of {len(tokens)} tokens exceeds "
                            f"gensim's line limit of {MAX_LINE_TOKENS}"
                        )
                    f_out.write(" ".join(tokens) + "\n")
                    num_lines += 1
                    num_tokens += len(tokens)
                    num_unk += sum(token == UNK_TOKEN for token in tokens)
        tmp_path.rename(out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    if verbose:
        tqdm.write(
            f"Wrote {num_lines:_} paragraphs, {num_tokens:_} tokens "
            f"({num_unk / num_tokens:.2%} {UNK_TOKEN}) to {out_path}"
        )


def get_w2v_input(
    lang: str,
    corpus_size: int,
    min_freq: int,
    verbose: bool,
) -> Path:
    """Path of the pre-tokenized word2vec input, written first if needed."""
    path = get_w2v_input_path(
        lang=lang, corpus_size=corpus_size, min_freq=min_freq
    )
    if not path.exists():
        _write_input(
            lang=lang,
            corpus_size=corpus_size,
            min_freq=min_freq,
            out_path=path,
            verbose=verbose,
        )
    elif verbose:
        tqdm.write(f"Found word2vec input at {path}")
    return path


class _EpochProgress(CallbackAny2Vec):
    """Progress bar over training epochs (gensim reports no usable progress
    within an epoch when training from a corpus file).
    """

    def __init__(
        self,
        description: str,
    ) -> None:
        self.description = description
        self.bar: tqdm | None = None

    def on_train_begin(
        self,
        model: Word2Vec,
    ) -> None:
        self.bar = tqdm(
            total=model.epochs, desc=self.description, unit=" epochs"
        )

    def on_epoch_end(
        self,
        model: Word2Vec,  # ruff: ignore[unused-method-argument]
    ) -> None:
        assert self.bar is not None
        self.bar.update(1)

    def on_train_end(
        self,
        model: Word2Vec,  # ruff: ignore[unused-method-argument]
    ) -> None:
        assert self.bar is not None
        self.bar.close()


def _check_vocab(
    model: Word2Vec,
    tokenizer_vocab: set[str],
) -> None:
    w2v_vocab = {str(word) for word in model.wv.index_to_key} - {UNK_TOKEN}
    if w2v_vocab != tokenizer_vocab:
        missing = sorted(tokenizer_vocab - w2v_vocab)[:10]
        extra = sorted(w2v_vocab - tokenizer_vocab)[:10]
        raise RuntimeError(
            f"word2vec vocabulary ({len(w2v_vocab):_} words) differs from "
            f"the tokenizer's ({len(tokenizer_vocab):_}); e.g. missing "
            f"{missing}, extra {extra}"
        )


def train_word2vec(
    lang: str,
    corpus_size: int,
    min_freq: int,
    arch: str,
    window: int,
    num_epochs: int,
    seed: int,
    epoch: int | None,
    workers: int | None,
    overwrite: bool,
    verbose: bool,
) -> None:
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture {arch!r}")
    epoch = num_epochs if epoch is None else epoch
    if not 1 <= epoch <= num_epochs:
        raise ValueError("`epoch` must be between 1 and `num_epochs`")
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
    if (model_dir / TRAINING_INFO_FILE).exists() and not overwrite:
        if verbose:
            tqdm.write(f"Found trained model at {model_dir}; not overwriting")
        return
    input_path = get_w2v_input(
        lang=lang, corpus_size=corpus_size, min_freq=min_freq, verbose=verbose
    )
    tokenizer = get_tokenizer(
        lang=lang,
        corpus_size=corpus_size,
        min_frequency=min_freq,
        overwrite=False,
        verbose=False,
    )
    tokenizer_vocab = set(tokenizer.get_vocab()) - set(SPECIAL_TOKENS)
    workers = workers or os.cpu_count() or 1

    model = Word2Vec(
        vector_size=VECTOR_SIZE,
        window=window,
        min_count=min_freq,
        sg=int(arch == "sgns"),
        hs=0,
        negative=NEGATIVE,
        ns_exponent=NS_EXPONENT,
        cbow_mean=CBOW_MEAN,
        alpha=LEARNING_RATES[arch],
        min_alpha=MIN_ALPHA,
        sample=SAMPLE,
        shrink_windows=SHRINK_WINDOWS,
        seed=seed,
        hashfxn=_stable_hash,
        workers=workers,
        epochs=epoch,
    )
    if verbose:
        tqdm.write(f"Counting the vocabulary of {input_path}...")
    model.build_vocab(corpus_file=str(input_path))
    _check_vocab(model, tokenizer_vocab)
    if verbose:
        tqdm.write(
            f"Training {arch}, window {window}, seed {seed}, {epoch} epochs "
            f"({len(model.wv):_} words, {model.corpus_total_words:_} tokens, "
            f"{workers} workers)"
        )
    start = time.time()
    model.train(
        corpus_file=str(input_path),
        total_examples=model.corpus_count,
        total_words=model.corpus_total_words,
        epochs=model.epochs,
        callbacks=(
            [_EpochProgress(f"{arch}, window {window}, seed {seed}")]
            if verbose
            else []
        ),
    )
    seconds = time.time() - start

    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / TRAINING_INFO_FILE).unlink(missing_ok=True)
    model.wv.save(str(model_dir / VECTORS_FILE))
    info = {
        "language": lang,
        "architecture": arch,
        "window": window,
        "seed": seed,
        "epochs": epoch,
        # epochs < num_epochs: a separate, complete run (robustness check),
        # not a snapshot of the num_epochs run
        "num_epochs": num_epochs,
        "input": str(input_path),
        "vector_size": VECTOR_SIZE,
        "min_count": min_freq,
        "negative": NEGATIVE,
        "ns_exponent": NS_EXPONENT,
        "sample": SAMPLE,
        "alpha": LEARNING_RATES[arch],
        "min_alpha": MIN_ALPHA,
        "cbow_mean": CBOW_MEAN if arch == "cbow" else None,
        "shrink_windows": SHRINK_WINDOWS,
        "vocab_size": len(model.wv),
        "corpus_total_words": model.corpus_total_words,
        "corpus_lines": model.corpus_count,
        "workers": workers,
        "training_seconds": round(seconds, 1),
        "gensim_version": gensim.__version__,
    }
    with open(model_dir / TRAINING_INFO_FILE, "w", encoding="utf-8") as f_out:
        json.dump(info, f_out, indent=2)
    if verbose:
        tqdm.write(f"Saved model to {model_dir} ({seconds / 60:.1f} min)")

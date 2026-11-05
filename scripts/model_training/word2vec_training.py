"""word2vec models trained on the same corpora as the ModernBERT models, as a
static, purely distributional reference.

SGNS is trained with gensim, CBOW with the vendored kōan (third_party/koan,
see third_party/VENDORED.txt). gensim, like the original word2vec tool,
applies the full error of the averaged context to every context vector
instead of its share (1 / number of context words), so CBOW's effective
learning rate grows with the window (it diverged for zh, window 16, 15
epochs); kōan implements the corrected update (İrsoy, Benton & Stratos 2021).
Both otherwise share the training procedure: shrinking windows, frequent-word
downsampling, unigram^0.75 negative sampling, the initialization, a linearly
decaying learning rate and lock-free multithreading.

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
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

import gensim
import numpy as np
from gensim.models import KeyedVectors, Word2Vec
from gensim.models.callbacks import CallbackAny2Vec
from tqdm import tqdm

from config import CORPUS_OUT_DIR, KOAN_BINARY, W2V_MODEL_OUT_DIR
from scripts.model_training.modernbert_training import HIDDEN_SIZE
from scripts.utils.probe_loading import split_into_tokens
from scripts.utils.tokenizer_creation import (
    SPECIAL_TOKENS,
    UNK_TOKEN,
    get_tokenizer,
)

ARCHITECTURES = ("sgns", "cbow")
IMPLEMENTATIONS = {"sgns": "gensim", "cbow": "koan"}
KOAN_COMMIT = "c22fccdd6f359b5e7f4889b9969486ed27f76894"

# Same dimension as ModernBERT's hidden states, so that the dimension-
# sensitive separation metrics are comparable
VECTOR_SIZE = HIDDEN_SIZE
NEGATIVE = 5
NS_EXPONENT = 0.75
# Downsampling threshold for frequent words
SAMPLE = 1e-3
# Initial learning rates, decayed linearly to MIN_ALPHA over all epochs:
# the original word2vec tool's for SGNS, kōan's recommendation for corrected
# CBOW (whose context vectors take smaller steps than uncorrected CBOW's)
LEARNING_RATES = {"sgns": 0.025, "cbow": 0.075}
MIN_ALPHA = 1e-4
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
    vectors: KeyedVectors,
    tokenizer_vocab: set[str],
) -> None:
    w2v_vocab = {str(word) for word in vectors.index_to_key} - {UNK_TOKEN}
    if w2v_vocab != tokenizer_vocab:
        missing = sorted(tokenizer_vocab - w2v_vocab)[:10]
        extra = sorted(w2v_vocab - tokenizer_vocab)[:10]
        raise RuntimeError(
            f"word2vec vocabulary ({len(w2v_vocab):_} words) differs from "
            f"the tokenizer's ({len(tokenizer_vocab):_}); e.g. missing "
            f"{missing}, extra {extra}"
        )


def _train_gensim(
    input_path: Path,
    tokenizer_vocab: set[str],
    min_freq: int,
    window: int,
    epochs: int,
    seed: int,
    workers: int,
    verbose: bool,
) -> tuple[KeyedVectors, int, int]:
    """SGNS with gensim; returns the vectors and the corpus' numbers of
    tokens and lines.
    """
    model = Word2Vec(
        vector_size=VECTOR_SIZE,
        window=window,
        min_count=min_freq,
        sg=1,
        hs=0,
        negative=NEGATIVE,
        ns_exponent=NS_EXPONENT,
        alpha=LEARNING_RATES["sgns"],
        min_alpha=MIN_ALPHA,
        sample=SAMPLE,
        shrink_windows=SHRINK_WINDOWS,
        seed=seed,
        hashfxn=_stable_hash,
        workers=workers,
        epochs=epochs,
    )
    if verbose:
        tqdm.write(f"Counting the vocabulary of {input_path}...")
    model.build_vocab(corpus_file=str(input_path))
    _check_vocab(model.wv, tokenizer_vocab)
    if verbose:
        tqdm.write(
            f"Training sgns (gensim), window {window}, seed {seed}, {epochs} "
            f"epochs ({len(model.wv):_} words, {model.corpus_total_words:_} "
            f"tokens, {workers} workers)"
        )
    model.train(
        corpus_file=str(input_path),
        total_examples=model.corpus_count,
        total_words=model.corpus_total_words,
        epochs=model.epochs,
        callbacks=(
            [_EpochProgress(f"sgns, window {window}, seed {seed}")]
            if verbose
            else []
        ),
    )
    num_tokens, num_lines = model.corpus_total_words, model.corpus_count
    # Set by build_vocab
    assert num_tokens is not None and num_lines is not None
    return model.wv, num_tokens, num_lines


def _read_koan_vectors(
    embedding_path: Path,
) -> KeyedVectors:
    """kōan's text output: per line a word and its vector; the vocabulary
    file next to it has per line a word and its count.
    """
    counts = {}
    with open(f"{embedding_path}.vocab", encoding="utf-8") as f_in:
        for line in f_in:
            word, count = line.rstrip("\n").split(" ")
            counts[word] = int(count)
    words, rows = [], []
    with open(embedding_path, encoding="utf-8") as f_in:
        for line in f_in:
            word, *values = line.rstrip("\n").split(" ")
            if len(values) != VECTOR_SIZE:
                raise RuntimeError(
                    f"Malformed line for {word!r} in {embedding_path}"
                )
            words.append(word)
            rows.append(np.array(values, dtype=np.float32))
    if len(words) != len(counts) or set(words) != set(counts):
        raise RuntimeError(
            f"Words of {embedding_path} differ from its vocabulary file"
        )
    # Most frequent first, as in gensim
    order = sorted(range(len(words)), key=lambda i: -counts[words[i]])
    vectors = KeyedVectors(vector_size=VECTOR_SIZE)
    vectors.add_vectors(
        [words[i] for i in order], np.stack([rows[i] for i in order])
    )
    for word, count in counts.items():
        vectors.set_vecattr(word, "count", count)
    return vectors


def _train_koan(
    input_path: Path,
    tokenizer_vocab: set[str],
    min_freq: int,
    window: int,
    epochs: int,
    seed: int,
    workers: int,
    work_dir: Path,
    verbose: bool,
) -> tuple[KeyedVectors, int, int]:
    """Corrected CBOW with kōan; returns the vectors and the corpus' numbers
    of tokens and lines.
    """
    if not Path(KOAN_BINARY).is_file():
        raise FileNotFoundError(
            f"kōan not built at {KOAN_BINARY}; run "
            "`bash third_party/build_koan.sh` on this machine"
        )
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True)
    embedding_path = work_dir / "embeddings.txt"
    command = [
        KOAN_BINARY,
        "--files",
        str(input_path),
        "--cbow",
        "true",
        "--use-bad-update",
        "false",
        "--dim",
        str(VECTOR_SIZE),
        "--context-size",
        str(window),
        "--negatives",
        str(NEGATIVE),
        "--ns-exponent",
        str(NS_EXPONENT),
        "--downsample-threshold",
        str(SAMPLE),
        "--learning-rate",
        str(LEARNING_RATES["cbow"]),
        "--min-learning-rate",
        str(MIN_ALPHA),
        "--min-count",
        str(min_freq),
        "--epochs",
        str(epochs),
        "--threads",
        str(workers),
        "--seed",
        str(seed),
        "--enforce-max-line-length",
        "--embedding-path",
        str(embedding_path),
    ]
    if verbose:
        tqdm.write(
            f"Training cbow (kōan), window {window}, seed {seed}, {epochs} "
            f"epochs ({workers} workers)"
        )
    else:
        command.append("--no-progress")
    # kōan's output, echoed when verbose, is kept for its sentence count and
    # in case of failure
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    assert process.stdout is not None
    output = bytearray()
    while chunk := os.read(process.stdout.fileno(), 4096):
        output += chunk
        if verbose:
            sys.stdout.buffer.write(chunk)
            sys.stdout.flush()
    text = output.decode("utf-8", errors="replace")
    if process.wait() != 0:
        raise RuntimeError(
            f"kōan failed (exit {process.returncode}):\n{text[-3000:]}"
        )
    vectors = _read_koan_vectors(embedding_path)
    _check_vocab(vectors, tokenizer_vocab)
    num_lines = int(text.split("Total training sentences:")[1].split()[0])
    num_tokens = sum(
        int(vectors.get_vecattr(word, "count"))
        for word in vectors.index_to_key
    )
    shutil.rmtree(work_dir)
    return vectors, num_tokens, num_lines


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

    start = time.time()
    if arch == "sgns":
        vectors, num_tokens, num_lines = _train_gensim(
            input_path=input_path,
            tokenizer_vocab=tokenizer_vocab,
            min_freq=min_freq,
            window=window,
            epochs=epoch,
            seed=seed,
            workers=workers,
            verbose=verbose,
        )
    else:
        vectors, num_tokens, num_lines = _train_koan(
            input_path=input_path,
            tokenizer_vocab=tokenizer_vocab,
            min_freq=min_freq,
            window=window,
            epochs=epoch,
            seed=seed,
            workers=workers,
            work_dir=model_dir / "koan_output",
            verbose=verbose,
        )
    seconds = time.time() - start

    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / TRAINING_INFO_FILE).unlink(missing_ok=True)
    vectors.save(str(model_dir / VECTORS_FILE))
    info = {
        "language": lang,
        "architecture": arch,
        "implementation": IMPLEMENTATIONS[arch],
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
        # Mean of the context vectors, each updated with its share of the
        # error
        "cbow_update": "corrected" if arch == "cbow" else None,
        "shrink_windows": SHRINK_WINDOWS,
        "vocab_size": len(vectors),
        "corpus_total_words": num_tokens,
        "corpus_lines": num_lines,
        "workers": workers,
        "training_seconds": round(seconds, 1),
        "gensim_version": gensim.__version__ if arch == "sgns" else None,
        "koan_version": (
            f"{KOAN_COMMIT} + third_party/koan_seed.patch"
            if arch == "cbow"
            else None
        ),
    }
    with open(model_dir / TRAINING_INFO_FILE, "w", encoding="utf-8") as f_out:
        json.dump(info, f_out, indent=2)
    if verbose:
        tqdm.write(f"Saved model to {model_dir} ({seconds / 60:.1f} min)")

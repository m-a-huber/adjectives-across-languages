import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import conllu
from tokenizers import Tokenizer
from tqdm import tqdm

from config import DATA_DIR, OUT_DIR
from scripts.tokenizer_creation import (
    SPECIAL_TOKENS,
    get_tokenizer,
    get_tokenizer_dir,
)
from utils.ud_downloader import TREEBANKS, UD_RELEASE, download_ud_treebank

UD_SPLITS = ("train", "dev", "test")

UD_PATHS_BY_LANG: dict[str, dict[str, Path]] = {
    "en": {
        split: Path(f"{DATA_DIR}/en/UD_English-EWT/en_ewt-ud-{split}.conllu")
        for split in UD_SPLITS
    },
    "zh": {
        split: Path(
            f"{DATA_DIR}/zh/UD_Chinese-GSDSimp/zh_gsdsimp-ud-{split}.conllu"
        )
        for split in UD_SPLITS
    },
    "eu": {
        split: Path(f"{DATA_DIR}/eu/UD_Basque-BDT/eu_bdt-ud-{split}.conllu")
        for split in UD_SPLITS
    },
}

TRACKED_UPOS = ("ADJ", "VERB", "NOUN")

# define sentence type as a list of (form, upos) pairs
Sentence = list[tuple[str, str | None]]


@dataclass
class CoverageMetrics:
    split: str
    ud_token_count: int
    ud_type_count: int
    ud_sentence_count: int
    covered_ud_token_count: int
    covered_ud_type_count: int
    fully_covered_ud_sentence_count: int
    fully_covered_ud_sentence_fraction: float
    fully_covered_ud_sentence_token_count: int
    fully_covered_ud_sentence_upos_token_counts: dict[str, int]
    fully_covered_ud_sentence_upos_type_counts: dict[str, int]
    token_coverage: float
    type_coverage: float
    oov_type_count: int
    top_oov_types: list[tuple[str, int]]
    upos_token_coverage: dict[str, float]


def _get_outfile_coverage(
    lang: str,
    corpus_size: int,
    min_freq: int,
) -> Path:
    return Path(
        f"{OUT_DIR}/{lang}/coverage_{lang}_{corpus_size:_}_min_freq_"
        f"{min_freq}.json"
    )


def _split_into_tokens(
    text: str,
    backend: Tokenizer,
) -> list[str]:
    # Applies the tokenizer's normalizer and pre-tokenizer, but not its vocab
    # lookup, so that OOV words are kept rather than mapped to UNK
    normalized = backend.normalizer.normalize_str(text)
    return [
        token
        for token, _ in backend.pre_tokenizer.pre_tokenize_str(normalized)
    ]


def _fraction(
    numerator: int,
    denominator: int,
) -> float:
    return numerator / denominator if denominator else 0.0


def _load_training_counts(
    corpus_path: Path,
    backend: Tokenizer,
) -> tuple[Counter[str], int]:
    token_counts: Counter[str] = Counter()
    total_tokens = 0
    with open(corpus_path, encoding="utf-8") as f_in:
        for line_no, line in enumerate(f_in, start=1):
            row = line.strip()
            if not row:
                continue
            try:
                doc = json.loads(row)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {corpus_path} at line {line_no}: {exc}"
                ) from exc
            text = doc.get("text")
            if not isinstance(text, str):
                raise ValueError(
                    f"Non-string 'text' in {corpus_path} at line {line_no}"
                )
            tokens = _split_into_tokens(text=text, backend=backend)
            token_counts.update(tokens)
            total_tokens += len(tokens)
    return token_counts, total_tokens


def _load_ud_sentences(
    conllu_path: Path,
    backend: Tokenizer,
) -> list[Sentence]:
    sentences: list[Sentence] = []
    with open(conllu_path, encoding="utf-8") as f_in:
        for sentence in conllu.parse_incr(f_in):
            sentence_tokens: Sentence = []
            for token in sentence:
                # skip multiword-token ranges and empty nodes
                if not isinstance(token.get("id"), int):
                    continue
                form = token.get("form")
                if not isinstance(form, str):
                    raise ValueError(
                        f"Non-string FORM encountered in {conllu_path}"
                    )
                form_tokens = _split_into_tokens(text=form, backend=backend)
                if len(form_tokens) != 1:
                    raise ValueError(
                        f"FORM {form!r} in {conllu_path} does not map to "
                        f"exactly one tokenizer token: {form_tokens}"
                    )
                sentence_tokens.append((form_tokens[0], token.get("upos")))
            sentences.append(sentence_tokens)
    return sentences


def _ensure_ud_treebank(
    lang: str,
    ud_paths: dict[str, Path],
    verbose: bool,
) -> None:
    treebank = TREEBANKS[lang]
    destination = Path(DATA_DIR) / lang
    treebank_dir = destination / treebank
    if not treebank_dir.exists():
        download_ud_treebank(
            treebank=treebank,
            destination=destination,
            release=UD_RELEASE,
            verbose=verbose,
        )
    missing_ud = [path for path in ud_paths.values() if not path.exists()]
    if missing_ud:
        missing_joined = ", ".join(str(path) for path in missing_ud)
        raise FileNotFoundError(
            f"Expected UD files are missing after availability check: "
            f"{missing_joined}"
        )


def _compute_metrics(
    split: str,
    sentences: list[Sentence],
    train_vocab: set[str],
    top_k_oov: int,
) -> CoverageMetrics:
    ud_counts = Counter(form for sentence in sentences for form, _ in sentence)
    ud_token_count = sum(ud_counts.values())
    ud_type_count = len(ud_counts)
    covered_ud_token_count = sum(
        count for form, count in ud_counts.items() if form in train_vocab
    )
    covered_ud_type_count = len(ud_counts.keys() & train_vocab)
    oov_counts = {
        form: count
        for form, count in ud_counts.items()
        if form not in train_vocab
    }
    top_oov_types = sorted(
        oov_counts.items(),
        key=lambda x: (-x[1], x[0]),
    )[:top_k_oov]
    upos_token_coverage = {}
    for upos in TRACKED_UPOS:
        upos_forms = [
            form
            for sentence in sentences
            for form, token_upos in sentence
            if token_upos == upos
        ]
        upos_token_coverage[upos] = _fraction(
            sum(form in train_vocab for form in upos_forms),
            len(upos_forms),
        )
    fully_covered_sentences = [
        sentence
        for sentence in sentences
        if all(form in train_vocab for form, _ in sentence)
    ]
    fully_covered_ud_sentence_upos_token_counts = {
        upos: sum(
            token_upos == upos
            for sentence in fully_covered_sentences
            for _, token_upos in sentence
        )
        for upos in TRACKED_UPOS
    }
    fully_covered_ud_sentence_upos_type_counts = {
        upos: len(
            {
                form
                for sentence in fully_covered_sentences
                for form, token_upos in sentence
                if token_upos == upos
            }
        )
        for upos in TRACKED_UPOS
    }
    return CoverageMetrics(
        split=split,
        ud_token_count=ud_token_count,
        ud_type_count=ud_type_count,
        ud_sentence_count=len(sentences),
        covered_ud_token_count=covered_ud_token_count,
        covered_ud_type_count=covered_ud_type_count,
        fully_covered_ud_sentence_count=len(fully_covered_sentences),
        fully_covered_ud_sentence_fraction=_fraction(
            len(fully_covered_sentences), len(sentences)
        ),
        fully_covered_ud_sentence_token_count=sum(
            len(sentence) for sentence in fully_covered_sentences
        ),
        fully_covered_ud_sentence_upos_token_counts=(
            fully_covered_ud_sentence_upos_token_counts
        ),
        fully_covered_ud_sentence_upos_type_counts=(
            fully_covered_ud_sentence_upos_type_counts
        ),
        token_coverage=_fraction(covered_ud_token_count, ud_token_count),
        type_coverage=_fraction(covered_ud_type_count, ud_type_count),
        oov_type_count=len(oov_counts),
        top_oov_types=top_oov_types,
        upos_token_coverage=upos_token_coverage,
    )


def _write_table(
    title: str,
    split_names: list[str],
    rows: list[tuple[str, list[str]]],
) -> None:
    # metrics as rows, splits as columns
    label_width = max(len(label) for label, _ in rows)
    col_widths = [
        max(len(name), *(len(values[i]) for _, values in rows))
        for i, name in enumerate(split_names)
    ]
    header = " ".join(
        [f"{'':<{label_width}}"]
        + [f"{name:>{w}}" for name, w in zip(split_names, col_widths)]
    )
    tqdm.write("")
    tqdm.write(title)
    tqdm.write(header)
    tqdm.write("-" * len(header))
    for label, values in rows:
        tqdm.write(
            " ".join(
                [f"{label:<{label_width}}"]
                + [f"{v:>{w}}" for v, w in zip(values, col_widths)]
            )
        )


def _print_results(
    report: dict[str, Any],
) -> None:
    training = report["training"]
    results = report["results"]
    metrics_by_split = [
        CoverageMetrics(**metrics)
        for metrics in [*results["splits"].values(), results["combined"]]
    ]
    split_names = [metric.split for metric in metrics_by_split]
    tqdm.write(
        f"Training corpus: {training['token_count']:_} tokens, "
        f"{training['type_count_raw']:_} types, "
        f"{training['type_count_thresholded']:_} types with frequency >= "
        f"{report['metadata']['min_freq']}"
    )
    _write_table(
        title="Coverage of UD probing data by training vocabulary",
        split_names=split_names,
        rows=[
            (
                "UD tokens",
                [f"{m.ud_token_count:_}" for m in metrics_by_split],
            ),
            (
                "UD types",
                [f"{m.ud_type_count:_}" for m in metrics_by_split],
            ),
            (
                "Token coverage",
                [f"{m.token_coverage:.2%}" for m in metrics_by_split],
            ),
            (
                "Type coverage",
                [f"{m.type_coverage:.2%}" for m in metrics_by_split],
            ),
            (
                "Out-of-vocabulary types",
                [f"{m.oov_type_count:_}" for m in metrics_by_split],
            ),
            *(
                (
                    f"{upos} token coverage",
                    [
                        f"{m.upos_token_coverage[upos]:.2%}"
                        for m in metrics_by_split
                    ],
                )
                for upos in TRACKED_UPOS
            ),
        ],
    )
    _write_table(
        title="Fully covered UD sentences (all tokens in vocabulary)",
        split_names=split_names,
        rows=[
            (
                "UD sentences",
                [f"{m.ud_sentence_count:_}" for m in metrics_by_split],
            ),
            (
                "Fully covered sentences",
                [
                    f"{m.fully_covered_ud_sentence_count:_}"
                    for m in metrics_by_split
                ],
            ),
            (
                "Fraction fully covered",
                [
                    f"{m.fully_covered_ud_sentence_fraction:.2%}"
                    for m in metrics_by_split
                ],
            ),
            (
                "Tokens in fully covered sentences",
                [
                    f"{m.fully_covered_ud_sentence_token_count:_}"
                    for m in metrics_by_split
                ],
            ),
            *(
                (
                    f"{upos} tokens in fully covered sentences",
                    [
                        f"{upos_counts[upos]:_}"
                        for upos_counts in (
                            m.fully_covered_ud_sentence_upos_token_counts
                            for m in metrics_by_split
                        )
                    ],
                )
                for upos in TRACKED_UPOS
            ),
            *(
                (
                    f"{upos} types in fully covered sentences",
                    [
                        f"{upos_counts[upos]:_}"
                        for upos_counts in (
                            m.fully_covered_ud_sentence_upos_type_counts
                            for m in metrics_by_split
                        )
                    ],
                )
                for upos in TRACKED_UPOS
            ),
        ],
    )
    tqdm.write("")


def compute_coverage(
    lang: str,
    corpus_size: int,
    min_freq: int,
    top_k_oov: int,
    overwrite: bool,
    verbose: bool,
) -> None:
    if min_freq < 1:
        raise ValueError("`min_freq` must be >= 1")
    if top_k_oov < 1:
        raise ValueError("`top_k_oov` must be >= 1")
    training_path = Path(
        f"{OUT_DIR}/{lang}/corpus_{lang}_{corpus_size:_}.jsonl"
    )
    ud_paths = UD_PATHS_BY_LANG[lang]
    outfile_coverage = _get_outfile_coverage(
        lang=lang,
        corpus_size=corpus_size,
        min_freq=min_freq,
    )
    existing_report = outfile_coverage.exists()
    if existing_report and not overwrite:
        with open(outfile_coverage, encoding="utf-8") as f_in:
            report = json.load(f_in)
        if verbose:
            tqdm.write(
                f"Found coverage report at {outfile_coverage}; not overwriting"
            )
    else:
        try:
            if verbose:
                tqdm.write("Loading training and probing corpora...")
            if not training_path.exists():
                raise FileNotFoundError(
                    f"Training corpus not found at {training_path}"
                )
            _ensure_ud_treebank(lang=lang, ud_paths=ud_paths, verbose=verbose)
            if verbose:
                tqdm.write("Finished loading training and probing corpora")
            tokenizer = get_tokenizer(
                lang=lang,
                corpus_size=corpus_size,
                min_frequency=min_freq,
                overwrite=overwrite,
                verbose=verbose,
            )
            backend = tokenizer.backend_tokenizer
            training_vocab_thresholded = set(tokenizer.get_vocab()) - set(
                SPECIAL_TOKENS
            )
            training_counts, training_token_count = _load_training_counts(
                corpus_path=training_path,
                backend=backend,
            )
            metrics_by_split: list[CoverageMetrics] = []
            combined_sentences: list[Sentence] = []
            for split, ud_path in ud_paths.items():
                if verbose:
                    tqdm.write(f"Loading UD split '{split}' from {ud_path}")
                sentences = _load_ud_sentences(
                    conllu_path=ud_path,
                    backend=backend,
                )
                combined_sentences.extend(sentences)
                metrics_by_split.append(
                    _compute_metrics(
                        split=split,
                        sentences=sentences,
                        train_vocab=training_vocab_thresholded,
                        top_k_oov=top_k_oov,
                    )
                )
            combined_metrics = _compute_metrics(
                split="combined",
                sentences=combined_sentences,
                train_vocab=training_vocab_thresholded,
                top_k_oov=top_k_oov,
            )
            report = {
                "metadata": {
                    "language": lang,
                    "corpus_size": corpus_size,
                    "ud_split": list(UD_SPLITS),
                    "min_freq": min_freq,
                    "top_k_oov": top_k_oov,
                    "case_sensitive": False,
                    "strip_accents": False,
                    "includes_punctuation": True,
                    "tokenizer": str(
                        get_tokenizer_dir(
                            lang=lang,
                            corpus_size=corpus_size,
                            min_frequency=min_freq,
                        )
                    ),
                },
                "paths": {
                    "training_corpus": str(training_path),
                    "ud_files": {
                        split: str(path) for split, path in ud_paths.items()
                    },
                    "output": str(outfile_coverage),
                },
                "training": {
                    "token_count": training_token_count,
                    "type_count_raw": len(training_counts),
                    "type_count_thresholded": len(training_vocab_thresholded),
                },
                "results": {
                    "splits": {m.split: asdict(m) for m in metrics_by_split},
                    "combined": asdict(combined_metrics),
                },
            }
            outfile_coverage.parent.mkdir(parents=True, exist_ok=True)
            with open(outfile_coverage, "w", encoding="utf-8") as f_out:
                json.dump(report, f_out, ensure_ascii=False, indent=2)
            if verbose:
                tqdm.write(f"Saved coverage report to {outfile_coverage}")
        except BaseException:
            if not existing_report:
                outfile_coverage.unlink(missing_ok=True)
            raise
    if verbose:
        _print_results(report=report)
    return

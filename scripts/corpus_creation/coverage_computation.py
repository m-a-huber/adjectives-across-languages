import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer
from tqdm import tqdm

from config import (
    BALANCED_BINS,
    CORPUS_OUT_DIR,
    PROBE_SETS,
    TRACKED_CLASSES,
)
from scripts.corpus_creation.ctb_loading import CTB_DIR
from scripts.probing.probe_loading import (
    MAX_UNK_FRACTION,
    MIN_SENTENCE_TOKENS,
    PROBE_DATA,
    UD_PATHS_BY_LANG,
    ProbeSentence,
    check_binning_config,
    is_admissible,
    load_probe_sections,
    split_into_tokens,
)
from scripts.utils.tokenizer_creation import (
    SPECIAL_TOKENS,
    get_tokenizer,
    get_tokenizer_dir,
)


@dataclass
class ClassMetrics:
    gold_token_count: int
    in_vocab_token_count: int
    eligible_token_count: int
    eligible_type_count: int
    capped_eligible_token_count: int


@dataclass
class CoverageMetrics:
    section: str
    sentence_count: int
    admissible_sentence_count: int
    admissible_sentence_fraction: float
    admissible_sentence_token_count: int
    token_count: int
    type_count: int
    covered_token_count: int
    covered_type_count: int
    token_coverage: float
    type_coverage: float
    oov_type_count: int
    top_oov_types: list[tuple[str, int]]
    class_metrics: dict[str, ClassMetrics]
    # Largest per-class sample size N available under the per-type cap
    max_sample_sizes: dict[str, int]

    @classmethod
    def from_dict(
        cls,
        metrics: dict[str, Any],
    ) -> "CoverageMetrics":
        fields = dict(metrics)
        class_metrics = {
            name: ClassMetrics(**class_metrics_dict)
            for name, class_metrics_dict in fields.pop("class_metrics").items()
        }
        return cls(**fields, class_metrics=class_metrics)


def _get_outfile_coverage(
    lang: str,
    corpus_size: int,
    min_freq: int,
    type_cap: int,
) -> Path:
    return Path(
        f"{CORPUS_OUT_DIR}/{lang}/coverage_{lang}_{corpus_size:_}_min_freq_"
        f"{min_freq}_type_cap_{type_cap}.json"
    )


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
            tokens = split_into_tokens(text=text, backend=backend)
            token_counts.update(tokens)
            total_tokens += len(tokens)
    return token_counts, total_tokens


def _compute_class_metrics(
    sentences: list[ProbeSentence],
    admissible: list[bool],
    class_tags: tuple[str, ...],
    train_vocab: set[str],
    type_cap: int,
) -> ClassMetrics:
    # (form, in admissible sentence) for every class token
    class_tokens = [
        (form, is_admissible)
        for sentence, is_admissible in zip(sentences, admissible)
        for form, tag in zip(sentence.forms, sentence.tags)
        if tag in class_tags
    ]
    eligible_counts = Counter(
        form
        for form, is_admissible in class_tokens
        if is_admissible and form in train_vocab
    )
    return ClassMetrics(
        gold_token_count=len(class_tokens),
        in_vocab_token_count=sum(
            form in train_vocab for form, _ in class_tokens
        ),
        eligible_token_count=sum(eligible_counts.values()),
        eligible_type_count=len(eligible_counts),
        capped_eligible_token_count=sum(
            min(count, type_cap) for count in eligible_counts.values()
        ),
    )


def _compute_metrics(
    lang: str,
    section: str,
    sentences: list[ProbeSentence],
    train_vocab: set[str],
    type_cap: int,
    top_k_oov: int,
) -> CoverageMetrics:
    token_counts = Counter(
        form for sentence in sentences for form in sentence.forms
    )
    token_count = sum(token_counts.values())
    type_count = len(token_counts)
    covered_token_count = sum(
        count for form, count in token_counts.items() if form in train_vocab
    )
    covered_type_count = len(token_counts.keys() & train_vocab)
    oov_counts = {
        form: count
        for form, count in token_counts.items()
        if form not in train_vocab
    }
    top_oov_types = sorted(
        oov_counts.items(),
        key=lambda x: (-x[1], x[0]),
    )[:top_k_oov]
    admissible = [
        is_admissible(sentence=sentence, train_vocab=train_vocab)
        for sentence in sentences
    ]
    class_metrics = {
        class_name: _compute_class_metrics(
            sentences=sentences,
            admissible=admissible,
            class_tags=class_tags,
            train_vocab=train_vocab,
            type_cap=type_cap,
        )
        for class_name, class_tags in TRACKED_CLASSES[lang].items()
    }
    max_sample_sizes = {
        class_name: metrics.capped_eligible_token_count
        for class_name, metrics in class_metrics.items()
    }
    # A balanced bin draws N / k tokens from each of its k components
    for bin_name, components in BALANCED_BINS[lang].items():
        max_sample_sizes[bin_name] = len(components) * min(
            max_sample_sizes[component] for component in components
        )
    return CoverageMetrics(
        section=section,
        sentence_count=len(sentences),
        admissible_sentence_count=sum(admissible),
        admissible_sentence_fraction=_fraction(
            sum(admissible), len(sentences)
        ),
        admissible_sentence_token_count=sum(
            len(sentence.forms)
            for sentence, is_admissible in zip(sentences, admissible)
            if is_admissible
        ),
        token_count=token_count,
        type_count=type_count,
        covered_token_count=covered_token_count,
        covered_type_count=covered_type_count,
        token_coverage=_fraction(covered_token_count, token_count),
        type_coverage=_fraction(covered_type_count, type_count),
        oov_type_count=len(oov_counts),
        top_oov_types=top_oov_types,
        class_metrics=class_metrics,
        max_sample_sizes=max_sample_sizes,
    )


def _write_table(
    title: str,
    section_names: list[str],
    rows: list[tuple[str, list[str]]],
) -> None:
    # Metrics as rows, sections as columns
    label_width = max(len(label) for label, _ in rows)
    col_widths = [
        max(len(name), *(len(values[i]) for _, values in rows))
        for i, name in enumerate(section_names)
    ]
    header = " ".join(
        [f"{'':<{label_width}}"]
        + [f"{name:>{w}}" for name, w in zip(section_names, col_widths)]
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
    metadata = report["metadata"]
    training = report["training"]
    results = report["results"]
    metrics_by_section = [
        CoverageMetrics.from_dict(metrics)
        for metrics in [*results["sections"].values(), results["combined"]]
    ]
    section_names = [metric.section for metric in metrics_by_section]
    tqdm.write(
        f"Training corpus: {training['token_count']:_} tokens, "
        f"{training['type_count_raw']:_} types, "
        f"{training['type_count_thresholded']:_} types with frequency >= "
        f"{metadata['min_freq']}"
    )
    tqdm.write(f"Probe data: {metadata['probe_data']}")
    _write_table(
        title="Coverage of probing data by training vocabulary",
        section_names=section_names,
        rows=[
            (
                "Tokens",
                [f"{m.token_count:_}" for m in metrics_by_section],
            ),
            (
                "Types",
                [f"{m.type_count:_}" for m in metrics_by_section],
            ),
            (
                "Token coverage",
                [f"{m.token_coverage:.2%}" for m in metrics_by_section],
            ),
            (
                "Type coverage",
                [f"{m.type_coverage:.2%}" for m in metrics_by_section],
            ),
            (
                "Out-of-vocabulary types",
                [f"{m.oov_type_count:_}" for m in metrics_by_section],
            ),
        ],
    )
    _write_table(
        title=(
            f"Admissible sentences (>= {metadata['min_sentence_tokens']} "
            f"tokens, <= {metadata['max_unk_fraction']:.0%} UNK)"
        ),
        section_names=section_names,
        rows=[
            (
                "Sentences",
                [f"{m.sentence_count:_}" for m in metrics_by_section],
            ),
            (
                "Admissible sentences",
                [
                    f"{m.admissible_sentence_count:_}"
                    for m in metrics_by_section
                ],
            ),
            (
                "Fraction admissible",
                [
                    f"{m.admissible_sentence_fraction:.2%}"
                    for m in metrics_by_section
                ],
            ),
            (
                "Tokens in admissible sentences",
                [
                    f"{m.admissible_sentence_token_count:_}"
                    for m in metrics_by_section
                ],
            ),
        ],
    )
    for class_name, class_tags in metadata["tracked_classes"].items():
        class_metrics = [
            m.class_metrics[class_name] for m in metrics_by_section
        ]
        rows = [
            (
                "Gold tokens",
                [f"{c.gold_token_count:_}" for c in class_metrics],
            ),
        ]
        rows.extend(
            [
                (
                    "In-vocabulary tokens",
                    [f"{c.in_vocab_token_count:_}" for c in class_metrics],
                ),
                (
                    "Eligible tokens",
                    [f"{c.eligible_token_count:_}" for c in class_metrics],
                ),
                (
                    "Eligible types",
                    [f"{c.eligible_type_count:_}" for c in class_metrics],
                ),
                (
                    f"Eligible tokens, capped at {metadata['type_cap']}/type",
                    [
                        f"{c.capped_eligible_token_count:_}"
                        for c in class_metrics
                    ],
                ),
            ]
        )
        _write_table(
            title=f"Target tokens: {class_name} ({', '.join(class_tags)})",
            section_names=section_names,
            rows=rows,
        )
    _write_table(
        title=(
            f"Max sample size N per class (type cap {metadata['type_cap']})"
        ),
        section_names=section_names,
        rows=[
            *(
                (
                    bin_name,
                    [
                        f"{m.max_sample_sizes[bin_name]:_}"
                        for m in metrics_by_section
                    ],
                )
                for bin_name in metrics_by_section[0].max_sample_sizes
            ),
            # N is shared by all classes of a probe set
            *(
                (
                    f"Probe set {probe_set} (min over its classes)",
                    [
                        f"{min(m.max_sample_sizes[c] for c in roles.values()):_}"  # ruff: ignore[line-too-long]
                        for m in metrics_by_section
                    ],
                )
                for probe_set, roles in metadata["probe_sets"].items()
            ),
        ],
    )
    tqdm.write("")


def compute_coverage(
    lang: str,
    corpus_size: int,
    min_freq: int,
    type_cap: int,
    top_k_oov: int,
    overwrite: bool,
    verbose: bool,
) -> None:
    check_binning_config(lang)
    if min_freq < 1:
        raise ValueError("`min_freq` must be >= 1")
    if type_cap < 1:
        raise ValueError("`type_cap` must be >= 1")
    if top_k_oov < 1:
        raise ValueError("`top_k_oov` must be >= 1")
    training_path = Path(
        f"{CORPUS_OUT_DIR}/{lang}/corpus_{lang}_{corpus_size:_}.jsonl"
    )
    outfile_coverage = _get_outfile_coverage(
        lang=lang,
        corpus_size=corpus_size,
        min_freq=min_freq,
        type_cap=type_cap,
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
            if not training_path.exists():
                raise FileNotFoundError(
                    f"Training corpus not found at {training_path}"
                )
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
            if verbose:
                tqdm.write("Loading training corpus...")
            training_counts, training_token_count = _load_training_counts(
                corpus_path=training_path,
                backend=backend,
            )
            if verbose:
                tqdm.write("Loading probing data...")
            sentences_by_section = load_probe_sections(
                lang=lang,
                backend=backend,
                verbose=verbose,
            )
            if lang == "zh":
                probe_paths: str | dict[str, str] = str(CTB_DIR)
            else:
                probe_paths = {
                    split: str(path)
                    for split, path in UD_PATHS_BY_LANG[lang].items()
                }
            if verbose:
                tqdm.write("Finished loading training and probing data")
            metrics_by_section = [
                _compute_metrics(
                    lang=lang,
                    section=section,
                    sentences=sentences,
                    train_vocab=training_vocab_thresholded,
                    type_cap=type_cap,
                    top_k_oov=top_k_oov,
                )
                for section, sentences in sentences_by_section.items()
            ]
            combined_metrics = _compute_metrics(
                lang=lang,
                section="combined",
                sentences=[
                    sentence
                    for sentences in sentences_by_section.values()
                    for sentence in sentences
                ],
                train_vocab=training_vocab_thresholded,
                type_cap=type_cap,
                top_k_oov=top_k_oov,
            )
            report = {
                "metadata": {
                    "language": lang,
                    "corpus_size": corpus_size,
                    "probe_data": PROBE_DATA[lang],
                    "sections": list(sentences_by_section),
                    "tracked_classes": TRACKED_CLASSES[lang],
                    "balanced_bins": BALANCED_BINS[lang],
                    "probe_sets": PROBE_SETS[lang],
                    "min_freq": min_freq,
                    "min_sentence_tokens": MIN_SENTENCE_TOKENS,
                    "max_unk_fraction": MAX_UNK_FRACTION,
                    "type_cap": type_cap,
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
                    "probe_data": probe_paths,
                    "output": str(outfile_coverage),
                },
                "training": {
                    "token_count": training_token_count,
                    "type_count_raw": len(training_counts),
                    "type_count_thresholded": len(training_vocab_thresholded),
                },
                "results": {
                    "sections": {
                        m.section: asdict(m) for m in metrics_by_section
                    },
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

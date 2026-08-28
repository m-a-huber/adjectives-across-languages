import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import conllu
from tqdm import tqdm

from config import DATA_DIR, OUT_DIR
from utils.ud_downloader import TREEBANKS, UD_RELEASE, download_ud_treebank

UD_PATHS_BY_LANG: dict[str, dict[str, Path]] = {
    "en": {
        split: Path(f"{DATA_DIR}/en/UD_English-EWT/en_ewt-ud-{split}.conllu")
        for split in ("train", "dev", "test")
    },
    "zh": {
        split: Path(
            f"{DATA_DIR}/zh/UD_Chinese-GSDSimp/zh_gsdsimp-ud-{split}.conllu"
        )
        for split in ("train", "dev", "test")
    },
    "eu": {
        split: Path(f"{DATA_DIR}/eu/UD_Basque-BDT/eu_bdt-ud-{split}.conllu")
        for split in ("train", "dev", "test")
    },
}

TRACKED_UPOS = ("ADJ", "VERB", "NOUN")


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
    token_coverage: float
    type_coverage: float
    oov_type_count: int
    top_oov_types: list[tuple[str, int]]
    upos_token_coverage: dict[str, float]


def _load_training_counts(
    corpus_path: Path,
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
            tokens = text.split()
            token_counts.update(tokens)
            total_tokens += len(tokens)
    return token_counts, total_tokens


def _load_ud_counts(
    conllu_path: Path,
) -> tuple[
    Counter[str],
    dict[str, Counter[str]],
    list[list[tuple[str, str | None]]],
]:
    token_counts: Counter[str] = Counter()
    token_counts_by_upos = {upos: Counter[str]() for upos in TRACKED_UPOS}
    tokens_by_sentence: list[list[tuple[str, str | None]]] = []
    with open(conllu_path, encoding="utf-8") as f_in:
        for sentence in conllu.parse_incr(f_in):
            sentence_tokens = []
            for token in sentence:
                token_id = token.get("id")
                form = token.get("form")
                if not isinstance(token_id, int):
                    continue
                if not isinstance(form, str):
                    raise ValueError(
                        f"Non-string FORM encountered in {conllu_path}"
                    )
                token_counts[form] += 1
                upos = token.get("upos")
                sentence_tokens.append((form, upos))
                if upos in TRACKED_UPOS:
                    token_counts_by_upos[upos][form] += 1
            tokens_by_sentence.append(sentence_tokens)
    return token_counts, token_counts_by_upos, tokens_by_sentence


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
    ud_counts: Counter[str],
    ud_counts_by_upos: dict[str, Counter[str]],
    tokens_by_sentence: list[list[tuple[str, str | None]]],
    train_vocab: set[str],
    top_k_oov: int,
) -> CoverageMetrics:
    ud_types = set(ud_counts.keys())
    covered_types = ud_types & train_vocab
    covered_token_count = sum(
        count for token, count in ud_counts.items() if token in train_vocab
    )
    ud_token_count = sum(ud_counts.values())
    ud_type_count = len(ud_types)
    ud_sentence_count = len(tokens_by_sentence)
    covered_ud_type_count = len(covered_types)
    fully_covered_sentences = [
        tokens
        for tokens in tokens_by_sentence
        if all(form in train_vocab for form, _ in tokens)
    ]
    fully_covered_ud_sentence_count = len(fully_covered_sentences)
    fully_covered_ud_sentence_fraction = (
        fully_covered_ud_sentence_count / ud_sentence_count
        if ud_sentence_count
        else 0.0
    )
    fully_covered_ud_sentence_token_count = sum(
        len(tokens) for tokens in fully_covered_sentences
    )
    fully_covered_ud_sentence_upos_token_counts = {
        upos: sum(
            token_upos == upos
            for sentence in fully_covered_sentences
            for _, token_upos in sentence
        )
        for upos in TRACKED_UPOS
    }
    token_coverage = (
        covered_token_count / ud_token_count if ud_token_count else 0.0
    )
    type_coverage = (
        covered_ud_type_count / ud_type_count if ud_type_count else 0.0
    )
    oov_counts = Counter(
        {
            token: count
            for token, count in ud_counts.items()
            if token not in train_vocab
        }
    )
    top_oov = sorted(
        oov_counts.items(),
        key=lambda x: (-x[1], x[0]),
    )[:top_k_oov]
    upos_token_coverage = {}
    for upos, upos_counts in ud_counts_by_upos.items():
        upos_token_count = sum(upos_counts.values())
        covered_upos_token_count = sum(
            count
            for token, count in upos_counts.items()
            if token in train_vocab
        )
        upos_token_coverage[upos] = (
            covered_upos_token_count / upos_token_count
            if upos_token_count
            else 0.0
        )
    return CoverageMetrics(
        split=split,
        ud_token_count=ud_token_count,
        ud_type_count=ud_type_count,
        ud_sentence_count=ud_sentence_count,
        covered_ud_token_count=covered_token_count,
        covered_ud_type_count=covered_ud_type_count,
        fully_covered_ud_sentence_count=fully_covered_ud_sentence_count,
        fully_covered_ud_sentence_fraction=(
            fully_covered_ud_sentence_fraction
        ),
        fully_covered_ud_sentence_token_count=(
            fully_covered_ud_sentence_token_count
        ),
        fully_covered_ud_sentence_upos_token_counts=(
            fully_covered_ud_sentence_upos_token_counts
        ),
        token_coverage=token_coverage,
        type_coverage=type_coverage,
        oov_type_count=len(oov_counts),
        top_oov_types=top_oov,
        upos_token_coverage=upos_token_coverage,
    )


def _print_results_table(
    training_token_count: int,
    training_type_count_raw: int,
    training_type_count_thresholded: int,
    freq_thresh: int,
    metrics_by_split: list[CoverageMetrics],
) -> None:
    tqdm.write(
        "Training corpus: "
        f"tokens={training_token_count:_}, "
        f"types(raw)={training_type_count_raw:_}, "
        f"types(freq>={freq_thresh})={training_type_count_thresholded:_}"
    )

    header = (
        f"{'split':<8} {'ud_tokens':>12} {'ud_types':>10} "
        f"{'tok_cov':>9} {'type_cov':>9} {'oov_types':>10} "
        f"{'adj_cov':>9} {'verb_cov':>9} {'noun_cov':>9}"
    )
    tqdm.write(header)
    tqdm.write("-" * len(header))
    for metric in metrics_by_split:
        tqdm.write(
            f"{metric.split:<8} "
            f"{metric.ud_token_count:>12_} "
            f"{metric.ud_type_count:>10_} "
            f"{metric.token_coverage:>9.2%} "
            f"{metric.type_coverage:>9.2%} "
            f"{metric.oov_type_count:>10_} "
            f"{metric.upos_token_coverage['ADJ']:>9.2%} "
            f"{metric.upos_token_coverage['VERB']:>9.2%} "
            f"{metric.upos_token_coverage['NOUN']:>9.2%}"
        )


def _print_sentence_coverage(
    metrics_by_split: list[CoverageMetrics],
) -> None:
    for metric in metrics_by_split:
        tqdm.write(
            f"{metric.split}: "
            f"UD sentences={metric.ud_sentence_count:_}, "
            "fully covered sentences="
            f"{metric.fully_covered_ud_sentence_count:_} "
            f"({metric.fully_covered_ud_sentence_fraction:.2%}), "
            "tokens in fully covered sentences="
            f"{metric.fully_covered_ud_sentence_token_count:_}, "
            "ADJ="
            f"{metric.fully_covered_ud_sentence_upos_token_counts['ADJ']:_}, "
            "VERB="
            f"{metric.fully_covered_ud_sentence_upos_token_counts['VERB']:_}, "
            "NOUN="
            f"{metric.fully_covered_ud_sentence_upos_token_counts['NOUN']:_}"
        )


def compute_coverage(
    lang: str,
    corpus_size: int,
    ud_split: str,
    freq_thresh: int,
    top_k_oov: int,
    overwrite: bool,
    verbose: bool,
) -> None:
    if freq_thresh < 1:
        raise ValueError("freq_thresh must be >= 1")
    if top_k_oov < 1:
        raise ValueError("top_k_oov must be >= 1")
    splits = ["train", "dev", "test"] if ud_split == "all" else [ud_split]
    training_path = Path(
        f"{OUT_DIR}/{lang}/corpus_{lang}_{corpus_size:_}.jsonl"
    )
    ud_paths = {split: UD_PATHS_BY_LANG[lang][split] for split in splits}
    outfile_coverage = Path(
        f"{OUT_DIR}/{lang}/coverage_{lang}_{corpus_size:_}_freq_thresh_{freq_thresh}.json"
    )
    existing_report = outfile_coverage.exists()
    if existing_report and not overwrite:
        if verbose:
            tqdm.write(
                f"Found coverage report at {outfile_coverage}; not overwriting"
            )
        with open(outfile_coverage, encoding="utf-8") as f_in:
            report = json.load(f_in)
        report_metrics = [
            *report["results"]["splits"].values(),
            report["results"]["combined"],
        ]
        if all(
            "upos_token_coverage" in metrics
            and "ud_sentence_count" in metrics
            and "fully_covered_ud_sentence_count" in metrics
            and "fully_covered_ud_sentence_fraction" in metrics
            and "fully_covered_ud_sentence_token_count" in metrics
            and "fully_covered_ud_sentence_upos_token_counts" in metrics
            for metrics in report_metrics
        ):
            metrics_by_split = [
                CoverageMetrics(**metrics)
                for metrics in report["results"]["splits"].values()
            ]
            metrics_by_split.append(
                CoverageMetrics(**report["results"]["combined"])
            )
            _print_results_table(
                training_token_count=report["training"]["token_count"],
                training_type_count_raw=report["training"]["type_count_raw"],
                training_type_count_thresholded=report["training"][
                    "type_count_thresholded"
                ],
                freq_thresh=report["metadata"]["freq_thresh"],
                metrics_by_split=metrics_by_split,
            )
            if verbose:
                _print_sentence_coverage(metrics_by_split)
            return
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
        training_counts, training_token_count = _load_training_counts(
            training_path
        )
        training_vocab_raw = set(training_counts.keys())
        training_vocab_thresholded = {
            token
            for token, count in training_counts.items()
            if count >= freq_thresh
        }
        metrics_by_split: list[CoverageMetrics] = []
        combined_ud_counts: Counter[str] = Counter()
        combined_ud_counts_by_upos = {
            upos: Counter[str]() for upos in TRACKED_UPOS
        }
        combined_tokens_by_sentence: list[list[tuple[str, str | None]]] = []
        for split in splits:
            ud_path = ud_paths[split]
            if verbose:
                tqdm.write(f"Loading UD split '{split}' from {ud_path}")
            (
                ud_counts,
                ud_counts_by_upos,
                tokens_by_sentence,
            ) = _load_ud_counts(ud_path)
            combined_ud_counts.update(ud_counts)
            combined_tokens_by_sentence.extend(tokens_by_sentence)
            for upos in TRACKED_UPOS:
                combined_ud_counts_by_upos[upos].update(
                    ud_counts_by_upos[upos]
                )
            metrics_by_split.append(
                _compute_metrics(
                    split=split,
                    ud_counts=ud_counts,
                    ud_counts_by_upos=ud_counts_by_upos,
                    tokens_by_sentence=tokens_by_sentence,
                    train_vocab=training_vocab_thresholded,
                    top_k_oov=top_k_oov,
                )
            )
        combined_metrics = _compute_metrics(
            split="combined",
            ud_counts=combined_ud_counts,
            ud_counts_by_upos=combined_ud_counts_by_upos,
            tokens_by_sentence=combined_tokens_by_sentence,
            train_vocab=training_vocab_thresholded,
            top_k_oov=top_k_oov,
        )
        metrics_for_display = [*metrics_by_split, combined_metrics]
        _print_results_table(
            training_token_count=training_token_count,
            training_type_count_raw=len(training_vocab_raw),
            training_type_count_thresholded=len(training_vocab_thresholded),
            freq_thresh=freq_thresh,
            metrics_by_split=metrics_for_display,
        )
        if verbose:
            _print_sentence_coverage(metrics_for_display)
        report = {
            "metadata": {
                "language": lang,
                "corpus_size": corpus_size,
                "ud_split": splits,
                "freq_thresh": freq_thresh,
                "top_k_oov": top_k_oov,
                "case_sensitive": True,
                "includes_punctuation": True,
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
                "type_count_raw": len(training_vocab_raw),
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
    return

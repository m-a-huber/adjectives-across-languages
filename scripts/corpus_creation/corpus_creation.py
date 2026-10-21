import base64
import gzip
import json
import re
import unicodedata
import warnings
from collections.abc import Generator, Iterable
from pathlib import Path
from string import Template

import abclf
import hanlp
import hanzidentifier
import numpy as np
import stanza
from hanlp.components.tokenizers.transformer import TransformerTaggingTokenizer
from hanlp.pretrained.tok import CTB9_TOK_ELECTRA_SMALL
from tqdm import tqdm

from config import ADMISSIBLE_YEARS, CORPUS_OUT_DIR, TRAIN_DATA_DIR
from scripts.corpus_creation.download_and_extraction import (
    download_archive,
    extract_jsonl_from_tar_bz2,
)
from scripts.utils.exceptions import UnsupportedLanguage

URLS = {
    "en": Template(
        "https://data.statmt.org/news-crawl/doc/en/news-docs.$year.en.filtered.gz"
    ),
    "zh": Template(
        "https://data.statmt.org/news-crawl/doc/zh/news-docs.$year.zh.filtered.gz"
    ),
    "eu": "https://www.ixa.eus/euscrawl/files/euscrawl-v1-free-jsonl.tar.bz2",
}

NON_NEWS_SOURCES_EU = {
    "bilbo-hiria",
    "sarean",
    "wikipedia",
}

# Chinese word segmenter trained on CTB 9.0, so that the training text follows
# the word standard of the CTB probing data
ZH_SEGMENTER = CTB9_TOK_ELECTRA_SMALL

Pipeline = stanza.Pipeline | TransformerTaggingTokenizer


def make_pipeline(
    lang: str,
) -> Pipeline:
    if lang == "en":
        return stanza.Pipeline(
            "en",
            package="ewt",
            processors="tokenize,mwt",
            tokenize_no_ssplit=True,
            use_gpu=False,
            verbose=False,
        )
    elif lang == "zh":
        # Runs on GPU if available
        segmenter = hanlp.load(ZH_SEGMENTER, verbose=False)
        segmenter.config.output_spans = True
        return segmenter
    elif lang == "eu":
        return stanza.Pipeline(
            "eu",
            package="bdt",
            processors="tokenize",
            tokenize_no_ssplit=True,
            use_gpu=False,
            verbose=False,
        )
    else:
        raise UnsupportedLanguage(lang)


def segment_zh(
    segmenter: TransformerTaggingTokenizer,
    texts: list[str],
) -> list[list[tuple[int, int]]]:
    """Character spans (start, end) of the words of each text. A word
    containing whitespace is split at it, as the whitespace pre-tokenizer of
    the word-level tokenizer would split it after the words are joined with
    spaces.
    """
    if not texts:
        return []
    spans_by_text: list[list[tuple[int, int]]] = []
    for text, words in zip(texts, segmenter(texts)):
        spans: list[tuple[int, int]] = []
        for word, start, end in words:
            if text[start:end] != word:
                raise ValueError(
                    f"Segmenter offsets ({start}, {end}) do not match word "
                    f"{word!r} in {text!r}"
                )
            spans.extend(
                (start + match.start(), start + match.end())
                for match in re.finditer(r"\S+", word)
            )
        spans_by_text.append(spans)
    return spans_by_text


def _get_line_iter_for_year(
    lang: str,
    year: str,
) -> Generator[str, None, None]:
    archive_file = Path(
        f"{TRAIN_DATA_DIR}/{lang}/news_crawl_files/news-docs.{year}.{lang}.filtered.gz"
    )
    if not archive_file.exists():
        url_template = URLS[lang]
        assert isinstance(url_template, Template)
        url = url_template.substitute(year=year)
        download_archive(url=url, archive_file=archive_file)
    with gzip.open(
        archive_file,
        "rt",
        encoding="utf-8",
    ) as f_in:
        yield from f_in


def _iter_lines_by_year(
    lang: str,
    verbose: bool,
) -> Iterable[tuple[str | None, Generator[str, None, None]]]:
    # Yields (year, line_iter) pairs so a finished year's archive can be
    # abandoned without reading the rest of its file
    if lang in {"en", "zh"}:
        for year in ADMISSIBLE_YEARS[lang]:
            yield year, _get_line_iter_for_year(lang=lang, year=year)
    elif lang == "eu":
        yield None, _get_line_iter_eu(verbose=verbose)
    else:
        raise UnsupportedLanguage(lang)


def _get_line_iter_eu(
    verbose: bool,
) -> Generator[str, None, None]:
    extracted_jsonl = Path(
        f"{TRAIN_DATA_DIR}/eu/euscrawl_files/euscrawl-v1-free-jsonl/euscrawl-v1.free.jsonl"
    )
    if extracted_jsonl.exists():
        if verbose:
            tqdm.write(f"Found extracted corpus at {extracted_jsonl}")
    else:
        archive_file = Path(
            f"{TRAIN_DATA_DIR}/eu/euscrawl_files/euscrawl-v1-free-jsonl.tar.bz2"
        )
        if not archive_file.exists():
            url = URLS["eu"]
            assert isinstance(url, str)
            download_archive(url=url, archive_file=archive_file)
        if verbose:
            tqdm.write("Extracting JSONL-corpus...")
        extracted_jsonl = extract_jsonl_from_tar_bz2(
            archive_file=archive_file,
            remove_archive=True,
        )
        if verbose:
            tqdm.write("Finished extracting JSONL-corpus")
    with open(extracted_jsonl, encoding="utf-8") as f_in:
        yield from f_in


def _get_year_month_source(
    line: str,
    lang: str,
) -> tuple[str | None, str | None, str | None]:
    # Extracts year/month/source without decoding document text
    if lang in {"en", "zh"}:
        cols = line.rstrip("\n").split("\t")
        doc_year, doc_month, doc_source = cols[0][0:4], cols[0][4:6], None
    elif lang == "eu":
        try:
            doc = json.loads(line)
        except json.JSONDecodeError:
            return None, None, None
        doc_year, doc_month, doc_source = (
            str(doc.get("year")),
            str(doc.get("month")),
            doc.get("source"),
        )
    else:
        raise UnsupportedLanguage(lang)
    # Pad year and month with leading zeros to length 4 and 2, respectively
    doc_year, doc_month = doc_year.zfill(4), doc_month.zfill(2)
    return doc_year, doc_month, doc_source


def _strip_invisible_chars(text: str) -> str:
    # Drops Unicode "format" chars (e.g. soft hyphens, zero-width spaces)
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")


def _get_doc_text(
    line: str,
    lang: str,
) -> str | None:
    if lang in {"en", "zh"}:
        cols = line.rstrip("\n").split("\t")
        text = base64.b64decode(cols[2]).decode("utf-8", errors="strict")
        return _strip_invisible_chars(text)
    elif lang == "eu":
        try:
            doc = json.loads(line)
        except json.JSONDecodeError:
            return None
        text = doc.get("text")
        return _strip_invisible_chars(text) if text is not None else None
    else:
        raise UnsupportedLanguage(lang)


def _process_doc_text(
    lang: str,
    text: str,
    pipeline: Pipeline | None,
) -> str:
    if pipeline is None:
        pipeline = make_pipeline(lang)
    lines = text.splitlines()
    if isinstance(pipeline, TransformerTaggingTokenizer):
        # Segment all non-empty lines of the document in one batch
        non_empty_lines = [line for line in lines if line.strip()]
        spans_by_line = iter(segment_zh(pipeline, non_empty_lines))
        return "\n".join(
            " ".join(line[start:end] for start, end in next(spans_by_line))
            if line.strip()
            else ""
            for line in lines
        )
    tokenized_lines = []
    for line in lines:
        if not line.strip():
            tokenized_lines.append("")
            continue
        doc = pipeline(line)
        tokens = [w.text for s in doc.sentences for w in s.words]
        tokenized_lines.append(" ".join(tokens))
    return "\n".join(tokenized_lines)


def _get_doc_source_out(
    lang: str,
) -> str:
    if lang in {"en", "zh"}:
        return f"wmt-news-crawl-{lang}"
    elif lang == "eu":
        return "euscrawl"
    else:
        raise UnsupportedLanguage(lang)


def _make_corpus_eu(
    outfile_corpus: Path,
    corpus_size: int,
    verbose: bool,
) -> None:
    # EusCrawl is a single file with docs roughly uniform over years, so no
    # per-year quota needed
    pipeline = make_pipeline("eu")
    doc_source_out = _get_doc_source_out("eu")
    try:
        outfile_corpus.parent.mkdir(parents=True, exist_ok=True)
        with open(outfile_corpus, "w", encoding="utf-8") as f_out:
            total_n_words = 0
            with tqdm(
                desc="Collecting corpus",
                unit=" words",
                disable=not verbose,
            ) as pbar:
                for line in _get_line_iter_eu(verbose=verbose):
                    if total_n_words >= corpus_size:
                        break
                    if not line:
                        continue
                    doc_year, doc_month, doc_source_in = (
                        _get_year_month_source(line=line, lang="eu")
                    )
                    if (
                        doc_year not in ADMISSIBLE_YEARS["eu"]
                        or doc_month is None
                    ):
                        continue
                    # Skip non-news Basque documents
                    if doc_source_in in NON_NEWS_SOURCES_EU:
                        continue
                    doc_text = _get_doc_text(line=line, lang="eu")
                    if doc_text is None:
                        continue
                    # Segment into words to match the probe data
                    doc_text = _process_doc_text(
                        lang="eu",
                        text=doc_text,
                        pipeline=pipeline,
                    )
                    # Remove empty lines
                    doc_text = "\n".join(
                        [
                            line
                            for line in doc_text.splitlines()
                            if line.strip()
                        ]
                    ).rstrip("\n")
                    doc_n_words = len(doc_text.split())
                    if doc_n_words == 0:
                        continue
                    data_to_write = {
                        "text": doc_text,
                        "n_words": doc_n_words,
                        "language": "eu",
                        "source": doc_source_out,
                        "year": doc_year,
                        "month": doc_month,
                    }
                    total_n_words += doc_n_words
                    f_out.write(
                        json.dumps(data_to_write, ensure_ascii=False) + "\n"
                    )
                    pbar.update(doc_n_words)
            if verbose:
                tqdm.write(f"Saved corpus to {outfile_corpus}")
            if total_n_words < corpus_size:
                warnings.warn(
                    (
                        f"Word count is {total_n_words}, which is less "
                        f"than {corpus_size}"
                    ),
                    category=UserWarning,
                )
    except BaseException:
        outfile_corpus.unlink(missing_ok=True)
        raise
    return


def make_corpus(
    lang: str,
    corpus_size: int,
    overwrite: bool,
    verbose: bool,
) -> None:
    outfile_corpus = Path(
        f"{CORPUS_OUT_DIR}/{lang}/corpus_{lang}_{corpus_size:_}.jsonl"
    )
    if outfile_corpus.exists() and not overwrite:
        if verbose:
            tqdm.write(
                f"Found corpus file at {outfile_corpus}; not overwriting"
            )
        return
    if lang in {"en", "zh"}:
        years = ADMISSIBLE_YEARS[lang]
        corpus_size_per_year = corpus_size // len(years)
        pipeline = make_pipeline(lang)
        doc_source_out = _get_doc_source_out(lang)
        try:
            outfile_corpus.parent.mkdir(parents=True, exist_ok=True)
            with open(outfile_corpus, "w", encoding="utf-8") as f_out:
                word_counts_by_year: dict[str, int] = dict.fromkeys(years, 0)
                # Quotas can grow when an earlier year's quota is left unmet
                year_quotas: dict[str, int] = dict.fromkeys(
                    years, corpus_size_per_year
                )
                year_is_complete: dict[str, bool] = dict.fromkeys(years, False)
                n_completed_years = 0
                n_total_years = len(years)
                all_done = False
                with tqdm(
                    desc="Collecting corpus",
                    unit=" words",
                    disable=not verbose,
                ) as pbar:
                    for year_key, line_iter in _iter_lines_by_year(
                        lang=lang, verbose=verbose
                    ):
                        if all_done:
                            break
                        for line in line_iter:
                            # Early stopping if all years have enough words
                            if n_completed_years == n_total_years:
                                all_done = True
                                break
                            # Abandon a year's remaining lines once satisfied
                            if (
                                year_key is not None
                                and year_is_complete[year_key]
                            ):
                                break
                            if not line:
                                continue
                            # Parse of year/month, without decoding text
                            doc_year, doc_month, _ = _get_year_month_source(
                                line=line,
                                lang=lang,
                            )
                            # Skip doc if year/month non-admissible or invalid
                            if (
                                doc_year not in ADMISSIBLE_YEARS[lang]
                                or doc_month is None
                            ):
                                continue
                            # Skip line if year total already achieved
                            if (
                                word_counts_by_year[doc_year]
                                >= year_quotas[doc_year]
                            ):
                                continue
                            # Decode the text
                            doc_text = _get_doc_text(line=line, lang=lang)
                            if doc_text is None:
                                continue
                            # Skip non-British and non-American English docs
                            if lang == "en" and abclf.get_variant(
                                doc_text
                            ) not in {"A", "B"}:
                                continue
                            # Skip non-simplified Chinese documents
                            if (
                                lang == "zh"
                                and not hanzidentifier.is_simplified(doc_text)
                            ):
                                continue
                            # Segment into words to match the probe data
                            doc_text = _process_doc_text(
                                lang=lang,
                                text=doc_text,
                                pipeline=pipeline,
                            )
                            # Remove empty lines
                            doc_text = "\n".join(
                                [
                                    line
                                    for line in doc_text.splitlines()
                                    if line.strip()
                                ]
                            ).rstrip("\n")
                            doc_n_words = len(doc_text.split())
                            if doc_n_words == 0:
                                continue
                            data_to_write = {
                                "text": doc_text,
                                "n_words": doc_n_words,
                                "language": lang,
                                "source": doc_source_out,
                                "year": doc_year,
                                "month": doc_month,
                            }
                            word_counts_by_year[doc_year] += doc_n_words
                            if (
                                not year_is_complete[doc_year]
                                and word_counts_by_year[doc_year]
                                >= year_quotas[doc_year]
                            ):
                                year_is_complete[doc_year] = True
                                n_completed_years += 1
                            f_out.write(
                                json.dumps(
                                    data_to_write,
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                            pbar.update(doc_n_words)
                        line_iter.close()
                        if year_key is not None and not all_done:
                            # Carry over any unmet quota to the next year
                            deficit = (
                                year_quotas[year_key]
                                - word_counts_by_year[year_key]
                            )
                            if deficit > 0:
                                year_index = years.index(year_key)
                                if year_index + 1 < len(years):
                                    next_year = years[year_index + 1]
                                    year_quotas[next_year] += deficit
                            if verbose:
                                reason = (
                                    "reached word quota"
                                    if year_is_complete[year_key]
                                    else "exhausted before reaching word quota"
                                )
                                tqdm.write(
                                    f"Year {year_key} {reason} "
                                    f"({word_counts_by_year[year_key]}/"
                                    f"{year_quotas[year_key]} words); "
                                    "moving to next year"
                                )
                if verbose:
                    tqdm.write(f"Saved corpus to {outfile_corpus}")
                for year in years:
                    if (word_count := word_counts_by_year[year]) < year_quotas[
                        year
                    ]:
                        warnings.warn(
                            (
                                f"Word count for {year} is {word_count}, "
                                f"which is less than {year_quotas[year]}"
                            ),
                            category=UserWarning,
                        )
        except BaseException:
            outfile_corpus.unlink(missing_ok=True)
            raise
        return
    elif lang == "eu":
        _make_corpus_eu(
            outfile_corpus=outfile_corpus,
            corpus_size=corpus_size,
            verbose=verbose,
        )
        return
    else:
        raise UnsupportedLanguage(lang)


def make_stats_file(
    lang: str,
    corpus_size: int,
    overwrite: bool,
    verbose: bool,
) -> None:
    outfile_stats = Path(
        f"{CORPUS_OUT_DIR}/{lang}/corpus_{lang}_{corpus_size:_}_stats.json"
    )
    if outfile_stats.exists() and not overwrite:
        if verbose:
            tqdm.write(
                f"Found line length stats at {outfile_stats}; not overwriting"
            )
        return
    try:
        corpus_path = Path(
            f"{CORPUS_OUT_DIR}/{lang}/corpus_{lang}_{corpus_size:_}.jsonl"
        )
        if not corpus_path.exists():
            raise FileNotFoundError(
                f"Corpus file {corpus_path} not found; make sure to run "
                "`make_corpus` first"
            )
        with open(corpus_path, encoding="utf-8") as f_in:
            n_words_by_docs: list[int] = []
            n_docs = 0
            n_words = 0
            for line in f_in:
                doc = json.loads(line)
                doc_n_words = int(doc["n_words"])
                n_words_by_docs.append(doc_n_words)
                n_docs += 1
                n_words += doc_n_words
        if not n_words_by_docs:
            raise ValueError(f"Corpus file {corpus_path} is empty")
        stats = {
            "n_docs": n_docs,
            "n_words": n_words,
            "n_words_by_docs": {
                "mean": float(np.around(np.mean(n_words_by_docs), 4)),
                "std": float(np.around(np.std(n_words_by_docs), 4)),
                "min": int(np.min(n_words_by_docs)),
                "q1": int(np.percentile(n_words_by_docs, 25)),
                "median": int(np.percentile(n_words_by_docs, 50)),
                "q3": int(np.percentile(n_words_by_docs, 75)),
                "max": int(np.max(n_words_by_docs)),
            },
        }
        outfile_stats.parent.mkdir(parents=True, exist_ok=True)
        with open(outfile_stats, "w", encoding="utf-8") as f_out:
            json.dump(stats, f_out, indent=2)
    except BaseException:
        outfile_stats.unlink(missing_ok=True)
        raise
    if verbose:
        tqdm.write(f"Saved line length stats to {outfile_stats}")
    return

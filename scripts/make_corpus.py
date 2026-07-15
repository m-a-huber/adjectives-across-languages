import argparse
import base64
import gzip
import json
from pathlib import Path
from string import Template

import hanzidentifier
import numpy as np
import requests
from tqdm import tqdm

from utils.corpus_creation_en import (
    process_doc_text_en,
)
from utils.corpus_creation_zh import (
    process_doc_text_zh,
)

ADMISSIBLE_LANGS = ["en", "zh"]  # FIXME: add "eu"


URL_TEMPLATES = {
    "en": Template(
        "https://data.statmt.org/news-crawl/doc/en/news-docs.$year.en.filtered.gz"
    ),
    "zh": Template(
        "https://data.statmt.org/news-crawl/doc/zh/news-docs.$year.zh.filtered.gz"
    ),
}

NEWS_CRAWL_YEARS = {
    "en": set(range(2007, 2026)),
    "zh": set(range(2008, 2026))
    - {
        2009,
        2010,
    },
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lang",
        type=str,
        choices=ADMISSIBLE_LANGS,
    )
    parser.add_argument(
        "--corpus-size",
        type=int,
        default=100_000_000,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    return parser.parse_args()


# TODO: make this create a JSONL-corpus with one doc per line, stratifies
# across years
def make_corpus(
    lang: str,
    corpus_size: int,
    batch_size: int,
    overwrite: bool,
    verbose: bool,
    seed: int = 42,
) -> None:
    if lang not in ADMISSIBLE_LANGS:
        raise ValueError(
            f"Language must be one of {ADMISSIBLE_LANGS}, got {lang} instead"
        )
    outfile_corpus = Path(
        f"data/{lang}/corpus_{lang}_{corpus_size:_}_seed_{seed}.jsonl"
    )
    if outfile_corpus.exists() and not overwrite:
        if verbose:
            print(f"Found corpus file at {outfile_corpus}; not overwriting")
        return
    rng = np.random.default_rng(seed)
    if lang in {"en", "zh"}:
        try:
            word_count_total = 0
            with open(outfile_corpus, "w", encoding="utf-8") as f_out:
                for year in sorted(list(NEWS_CRAWL_YEARS[lang])):
                    if word_count_total >= corpus_size:
                        break
                    archive_file = Path(
                        f"data/{lang}/aux_files/news-docs.{year}.{lang}.filtered.gz"
                    )
                    try:
                        if not archive_file.exists():
                            url = URL_TEMPLATES[lang].substitute(year=year)
                            with requests.get(url, stream=True) as r:
                                r.raise_for_status()
                                total = int(r.headers.get("Content-Length", 0))
                                archive_file.parent.mkdir(
                                    parents=True, exist_ok=True
                                )
                                with (
                                    open(archive_file, "wb") as f_archive,
                                    tqdm(
                                        total=total,
                                        unit="B",
                                        unit_scale=True,
                                        unit_divisor=1024,
                                        desc=f"Downloading {Path(url).name}",
                                    ) as pbar,
                                ):
                                    for chunk in r.iter_content(
                                        chunk_size=1024 * 1024
                                    ):
                                        if chunk:
                                            f_archive.write(chunk)
                                            pbar.update(len(chunk))
                    except BaseException:
                        archive_file.unlink(missing_ok=True)
                        raise
                    with gzip.open(
                        archive_file,
                        "rt",
                        encoding="utf-8",
                    ) as f_in:
                        lines = f_in.readlines()
                        rng.shuffle(lines)
                        for line in tqdm(
                            lines, desc=f"Processing year {year}"
                        ):
                            if word_count_total >= corpus_size:
                                break
                            # extract document text
                            cols = line.rstrip("\n").split("\t")
                            doc_text = base64.b64decode(cols[2]).decode(
                                "utf-8",
                                errors="strict",
                            )
                            # segment into words to match UD segmentation
                            if lang == "en":
                                doc_text = process_doc_text_en(doc_text)
                            elif lang == "zh":
                                # skip if text is not simplified Chinese
                                if not hanzidentifier.is_simplified(doc_text):
                                    continue
                                doc_text = process_doc_text_zh(
                                    doc_text, batch_size=batch_size
                                )
                            # remove empty lines
                            doc_text = "\n".join(
                                [
                                    line
                                    for line in doc_text.split("\n")
                                    if line.strip()
                                ]
                            ).rstrip("\n")
                            n_words = sum(
                                len(line.split())
                                for line in doc_text.splitlines()
                            )
                            data_to_write = {
                                "text": doc_text,
                                "n_words": len(doc_text.split()),
                                "language": lang,
                                "source": f"wmt-news-crawl-{lang}",
                                "year": year,
                            }
                            f_out.write(
                                json.dumps(
                                    data_to_write,
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                            word_count_total += n_words
        except BaseException:
            outfile_corpus.unlink(missing_ok=True)
            raise
        if verbose:
            print(f"Saved corpus to {outfile_corpus}")
    return


def make_stats_file(
    lang: str,
    corpus_size: int,
    overwrite: bool,
    verbose: bool,
    seed: int,
) -> None:
    # TODO: check that this still counts lines properly, i.e. according to the
    # document structure
    if lang not in ADMISSIBLE_LANGS:
        raise ValueError(
            f"Language must be one of {ADMISSIBLE_LANGS}, got {lang} instead"
        )
    outfile_stats = Path(
        f"data/{lang}/corpus_{lang}_{corpus_size:_}_seed_{seed}_stats.json"
    )
    if outfile_stats.exists() and not overwrite:
        if verbose:
            print(
                f"Found line length stats at {outfile_stats}; not overwriting"
            )
        return
    if lang in {"en", "zh"}:
        try:
            corpus_path = Path(
                f"data/{lang}/corpus_{lang}_{corpus_size:_}_seed_{seed}.jsonl"
            )
            if not corpus_path.exists():
                raise FileNotFoundError(
                    f"Corpus file {corpus_path} not found; make sure to run "
                    "`make_corpus` first"
                )
            with open(corpus_path, "r", encoding="utf-8") as f_in:
                docs = f_in.read().splitlines()
            n_words_by_docs = [json.loads(doc)["n_words"] for doc in docs]
            data = {
                "n_docs": len(docs),
                "n_words": sum(n_words_by_docs),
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
            with open(outfile_stats, "w", encoding="utf-8") as f_out:
                json.dump(data, f_out, indent=2)
        except BaseException:
            outfile_stats.unlink(missing_ok=True)
            raise
        if verbose:
            print(f"Saved line length stats to {outfile_stats}")
        return


def main(args):
    make_corpus(
        lang=args.lang,
        corpus_size=args.corpus_size,
        batch_size=args.batch_size,
        overwrite=args.overwrite,
        verbose=args.verbose,
        seed=args.seed,
    )
    make_stats_file(
        lang=args.lang,
        corpus_size=args.corpus_size,
        overwrite=args.overwrite,
        verbose=args.verbose,
        seed=args.seed,
    )


if __name__ == "__main__":
    args = parse_args()
    main(args)

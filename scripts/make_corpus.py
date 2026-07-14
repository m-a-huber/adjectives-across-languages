import argparse
import base64
import gzip
import json
from pathlib import Path
from string import Template

import ftfy
import numpy as np
import requests
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lang",
        type=str,
        choices=["en"],  # FIXME: add "zh" and "eu"
    )
    parser.add_argument(
        "--corpus-size",
        type=int,
        default=100_000_000,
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


URL_TEMPLATES = {
    "en": Template(
        "https://data.statmt.org/news-crawl/doc/en/news-docs.$year.en.filtered.gz"
    ),
}


# TODO: make this create a JSONL-corpus with one doc per line, stratifies
# across years
def make_corpus(
    lang: str,
    corpus_size: int,
    overwrite: bool,
    verbose: bool,
    seed: int = 42,
) -> None:
    outfile_corpus = Path(
        f"data/{lang}/corpus_{lang}_{corpus_size:_}_seed_{seed}.jsonl"
    )
    if outfile_corpus.exists() and not overwrite:
        if verbose:
            print(f"Found corpus file at {outfile_corpus}; not overwriting")
        return
    rng = np.random.default_rng(seed)
    if lang == "en":
        try:
            word_count_total = 0
            with open(outfile_corpus, "w", encoding="utf-8") as f_out:
                for year in range(2007, 2026):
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
                            cols = line.rstrip("\n").split("\t")
                            doc_text = base64.b64decode(cols[1]).decode(
                                "utf-8",
                                errors="strict",
                            )
                            doc_text = ftfy.fix_text(doc_text).rstrip("\n")
                            n_words_by_line = [
                                len(line.split())
                                for line in doc_text.splitlines()
                            ]
                            n_words = sum(n_words_by_line)
                            data_to_write = {
                                "text": doc_text,
                                "n_lines": len(n_words_by_line),
                                "n_words": n_words,
                                "n_words_by_line": n_words_by_line,
                                "language": lang,
                                "source": "wmt-news-crawl",
                                "year": year,
                            }
                            f_out.write(json.dumps(data_to_write) + "\n")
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
    outfile_stats = Path(
        f"data/{lang}/corpus_{lang}_{corpus_size:_}_seed_{seed}_stats.json"
    )
    if outfile_stats.exists() and not overwrite:
        if verbose:
            print(
                f"Found line length stats at {outfile_stats}; not overwriting"
            )
        return
    if lang == "en":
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
            n_words_by_lines_by_docs = [
                json.loads(doc)["n_words_by_line"] for doc in docs
            ]
            n_lines_by_docs, n_words_by_docs, n_words_by_lines = [], [], []
            for n_words_by_lines_doc in n_words_by_lines_by_docs:
                n_lines_by_docs.append(len(n_words_by_lines_doc))
                n_words_by_docs.append(sum(n_words_by_lines_doc))
                n_words_by_lines.extend(n_words_by_lines_doc)
            data = {
                "n_docs": len(docs),
                "n_lines": sum(n_lines_by_docs),
                "n_words": sum(n_words_by_docs),
                "n_lines_by_docs": {
                    "mean": float(np.around(np.mean(n_lines_by_docs), 4)),
                    "std": float(np.around(np.std(n_lines_by_docs), 4)),
                    "min": int(np.min(n_lines_by_docs)),
                    "q1": int(np.percentile(n_lines_by_docs, 25)),
                    "median": int(np.percentile(n_lines_by_docs, 50)),
                    "q3": int(np.percentile(n_lines_by_docs, 75)),
                    "max": int(np.max(n_lines_by_docs)),
                },
                "n_words_by_docs": {
                    "mean": float(np.around(np.mean(n_words_by_docs), 4)),
                    "std": float(np.around(np.std(n_words_by_docs), 4)),
                    "min": int(np.min(n_words_by_docs)),
                    "q1": int(np.percentile(n_words_by_docs, 25)),
                    "median": int(np.percentile(n_words_by_docs, 50)),
                    "q3": int(np.percentile(n_words_by_docs, 75)),
                    "max": int(np.max(n_words_by_docs)),
                },
                "n_words_by_lines": {
                    "mean": float(np.around(np.mean(n_words_by_lines), 4)),
                    "std": float(np.around(np.std(n_words_by_lines), 4)),
                    "min": int(np.min(n_words_by_lines)),
                    "q1": int(np.percentile(n_words_by_lines, 25)),
                    "median": int(np.percentile(n_words_by_lines, 50)),
                    "q3": int(np.percentile(n_words_by_lines, 75)),
                    "max": int(np.max(n_words_by_lines)),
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

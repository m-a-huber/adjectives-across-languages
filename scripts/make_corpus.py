import argparse
import base64
import gzip
from pathlib import Path
from string import Template

import ftfy
import polars as pl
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
    return parser.parse_args()


URL_TEMPLATE = Template(
    "https://data.statmt.org/news-crawl/doc/$lang/news-docs.$year.$lang.filtered.gz"
)


def make_corpus(
    lang: str,
    corpus_size: int,
    overwrite: bool,
    verbose: bool,
) -> None:
    outfile_corpus = Path(f"data/{lang}/corpus_{lang}_{corpus_size:_}.txt")
    if outfile_corpus.exists() and not overwrite:
        if verbose:
            print(f"Found corpus file at {outfile_corpus}; not overwriting")
        return
    if lang == "en":
        word_count_total = 0
        try:
            with open(outfile_corpus, "w", encoding="utf-8") as f_out:
                for year in range(2007, 2026):
                    if word_count_total >= corpus_size:
                        break
                    archive = Path(
                        f"data/{lang}/aux_files/news-docs.{year}.{lang}.filtered.gz"
                    )
                    try:
                        if not archive.exists():
                            url = URL_TEMPLATE.substitute(lang=lang, year=year)
                            with requests.get(url, stream=True) as r:
                                r.raise_for_status()
                                total = int(r.headers.get("Content-Length", 0))
                                with (
                                    open(archive, "wb") as f_aux,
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
                                            f_aux.write(chunk)
                                            pbar.update(len(chunk))
                    except BaseException:
                        archive.unlink(missing_ok=True)
                        raise
                    with gzip.open(
                        archive,
                        "rt",
                        encoding="utf-8",
                    ) as f_in:
                        for line in tqdm(f_in, desc=f"Processing year {year}"):
                            if word_count_total >= corpus_size:
                                break
                            cols = line.rstrip("\n").split("\t")
                            text_to_write = base64.b64decode(cols[1]).decode(
                                "utf-8",
                                errors="strict",
                            )
                            text_to_write = ftfy.fix_text(text_to_write)
                            text_to_write = text_to_write.rstrip("\n") + "\n"
                            f_out.write(text_to_write)
                            word_count_current = sum(
                                len(line.split())
                                for line in text_to_write.splitlines()
                            )
                            word_count_total += word_count_current
        except BaseException:
            outfile_corpus.unlink(missing_ok=True)
            raise
        if verbose:
            print(f"Saved corpus to {outfile_corpus}")
        return


def make_stats(
    lang: str,
    corpus_size: int,
    overwrite: bool,
    verbose: bool,
) -> None:
    outfile_stats = Path(
        f"data/{lang}/corpus_{lang}_{corpus_size:_}_stats.csv"
    )
    if outfile_stats.exists() and not overwrite:
        if verbose:
            print(
                f"Found line length stats at {outfile_stats}; not overwriting"
            )
        return
    if lang == "en":
        corpus_path = Path(f"data/{lang}/corpus_{lang}_{corpus_size:_}.txt")
        if not corpus_path.exists():
            raise FileNotFoundError(
                f"Corpus file {corpus_path} not found; make sure to run "
                "`make_corpus` first"
            )
        with open(corpus_path, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
        s = pl.Series(
            "line_lengths",
            [len(line.split()) for line in lines],
        )
        stats = s.describe()
        sum_df = pl.DataFrame(
            {
                "statistic": ["sum"],
                "value": [float(s.sum())],
            }
        )
        stats = stats.vstack(sum_df)
        stats.write_csv(outfile_stats)
        if verbose:
            print(f"Saved line length stats to {outfile_stats}")
        return


def main(args):
    make_corpus(**vars(args))
    make_stats(**vars(args))


if __name__ == "__main__":
    args = parse_args()
    main(args)

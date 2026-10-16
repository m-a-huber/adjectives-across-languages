from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

from config import EVAL_DATA_DIR

CTB_DIR = Path(f"{EVAL_DATA_DIR}/zh/ctb_9.0")
CTB_POSTAGGED_DIR = CTB_DIR / "data" / "postagged"

# newswire, magazine, broadcast news
CTB_NEWS_GENRES = ("nw", "mz", "bn")


@dataclass
class CTBSentence:
    sentence_id: str
    genre: str
    gold_words: list[str]
    gold_tags: list[str]


def _parse_tagged_line(
    line: str,
    pos_path: Path,
) -> list[tuple[str, str]]:
    word_tag_pairs = []
    for item in line.split():
        if "_" not in item:
            raise ValueError(f"Untagged item {item!r} in {pos_path}")
        word, tag = item.rsplit("_", 1)
        if not word:
            raise ValueError(f"Empty word in item {item!r} in {pos_path}")
        word_tag_pairs.append((word, tag))
    return word_tag_pairs


def _read_pos_file(
    pos_path: Path,
) -> list[list[tuple[str, str]]]:
    # One sentence per non-markup line
    sentences: list[list[tuple[str, str]]] = []
    with open(pos_path, encoding="utf-8") as f_in:
        for line in f_in:
            row = line.strip()
            if not row or row.startswith("<"):
                continue
            sentences.append(_parse_tagged_line(row, pos_path))
    return sentences


def _get_genre(
    pos_path: Path,
) -> str:
    # File names are of the form chtb_<number>.<genre>.pos
    return pos_path.name.split(".")[1]


def load_ctb_news_sentences(
    verbose: bool,
) -> list[CTBSentence]:
    """Load the news portion of CTB 9.0 as gold-segmented, POS-tagged
    sentences.
    """
    if not CTB_POSTAGGED_DIR.exists():
        raise FileNotFoundError(
            f"CTB 9.0 POS-tagged data not found at {CTB_POSTAGGED_DIR}"
        )
    pos_paths = sorted(
        path
        for path in CTB_POSTAGGED_DIR.glob("chtb_*.pos")
        if _get_genre(path) in CTB_NEWS_GENRES
    )
    if not pos_paths:
        raise FileNotFoundError(
            f"No CTB news files ({', '.join(CTB_NEWS_GENRES)}) found in "
            f"{CTB_POSTAGGED_DIR}"
        )
    sentences: list[CTBSentence] = []
    for pos_path in tqdm(
        pos_paths,
        desc="Reading CTB files",
        disable=not verbose,
    ):
        file_id = pos_path.name.removesuffix(".pos")
        for i, word_tag_pairs in enumerate(_read_pos_file(pos_path)):
            sentences.append(
                CTBSentence(
                    sentence_id=f"{file_id}#{i}",
                    genre=_get_genre(pos_path),
                    gold_words=[word for word, _ in word_tag_pairs],
                    gold_tags=[tag for _, tag in word_tag_pairs],
                )
            )
    return sentences

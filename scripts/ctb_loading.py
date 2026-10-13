import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import stanza
from tqdm import tqdm

from config import DATA_DIR
from scripts.corpus_creation import make_pipeline

CTB_DIR = Path(f"{DATA_DIR}/zh/ctb_9.0")
CTB_POSTAGGED_DIR = CTB_DIR / "data" / "postagged"

# newswire, magazine, broadcast news
CTB_NEWS_GENRES = ("nw", "mz", "bn")

RESEGMENTATION_BATCH_SIZE = 1_000


@dataclass
class CTBSentence:
    sentence_id: str
    genre: str
    # raw sentence text, reconstructed from the gold words
    text: str
    gold_words: list[str]
    gold_tags: list[str]
    # (start, end) character offsets into `text`
    gold_spans: list[tuple[int, int]]
    # (start, end) character offsets into `text` of the tokens produced by
    # the training segmenter
    segmented_spans: list[tuple[int, int]]

    @property
    def segmented_tokens(self) -> list[str]:
        return [self.text[start:end] for start, end in self.segmented_spans]

    @property
    def span_matched_tags(self) -> list[str | None]:
        """Gold tag of each re-segmented token whose character span exactly
        matches a gold word, else None.
        """
        tag_by_span = dict(zip(self.gold_spans, self.gold_tags))
        return [tag_by_span.get(span) for span in self.segmented_spans]


def _is_alnum_non_cjk(
    char: str,
) -> bool:
    # NFKC maps full-width Latin letters and digits to their ASCII forms
    return unicodedata.normalize("NFKC", char).isascii() and char.isalnum()


def _reconstruct_text(
    gold_words: list[str],
) -> tuple[str, list[tuple[int, int]]]:
    # Chinese text has no inter-word whitespace, so gold words are
    # concatenated; a space is kept only between adjacent Latin/digit words
    # (e.g. "ISO 9000"), which would otherwise be merged into one string
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    offset = 0
    for i, word in enumerate(gold_words):
        if (
            i > 0
            and _is_alnum_non_cjk(gold_words[i - 1][-1])
            and _is_alnum_non_cjk(word[0])
        ):
            parts.append(" ")
            offset += 1
        parts.append(word)
        spans.append((offset, offset + len(word)))
        offset += len(word)
    return "".join(parts), spans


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
    # One sentence per non-markup line; this also holds for the few <S>
    # blocks spanning two lines (two-part headlines), which are bracketed as
    # two separate trees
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
    # file names are of the form chtb_<number>.<genre>.pos
    return pos_path.name.split(".")[1]


def load_ctb_news_sentences(
    verbose: bool,
) -> list[CTBSentence]:
    """Load the news portion of CTB 9.0 and re-segment each sentence with
    the training segmenter, so that span matching between the gold words and
    the re-segmented tokens is possible.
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
            gold_words = [word for word, _ in word_tag_pairs]
            text, gold_spans = _reconstruct_text(gold_words)
            sentences.append(
                CTBSentence(
                    sentence_id=f"{file_id}#{i}",
                    genre=_get_genre(pos_path),
                    text=text,
                    gold_words=gold_words,
                    gold_tags=[tag for _, tag in word_tag_pairs],
                    gold_spans=gold_spans,
                    segmented_spans=[],
                )
            )
    pipeline = make_pipeline("zh")
    with tqdm(
        total=len(sentences),
        desc="Re-segmenting CTB sentences",
        unit=" sentences",
        disable=not verbose,
    ) as pbar:
        for batch_start in range(
            0, len(sentences), RESEGMENTATION_BATCH_SIZE
        ):
            batch = sentences[
                batch_start : batch_start + RESEGMENTATION_BATCH_SIZE
            ]
            docs = pipeline(
                [stanza.Document([], text=sentence.text) for sentence in batch]
            )
            for sentence, doc in zip(batch, docs):
                sentence.segmented_spans = []
                # the Chinese pipeline has no MWT expansion, so tokens and
                # words (used in corpus creation) coincide
                for stanza_sentence in doc.sentences:
                    for token in stanza_sentence.tokens:
                        if (
                            sentence.text[token.start_char : token.end_char]
                            != token.text
                        ):
                            raise ValueError(
                                f"Segmenter offsets do not match token "
                                f"{token.text!r} in sentence "
                                f"{sentence.sentence_id}"
                            )
                        # Training text joins tokens with spaces and the
                        # tokenizer splits on whitespace, so a token
                        # containing whitespace (e.g. "D RAM") becomes
                        # several model tokens
                        sentence.segmented_spans.extend(
                            (
                                token.start_char + match.start(),
                                token.start_char + match.end(),
                            )
                            for match in re.finditer(r"\S+", token.text)
                        )
            pbar.update(len(batch))
    return sentences

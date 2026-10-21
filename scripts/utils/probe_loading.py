import subprocess
from dataclasses import dataclass
from pathlib import Path

import conllu
from tokenizers import Tokenizer
from tqdm import tqdm

from config import (
    BALANCED_BINS,
    EVAL_DATA_DIR,
    PROBE_SETS,
    TRACKED_CLASSES,
)
from scripts.corpus_creation.ctb_loading import (
    CTB_NEWS_GENRES,
    load_ctb_news_sentences,
)
from scripts.model_training.modernbert_training import MAX_LENGTH

UD_RELEASE = "r2.18"

TREEBANKS = {
    "en": "UD_English-EWT",
    "eu": "UD_Basque-BDT",
}


UD_SPLITS = ("train", "dev", "test")

UD_PATHS_BY_LANG: dict[str, dict[str, Path]] = {
    "en": {
        split: Path(
            f"{EVAL_DATA_DIR}/en/UD_English-EWT/en_ewt-ud-{split}.conllu"
        )
        for split in UD_SPLITS
    },
    "eu": {
        split: Path(
            f"{EVAL_DATA_DIR}/eu/UD_Basque-BDT/eu_bdt-ud-{split}.conllu"
        )
        for split in UD_SPLITS
    },
}

PROBE_DATA = {
    "en": "UD_English-EWT (all splits)",
    "eu": "UD_Basque-BDT (all splits)",
    "zh": "CTB 9.0 news (nw, mz, bn), gold segmentation",
}

# Admissible sentences have at least this many tokens...
MIN_SENTENCE_TOKENS = 5
# ...and at most this fraction of them mapped to UNK
MAX_UNK_FRACTION = 0.2


@dataclass
class ProbeSentence:
    # UD: "{split}:{sent_id}"; CTB: "{file id}#{line index}"
    sentence_id: str
    # Model input tokens, normalized and pre-tokenized as by the tokenizer
    forms: list[str]
    # Gold tag of each input token (UPOS for UD, CTB POS tag for CTB)
    tags: list[str | None]


def download_ud_treebank(
    treebank: str,
    destination: Path,
    release: str,
    verbose: bool,
) -> None:
    target = destination / treebank
    if verbose:
        tqdm.write(f"Downloading UD treebank {treebank} to {target}")
    destination.mkdir(parents=True, exist_ok=True)
    repo_url = f"https://github.com/UniversalDependencies/{treebank}.git"
    subprocess.run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "--branch",
            release,
            repo_url,
            str(target),
        ],
        check=True,
    )
    if verbose:
        tqdm.write(f"Finished downloading UD treebank {treebank} to {target}")
    return


def split_into_tokens(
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


def _to_single_token(
    word: str,
    backend: Tokenizer,
    source: str,
) -> str:
    word_tokens = split_into_tokens(text=word, backend=backend)
    if len(word_tokens) != 1:
        raise ValueError(
            f"Word {word!r} in {source} does not map to exactly one "
            f"tokenizer token: {word_tokens}"
        )
    return word_tokens[0]


def ensure_ud_treebank(
    lang: str,
    verbose: bool,
) -> None:
    ud_paths = UD_PATHS_BY_LANG[lang]
    treebank = TREEBANKS[lang]
    destination = Path(EVAL_DATA_DIR) / lang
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


def _load_ud_sentences(
    conllu_path: Path,
    split: str,
    backend: Tokenizer,
) -> list[ProbeSentence]:
    sentences: list[ProbeSentence] = []
    with open(conllu_path, encoding="utf-8") as f_in:
        for sentence in conllu.parse_incr(f_in):
            forms: list[str] = []
            tags: list[str | None] = []
            for token in sentence:
                # skip multiword-token ranges and empty nodes
                if not isinstance(token.get("id"), int):
                    continue
                form = token.get("form")
                if not isinstance(form, str):
                    raise ValueError(
                        f"Non-string FORM encountered in {conllu_path}"
                    )
                forms.append(
                    _to_single_token(
                        word=form,
                        backend=backend,
                        source=str(conllu_path),
                    )
                )
                tags.append(token.get("upos"))
            sentences.append(
                ProbeSentence(
                    sentence_id=f"{split}:{sentence.metadata['sent_id']}",
                    forms=forms,
                    tags=tags,
                )
            )
    return sentences


def _load_ud_sections(
    lang: str,
    backend: Tokenizer,
    verbose: bool,
) -> dict[str, list[ProbeSentence]]:
    ensure_ud_treebank(lang=lang, verbose=verbose)
    sentences_by_split: dict[str, list[ProbeSentence]] = {}
    for split, ud_path in UD_PATHS_BY_LANG[lang].items():
        if verbose:
            tqdm.write(f"Loading UD split '{split}' from {ud_path}")
        sentences_by_split[split] = _load_ud_sentences(
            conllu_path=ud_path,
            split=split,
            backend=backend,
        )
    return sentences_by_split


def _load_ctb_sections(
    backend: Tokenizer,
    verbose: bool,
) -> dict[str, list[ProbeSentence]]:
    sentences_by_genre: dict[str, list[ProbeSentence]] = {
        genre: [] for genre in CTB_NEWS_GENRES
    }
    for ctb_sentence in load_ctb_news_sentences(verbose=verbose):
        sentences_by_genre[ctb_sentence.genre].append(
            ProbeSentence(
                sentence_id=ctb_sentence.sentence_id,
                forms=[
                    _to_single_token(
                        word=word,
                        backend=backend,
                        source=ctb_sentence.sentence_id,
                    )
                    for word in ctb_sentence.gold_words
                ],
                tags=list(ctb_sentence.gold_tags),
            )
        )
    return sentences_by_genre


def load_probe_sections(
    lang: str,
    backend: Tokenizer,
    verbose: bool,
) -> dict[str, list[ProbeSentence]]:
    """Probe sentences of a language by section (UD split or CTB genre),
    with forms normalized and pre-tokenized by `backend`.
    """
    if lang == "zh":
        return _load_ctb_sections(backend=backend, verbose=verbose)
    else:
        return _load_ud_sections(lang=lang, backend=backend, verbose=verbose)


def is_admissible(
    sentence: ProbeSentence,
    train_vocab: set[str],
) -> bool:
    n_tokens = len(sentence.forms)
    n_unk = sum(form not in train_vocab for form in sentence.forms)
    return (
        MIN_SENTENCE_TOKENS <= n_tokens <= MAX_LENGTH - 2
        and n_unk <= MAX_UNK_FRACTION * n_tokens
    )


def tracked_tags(
    lang: str,
) -> set[str]:
    """All gold tags belonging to a tracked class of `lang`."""
    return {tag for tags in TRACKED_CLASSES[lang].values() for tag in tags}


def check_binning_config(
    lang: str,
) -> None:
    """Check that the balanced bins and probe sets of `lang` in `config.py`
    only refer to defined classes and bins.
    """
    classes = set(TRACKED_CLASSES[lang])
    bins = BALANCED_BINS[lang]
    for bin_name, components in bins.items():
        if bin_name in classes:
            raise ValueError(
                f"Balanced bin {bin_name!r} ({lang}) shadows a tracked class"
            )
        unknown = set(components) - classes
        if unknown:
            raise ValueError(
                f"Balanced bin {bin_name!r} ({lang}) refers to unknown "
                f"classes {sorted(unknown)}"
            )
    for probe_set, roles in PROBE_SETS[lang].items():
        if set(roles) != {"ADJ", "NOUN", "VERB"}:
            raise ValueError(
                f"Probe set {probe_set!r} ({lang}) must define exactly the "
                "roles ADJ, NOUN and VERB"
            )
        unknown = set(roles.values()) - classes - set(bins)
        if unknown:
            raise ValueError(
                f"Probe set {probe_set!r} ({lang}) refers to unknown classes "
                f"or bins {sorted(unknown)}"
            )

import json
from collections.abc import Generator
from pathlib import Path

from tokenizers import (
    Tokenizer,
    models,
    normalizers,
    pre_tokenizers,
    processors,
    trainers,
)
from tqdm import tqdm
from transformers import PreTrainedTokenizerFast

from config import CORPUS_OUT_DIR

UNK_TOKEN = "[UNK]"
SEP_TOKEN = "[SEP]"
CLS_TOKEN = "[CLS]"
PAD_TOKEN = "[PAD]"
MASK_TOKEN = "[MASK]"
SPECIAL_TOKENS = (UNK_TOKEN, SEP_TOKEN, CLS_TOKEN, PAD_TOKEN, MASK_TOKEN)

# Upper bound only; vocab size is effectively determined by min_frequency
MAX_VOCAB_SIZE = 10_000_000

# Quote and apostrophe variants, normalized to their ASCII counterparts
QUOTE_VARIANTS = {
    '"': "“”「」",
    "'": "‘’『』´",  # ruff: ignore[ambiguous-unicode-character-string]
}


def make_normalizer() -> normalizers.Normalizer:
    return normalizers.Sequence(
        [
            *(
                normalizers.Replace(variant, ascii_quote)
                for ascii_quote, variants in QUOTE_VARIANTS.items()
                for variant in variants
            ),
            normalizers.NFKC(),
            normalizers.BertNormalizer(
                clean_text=True,
                handle_chinese_chars=False,
                strip_accents=False,
                lowercase=True,
            ),
        ]  # ty: ignore[too-many-positional-arguments]
    )


def get_tokenizer_dir(
    lang: str,
    corpus_size: int,
    min_frequency: int,
) -> Path:
    return Path(
        f"{CORPUS_OUT_DIR}/{lang}/tokenizer_{lang}_{corpus_size:_}_"
        f"min_freq_{min_frequency}"
    )


def _iter_corpus_texts(
    corpus_path: Path,
) -> Generator[str, None, None]:
    with open(corpus_path, encoding="utf-8") as f_in:
        for line in f_in:
            yield json.loads(line)["text"]


def _train_tokenizer(
    corpus_path: Path,
    min_frequency: int,
    verbose: bool,
) -> PreTrainedTokenizerFast:
    tokenizer = Tokenizer(models.WordLevel(vocab=None, unk_token=UNK_TOKEN))
    tokenizer.normalizer = make_normalizer()  # ty: ignore[invalid-assignment]
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()  # ty: ignore[invalid-assignment]
    tokenizer.post_processor = processors.BertProcessing(  # ty: ignore[invalid-assignment]
        sep=(SEP_TOKEN, SPECIAL_TOKENS.index(SEP_TOKEN)),
        cls=(CLS_TOKEN, SPECIAL_TOKENS.index(CLS_TOKEN)),
    )
    trainer = trainers.WordLevelTrainer(
        vocab_size=MAX_VOCAB_SIZE,
        min_frequency=min_frequency,
        special_tokens=list(SPECIAL_TOKENS),
        show_progress=verbose,
    )
    tokenizer.train_from_iterator(
        _iter_corpus_texts(corpus_path),
        trainer=trainer,
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token=UNK_TOKEN,
        sep_token=SEP_TOKEN,
        cls_token=CLS_TOKEN,
        pad_token=PAD_TOKEN,
        mask_token=MASK_TOKEN,
    )


def get_tokenizer(
    lang: str,
    corpus_size: int,
    min_frequency: int,
    overwrite: bool,
    verbose: bool,
) -> PreTrainedTokenizerFast:
    """Load the word-level tokenizer for a training corpus, training and
    saving it first if necessary. The same tokenizer is meant to be used for
    coverage computation and for model training.
    """
    if min_frequency < 1:
        raise ValueError("min_frequency must be >= 1")
    tokenizer_dir = get_tokenizer_dir(
        lang=lang,
        corpus_size=corpus_size,
        min_frequency=min_frequency,
    )
    if tokenizer_dir.exists() and not overwrite:
        tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir)
        if verbose:
            tqdm.write(f"Found tokenizer at {tokenizer_dir}; not overwriting")
        return tokenizer
    corpus_path = Path(
        f"{CORPUS_OUT_DIR}/{lang}/corpus_{lang}_{corpus_size:_}.jsonl"
    )
    if not corpus_path.exists():
        raise FileNotFoundError(f"No training corpus found at {corpus_path}")
    if verbose:
        tqdm.write(f"Training tokenizer on {corpus_path}...")
    tokenizer = _train_tokenizer(
        corpus_path=corpus_path,
        min_frequency=min_frequency,
        verbose=verbose,
    )
    tokenizer.save_pretrained(tokenizer_dir)
    if verbose:
        tqdm.write(f"Saved tokenizer to {tokenizer_dir}")
    return tokenizer

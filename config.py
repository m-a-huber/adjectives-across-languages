DATA_DIR: str = "data"
# raw training corpora (news crawl, euscrawl) and probing treebanks (UD, CTB)
TRAIN_DATA_DIR: str = f"{DATA_DIR}/train"
EVAL_DATA_DIR: str = f"{DATA_DIR}/eval"
# training corpora, their tokenizers and coverage reports
CORPUS_OUT_DIR: str = "outfiles_corpus"
# trained models
MODEL_OUT_DIR: str = "outfiles_model"

CORPUS_SIZE: int = 50_000_000

# Minimum training-corpus frequency for a word to be in the vocabulary
MIN_FREQ: int = 15

# Master seeds, one per repetition (model training and analysis)
SEEDS: tuple[int, ...] = (42, 69, 420, 1337, 80085)

# Number of training epochs
NUM_EPOCHS: int = 15

# Robustness check on training length: for this seed, the models after these
# epochs are kept in addition to the final model
ROBUSTNESS_SEED: int = 42
ROBUSTNESS_EPOCHS: tuple[int, ...] = (5, 10)

ADMISSIBLE_LANGS: tuple[str, ...] = ("en", "zh", "eu")

ADMISSIBLE_YEARS: dict[str, tuple[str, ...]] = {
    "en": (
        "2018",
        "2019",
        "2020",
        "2021",
    ),
    "zh": (
        "2018",
        "2019",
        "2020",
        "2021",
    ),
    "eu": (
        "2018",
        "2019",
        "2020",
        "2021",
    ),
}

TRACKED_CLASSES: dict[str, dict[str, tuple[str, ...]]] = {
    "en": {"NOUN": ("NOUN",), "ADJ": ("ADJ",), "VERB": ("VERB",)},
    "eu": {"NOUN": ("NOUN",), "ADJ": ("ADJ",), "VERB": ("VERB",)},
    "zh": {
        "NOUN": ("NN", "NT"),
        "ADJ_JJ": ("JJ",),
        "ADJ_VA": ("VA",),
        "VERB": ("VV", "VE"),
    },
}

EXCLUDED_FORMS: dict[str, dict[str, tuple[str, ...]]] = {
    "en": {},
    "eu": {},
    "zh": {
        "VERB": (
            "能",
            "能够",
            "会",
            "可以",
            "可能",
            "要",
            "应",
            "应该",
            "应当",
            "该",
            "得",
            "必须",
            "须",
            "敢",
            "肯",
            "愿意",
        ),
    },
}

BALANCED_BINS: dict[str, dict[str, tuple[str, ...]]] = {
    "en": {},
    "eu": {},
    "zh": {"ADJ_JJ+VA": ("ADJ_JJ", "ADJ_VA")},
}

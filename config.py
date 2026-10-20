DATA_DIR: str = "data"
# raw training corpora (news crawl, euscrawl) and probing treebanks (UD, CTB)
TRAIN_DATA_DIR: str = f"{DATA_DIR}/train"
EVAL_DATA_DIR: str = f"{DATA_DIR}/eval"
# training corpora, their tokenizers and coverage reports
CORPUS_OUT_DIR: str = "outfiles_corpus"
# trained models
MODEL_OUT_DIR: str = "outfiles_model"
# extracted embeddings, metadata and centering statistics of the probe data
PROBING_OUT_DIR: str = "outfiles_probing"
# subsamples, separation metrics and figures
ANALYSIS_OUT_DIR: str = "outfiles_analysis"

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
    "en": {
        "ADJ": ("ADJ",),
        "NOUN": (
            "NOUN",
            "PROPN",
        ),
        "VERB": (
            "AUX",
            "VERB",
        ),
    },
    "eu": {
        "ADJ": ("ADJ",),
        "NOUN": (
            "NOUN",
            "PROPN",
        ),
        "VERB": (
            "AUX",
            "VERB",
        ),
    },
    "zh": {
        "ADJ_JJ": ("JJ",),
        "ADJ_VA": ("VA",),
        "NOUN": (
            "NN",
            "NR",
        ),
        "VERB": (
            "VC",
            "VE",
            "VV",
        ),
    },
}

BALANCED_BINS: dict[str, dict[str, tuple[str, ...]]] = {
    "en": {},
    "eu": {},
    "zh": {"ADJ_JJ+VA": ("ADJ_JJ", "ADJ_VA")},
}

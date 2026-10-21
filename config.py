DATA_DIR: str = "data"
# Raw training corpora (news crawl, euscrawl) and probing treebanks (UD, CTB)
TRAIN_DATA_DIR: str = f"{DATA_DIR}/train"
EVAL_DATA_DIR: str = f"{DATA_DIR}/eval"
# Training corpora, their tokenizers and coverage reports
CORPUS_OUT_DIR: str = "outfiles_corpus"
# Trained models
MODEL_OUT_DIR: str = "outfiles_model"
# Extracted embeddings, metadata and centering statistics of the probe data
PROBING_OUT_DIR: str = "outfiles_probing"
# Subsamples, separation metrics and figures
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

# Stratified subsampling: tokens per class (identical for all classes, probe
# sets and seeds), maximum occurrences per word type, subsamples per model
SUBSAMPLE_SIZE: int = 300
TYPE_CAP: int = 3
NUM_SUBSAMPLES: int = 20

ADMISSIBLE_LANGS: tuple[str, ...] = ("en", "eu", "zh")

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

# Probe sets per language: the class or balanced bin used as the adjective,
# noun and verb class. zh has one probe set per analysis of Chinese
# adjectives; all three share the same NOUN and VERB classes.
PROBE_SETS: dict[str, dict[str, dict[str, str]]] = {
    "en": {
        "en": {"ADJ": "ADJ", "NOUN": "NOUN", "VERB": "VERB"},
    },
    "eu": {
        "eu": {"ADJ": "ADJ", "NOUN": "NOUN", "VERB": "VERB"},
    },
    "zh": {
        "zh_JJ+VA": {"ADJ": "ADJ_JJ+VA", "NOUN": "NOUN", "VERB": "VERB"},
        "zh_JJ": {"ADJ": "ADJ_JJ", "NOUN": "NOUN", "VERB": "VERB"},
        "zh_VA": {"ADJ": "ADJ_VA", "NOUN": "NOUN", "VERB": "VERB"},
    },
}

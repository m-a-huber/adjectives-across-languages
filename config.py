# Directory containing corpus data
DATA_DIR: str = "data"

# Raw training corpora (news crawl, euscrawl) and probing treebanks (UD, CTB)
TRAIN_DATA_DIR: str = f"{DATA_DIR}/train"
EVAL_DATA_DIR: str = f"{DATA_DIR}/eval"

# Training corpora, their tokenizers and coverage reports
CORPUS_OUT_DIR: str = "outfiles_corpus"

# Trained modernBERT models
MODERNBERT_MODEL_OUT_DIR: str = "outfiles_model_modernbert"

# Extracted modernBERT embeddings and metadata
MODERNBERT_PROBING_OUT_DIR: str = "outfiles_probing_modernbert"

# Subsamples, separation metrics and figures of the modernBERT analysis
MODERNBERT_ANALYSIS_OUT_DIR: str = "outfiles_analysis_modernbert"

# Trained word2vec models
W2V_MODEL_OUT_DIR: str = "outfiles_model_word2vec"
# Extracted word2vec embeddings and metadata
W2V_PROBING_OUT_DIR: str = "outfiles_probing_word2vec"
# Subsamples, separation metrics and figures of the word2vec analysis
W2V_ANALYSIS_OUT_DIR: str = "outfiles_analysis_word2vec"

# Figures combining the results of both model families
COMBINED_FIGURE_OUT_DIR: str = "outfiles_figures_combined"

# The curves of one family, with a summary of the other one for reference
MODERNBERT_VS_W2V_DIR: str = (
    f"{COMBINED_FIGURE_OUT_DIR}/modernbert_vs_word2vec"
)
W2V_VS_MODERNBERT_DIR: str = (
    f"{COMBINED_FIGURE_OUT_DIR}/word2vec_vs_modernbert"
)
# kōan, which trains the CBOW word2vec models (built by
# third_party/build_koan.sh)
KOAN_BINARY: str = "third_party/koan/build/koan"

# Default size of training corpus
CORPUS_SIZE: int = 50_000_000

# Minimum training-corpus frequency for a word to be in the vocabulary
MIN_FREQ: int = 15

# Master seeds, one per repetition (model training and analysis)
SEEDS: tuple[int, ...] = (42, 69, 420, 1337, 80085)

# Number of modernBERT training epochs
MODERNBERT_NUM_EPOCHS: int = 15

# Robustness check on training length (modernBERT and word2vec): for this
# seed, the modernBERT models after these epochs are kept in addition to the
# final model
ROBUSTNESS_SEED: int = 42
MODERNBERT_ROBUSTNESS_EPOCHS: tuple[int, ...] = (5, 10)

# word2vec comparison: architectures and context-window sizes (one model per
# combination and seed) and training epochs. The robustness check uses
# ROBUSTNESS_SEED; unlike for modernBERT, its shorter models are separate
# runs (the learning rate decays over the total number of epochs)
W2V_ARCHITECTURES: tuple[str, ...] = ("sgns", "cbow")
W2V_WINDOWS: tuple[int, ...] = (2, 4, 8, 16)
W2V_NUM_EPOCHS: int = 15
W2V_ROBUSTNESS_EPOCHS: tuple[int, ...] = (5, 10)

# Stratified subsampling: tokens per class (identical for all classes, probe
# sets and seeds), maximum occurrences per word type, subsamples per model
SUBSAMPLE_SIZE: int = 300
TYPE_CAP: int = 3
NUM_SUBSAMPLES: int = 50

# Permutation tests against chance: number of permutations of the word
# types' class labels (the smallest attainable p-value is 1 / (B + 1)), and
# number of subsamples per seed on which each permutation is evaluated (the
# tested statistic is the summary value of the tables, restricted to the
# first this many of the NUM_SUBSAMPLES subsamples)
PERMUTATION_OUT_DIR: str = "outfiles_permutation_tests"
NUM_PERMUTATIONS: int = 99
PERMUTATION_NUM_SUBSAMPLES: int = 1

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

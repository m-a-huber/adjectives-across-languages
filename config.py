DATA_DIR: str = "data"
OUT_DIR: str = "outfiles"

CORPUS_SIZE: int = 50_000_000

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

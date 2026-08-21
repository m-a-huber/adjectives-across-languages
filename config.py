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

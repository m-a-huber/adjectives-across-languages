import stanza


def make_pipeline(
    lang: str,
) -> stanza.Pipeline:
    if lang == "en":
        return stanza.Pipeline(
            "en",
            package="ewt",
            processors="tokenize,mwt",
            tokenize_no_ssplit=True,
            verbose=False,
        )
    elif lang == "zh":
        return stanza.Pipeline(
            "zh-hans",
            package="gsdsimp",
            processors="tokenize",
            tokenize_no_ssplit=True,
            verbose=False,
        )
    elif lang == "eu":
        return stanza.Pipeline(
            "eu",
            package="bdt",
            processors="tokenize",
            tokenize_no_ssplit=True,
            verbose=False,
        )
    else:
        raise ValueError(f"Unsupported language: {lang}")

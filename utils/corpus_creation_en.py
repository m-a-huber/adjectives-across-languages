import warnings

warnings.simplefilter("ignore", category=FutureWarning)

import stanza  # ruff:ignore[module-import-not-at-top-of-file]

PIPELINE_EN = stanza.Pipeline(
    "en",
    package="ewt",
    processors="tokenize,mwt",
    tokenize_no_ssplit=True,
    verbose=False,
)


def process_doc_text_en(
    text,
):
    tokenized_lines = []
    for line in text.splitlines():
        if not line.strip():
            tokenized_lines.append("")
            continue
        doc = PIPELINE_EN(line)
        tokens = [w.text for s in doc.sentences for w in s.words]
        tokenized_lines.append(" ".join(tokens))
    return "\n".join(tokenized_lines)

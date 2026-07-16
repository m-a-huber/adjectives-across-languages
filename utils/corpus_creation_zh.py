import warnings

warnings.simplefilter("ignore", category=FutureWarning)

import stanza  # ruff:ignore[module-import-not-at-top-of-file]

PIPELINE_ZH = stanza.Pipeline(
    "zh-hans",
    package="gsdsimp",
    processors="tokenize",
    tokenize_no_ssplit=True,
    verbose=False,
)


def process_doc_text_zh(
    text,
):
    tokenized_lines = []
    for line in text.splitlines():
        if not line.strip():
            tokenized_lines.append("")
            continue
        doc = PIPELINE_ZH(line)
        tokens = [w.text for s in doc.sentences for w in s.words]
        tokenized_lines.append(" ".join(tokens))
    return "\n".join(tokenized_lines)

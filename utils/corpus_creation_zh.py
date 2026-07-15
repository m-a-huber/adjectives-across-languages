import warnings

warnings.simplefilter("ignore", category=FutureWarning)

import hanlp  # ruff:ignore[module-import-not-at-top-of-file]

SENTENCE_SPLITTER_ZH = hanlp.utils.rules.split_sentence  # ty:ignore[possibly-missing-submodule]
TOKENIZER_ZH = hanlp.load(
    hanlp.pretrained.tok.CTB9_TOK_ELECTRA_BASE,  # ty:ignore[possibly-missing-submodule]
    verbose=False,
)


def process_doc_text_zh(
    text,
    batch_size,
):
    lines = text.split("\n")
    # sentence-split every line keeping track of number of sentences
    sentences_per_line = []
    all_sentences = []
    for line in lines:
        if not line.strip():
            sentences_per_line.append(0)
            continue
        sents = [s for s in SENTENCE_SPLITTER_ZH(line) if s.strip()]
        if not sents:
            sents = [line]
        sentences_per_line.append(len(sents))
        all_sentences.extend(sents)
    # batch-tokenize all sentences
    all_tokens = []
    for i in range(0, len(all_sentences), batch_size):
        chunk = all_sentences[i : i + batch_size]
        all_tokens.extend(TOKENIZER_ZH(chunk))
    # regroup tokens back into their original lines.
    it = iter(all_tokens)
    output_lines = []
    for n_sents in sentences_per_line:
        if n_sents == 0:
            output_lines.append("")
            continue
        line_tokens = []
        for _ in range(n_sents):
            line_tokens.extend(next(it))
        output_lines.append(" ".join(line_tokens))
    return "\n".join(output_lines)

from scripts.constants import PIPELINE_ZH


def process_doc_text_zh(
    text: str,
) -> str:
    tokenized_lines = []
    for line in text.splitlines():
        if not line.strip():
            tokenized_lines.append("")
            continue
        doc = PIPELINE_ZH(line)
        tokens = [w.text for s in doc.sentences for w in s.words]
        tokenized_lines.append(" ".join(tokens))
    return "\n".join(tokenized_lines)

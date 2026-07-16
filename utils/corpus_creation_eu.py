import tarfile
import warnings
from pathlib import Path

warnings.simplefilter("ignore", category=FutureWarning)

import stanza  # ruff:ignore[module-import-not-at-top-of-file]

PIPELINE_EU = stanza.Pipeline(
    "eu",
    package="bdt",
    processors="tokenize",  # TODO: check if 'mwt' possible
    tokenize_no_ssplit=True,
    verbose=False,
)


NON_NEWS_SOURCES_EU = {
    "bilbo-hiria",
    "sarean",
    "wikipedia",
}


def process_doc_text_eu(
    text,
):
    tokenized_lines = []
    for line in text.splitlines():
        if not line.strip():
            tokenized_lines.append("")
            continue
        doc = PIPELINE_EU(line)
        tokens = [w.text for s in doc.sentences for w in s.words]
        tokenized_lines.append(" ".join(tokens))
    return "\n".join(tokenized_lines)


def extract_jsonl_from_tar_bz2(
    archive_file: Path,
    remove_archive: bool,
) -> Path:
    with tarfile.open(archive_file, "r:bz2") as tar:
        jsonl_members = [
            member
            for member in tar.getmembers()
            if member.isfile() and member.name.endswith(".jsonl")
        ]
        if not jsonl_members:
            raise FileNotFoundError(
                f"No .jsonl file found in archive {archive_file}"
            )
        if len(jsonl_members) > 1:
            raise ValueError(
                f"Expected one .jsonl in {archive_file}, found "
                f"{len(jsonl_members)}"
            )
        member = jsonl_members[0]
        tar.extract(member, path=archive_file.parent)
        jsonl_path = archive_file.parent / member.name
    if remove_archive:
        archive_file.unlink(missing_ok=True)
    return jsonl_path

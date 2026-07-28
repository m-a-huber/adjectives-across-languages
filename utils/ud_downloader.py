import subprocess
from pathlib import Path

from tqdm import tqdm

UD_RELEASE = "r2.18"

TREEBANKS = {
    "en": "UD_English-EWT",
    "zh": "UD_Chinese-GSDSimp",
    "eu": "UD_Basque-BDT",
}


def download_ud_treebank(
    treebank: str,
    destination: Path,
    release: str,
    verbose: bool,
) -> None:
    target = destination / treebank
    if verbose:
        tqdm.write(f"Downloading UD treebank {treebank} to {target}")
    destination.mkdir(parents=True, exist_ok=True)
    repo_url = f"https://github.com/UniversalDependencies/{treebank}.git"
    subprocess.run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "--branch",
            release,
            repo_url,
            str(target),
        ],
        check=True,
    )
    if verbose:
        tqdm.write(f"Finished downloading UD treebank {treebank} to {target}")
    return

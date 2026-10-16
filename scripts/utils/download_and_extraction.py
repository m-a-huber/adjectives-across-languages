import tarfile
from pathlib import Path

import requests
from tqdm import tqdm


def download_archive(
    url: str,
    archive_file: Path,
) -> None:
    try:
        with requests.get(
            url,
            stream=True,
        ) as response:
            response.raise_for_status()
            total = int(response.headers.get("Content-Length", 0))
            archive_file.parent.mkdir(parents=True, exist_ok=True)
            with (
                open(archive_file, "wb") as f_archive,
                tqdm(
                    total=total,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=f"Downloading {Path(url).name}",
                ) as pbar,
            ):
                for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                    if chunk:
                        f_archive.write(chunk)
                        pbar.update(len(chunk))
    except BaseException:
        archive_file.unlink(missing_ok=True)
        raise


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

"""Download the pinned Olist source files and verify their checksums."""

from __future__ import annotations

import hashlib
import logging
import time
import urllib.request
from pathlib import Path

from olist.ingestion.contracts import CONTRACTS, SourceContract

log = logging.getLogger(__name__)

_CHUNK = 1 << 20


class ChecksumMismatchError(RuntimeError):
    pass


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch(url: str, dest: Path, attempts: int = 4) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as out:
                while chunk := resp.read(_CHUNK):
                    out.write(chunk)
            tmp.replace(dest)  # atomic: never leaves a half-written file under the final name
            return
        except OSError as exc:
            if attempt == attempts:
                raise
            backoff = 2**attempt
            log.warning("download failed (%s), retry %d/%d in %ss", exc, attempt, attempts, backoff)
            time.sleep(backoff)


def download_one(contract: SourceContract, data_dir: Path, *, verify: bool = True) -> Path:
    dest = data_dir / contract.filename
    if dest.exists() and sha256_of(dest) == contract.sha256:
        log.info("%-45s already present, checksum OK", contract.filename)
        return dest

    log.info("%-45s downloading", contract.filename)
    _fetch(contract.url, dest)
    actual = sha256_of(dest)
    if verify and actual != contract.sha256:
        dest.unlink(missing_ok=True)
        raise ChecksumMismatchError(
            f"{contract.filename}: expected sha256 {contract.sha256}, got {actual}"
        )
    return dest


def download_all(data_dir: Path) -> list[Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    return [download_one(c, data_dir) for c in CONTRACTS]

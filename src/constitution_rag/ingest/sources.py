"""Registry of source documents and a verified downloader.

Each source is pinned by URL and SHA-256 so a build is reproducible and a silently
changed upstream file is detected instead of ingested.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import httpx


@dataclass(frozen=True)
class Source:
    """An official edition of the Constitution that can be ingested."""

    key: str
    title: str
    edition_date: str
    latest_amendment: int
    url: str
    sha256: str


PRIMARY = Source(
    key="ld-2026-09-10",
    title="The Constitution of India [As on 10th September, 2026] (Legislative Department, diglot pocket edition)",
    edition_date="2026-09-10",
    latest_amendment=106,
    url="https://www.legislative.gov.in/static/uploads/2025/07/95ef471035ee0b5e4e5b1cac3d3584c1.pdf",
    sha256="c2e0f5f7a670d362038190d6792a688a37c25b3918b62f924cb7fe7444ae2608",
)

SOURCES: dict[str, Source] = {PRIMARY.key: PRIMARY}


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(source: Source, dest_dir: Path) -> Path:
    """Download a source PDF into dest_dir (if missing) and verify its hash.

    Raises ValueError when the file on disk does not match the pinned hash, which
    means the upstream file changed and must be reviewed before re-pinning.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / f"{source.key}.pdf"
    if not path.exists():
        # The government site rejects requests without a browser-like user agent.
        headers = {"User-Agent": "Mozilla/5.0 (constitution-rag ingestion)"}
        with httpx.stream("GET", source.url, headers=headers, follow_redirects=True, timeout=120) as resp:
            resp.raise_for_status()
            tmp = path.with_suffix(".part")
            with tmp.open("wb") as fh:
                for chunk in resp.iter_bytes():
                    fh.write(chunk)
            tmp.rename(path)
    actual = sha256_file(path)
    if actual != source.sha256:
        raise ValueError(f"{path} sha256 {actual} does not match pinned {source.sha256}")
    return path

"""Pinned, resumable download of the granite model files only."""

from __future__ import annotations

import hashlib
import http.client
import os
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

from issuesense.embeddings.registry import MODEL_SPECS, ModelFile, ModelSpec, verify_model_files
from issuesense.errors import IssueSenseError

BASE_URL = "https://huggingface.co"
BLOCK_SIZE = 1024 * 1024
NETWORK_RETRY_LIMIT = 5
NETWORK_RETRY_DELAYS = (2.0, 5.0, 10.0, 20.0, 30.0)
# A connection can break before the answer or in the middle of a file.
NETWORK_ERRORS = (
    urllib.error.URLError,
    TimeoutError,
    ConnectionError,
    ssl.SSLError,
    http.client.HTTPException,
)


def file_url(spec: ModelSpec, item: ModelFile, *, base_url: str = BASE_URL) -> str:
    name = urllib.parse.quote(item.name, safe="/")
    return f"{base_url.rstrip('/')}/{spec.repository}/resolve/{spec.revision}/{name}"


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(BLOCK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def _human_size(value: int) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f} MB"
    return f"{value} bytes"


def _announced_length(response: Any) -> int | None:
    """Bytes the server promised for this answer, if it said so."""

    headers = getattr(response, "headers", None)
    value = headers.get("Content-Length") if headers is not None else None
    return int(value) if value is not None and str(value).isdigit() else None


def _download_file(
    url: str,
    destination: Path,
    item: ModelFile,
    *,
    output: TextIO,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> bool:
    """Return True if this call downloaded bytes (otherwise already present)."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        if destination.stat().st_size == item.size and _hash_file(destination) == item.sha256:
            print(f"already verified: {item.name}", file=output, flush=True)
            return False
        raise IssueSenseError(
            f"existing model file does not match the pinned size/SHA-256: {item.name}; "
            "delete this file and run the download again"
        )

    part = destination.with_name(destination.name + ".part")
    offset = part.stat().st_size if part.is_file() else 0
    if offset > item.size:
        part.unlink()
        offset = 0
    if offset == item.size:
        if _hash_file(part) == item.sha256:
            os.replace(part, destination)
            return True
        part.unlink()
        offset = 0

    headers = {"Range": f"bytes={offset}-"} if offset else {}
    request = urllib.request.Request(url, headers=headers)
    try:
        response = opener(request, timeout=120)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and part.is_file():
            part.unlink()
            offset = 0
        else:
            raise IssueSenseError(f"model download failed ({item.name}, HTTP {exc.code})") from exc
        response = opener(urllib.request.Request(url), timeout=120)
    with response:
        status = int(getattr(response, "status", 200))
        if offset and status == 206:
            mode = "ab"
        elif offset and status == 200:
            # The server ignored Range; restart this file rather than corrupt it.
            print(f"server ignored resume; restarting {item.name}", file=output, flush=True)
            offset = 0
            mode = "wb"
        elif status in (200, 206):
            mode = "wb"
        else:
            raise IssueSenseError(f"unexpected model download status ({status})")
        if offset:
            print(
                f"resuming {item.name} at {offset} of {item.size} bytes",
                file=output,
                flush=True,
            )
        else:
            print(f"downloading {item.name} ({item.size} bytes)", file=output, flush=True)
        received = 0
        with part.open(mode) as handle:
            while True:
                block = response.read(BLOCK_SIZE)
                if not block:
                    break
                handle.write(block)
                received += len(block)
                if output.isatty():
                    done = part.stat().st_size
                    print(
                        f"\r{item.name}: {done}/{item.size} bytes",
                        end="",
                        file=output,
                        flush=True,
                    )
        if output.isatty():
            print(file=output, flush=True)
        announced = _announced_length(response)
        if announced is not None and received < announced:
            # The rest is missing, not wrong: keep the part and continue it.
            raise ConnectionError("the connection ended before the end of the file")
    if part.stat().st_size != item.size:
        raise IssueSenseError(f"downloaded model file has the wrong size: {item.name}")
    if _hash_file(part) != item.sha256:
        part.unlink()
        raise IssueSenseError(f"downloaded model file SHA-256 mismatch: {item.name}")
    os.replace(part, destination)
    return True


def _write_checksums(models_dir: Path, spec: ModelSpec) -> None:
    path = models_dir / "SHA256SUMS"
    entries: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            digest, separator, name = line.strip().partition(" ")
            if separator and digest and name.strip():
                entries[name.strip()] = digest
    for item in spec.files:
        entries[f"{spec.folder}/{item.name}"] = item.sha256
    path.write_text(
        "".join(f"{digest}  {name}\n" for name, digest in sorted(entries.items())),
        encoding="utf-8",
    )


def download_model(
    *,
    models_dir: Path,
    yes: bool,
    output: TextIO = sys.stdout,
    input_fn: Callable[[str], str] = input,
    base_url: str = BASE_URL,
    opener: Callable[..., Any] = urllib.request.urlopen,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Show the pinned granite files, confirm, download and verify."""

    spec = MODEL_SPECS["granite"]
    total = sum(item.size for item in spec.files)
    print(f"Model: {spec.key}", file=output)
    print(
        f"Source: https://huggingface.co/{spec.repository} (revision {spec.revision})",
        file=output,
    )
    print(f"Size: {total} bytes ({_human_size(total)})", file=output)
    print(f"Licence: {spec.licence}", file=output)
    print(f"Files: {len(spec.files)} pinned files (granite only)", file=output)
    folder = models_dir / spec.folder

    existing_ok = False
    try:
        verify_model_files(models_dir, spec)
        existing_ok = True
    except IssueSenseError:
        pass

    if not yes and not existing_ok:
        try:
            answer = input_fn("Download these pinned granite files now? [y/N] ").strip().lower()
        except EOFError:
            print("error: nobody can answer here; add --yes to download", file=sys.stderr)
            return 1
        if answer not in {"y", "yes"}:
            print("Download cancelled.", file=output)
            return 0

    if existing_ok:
        print("granite is already present and verified.", file=output)
        return 0

    folder.mkdir(parents=True, exist_ok=True)
    try:
        for item in spec.files:
            for attempt in range(NETWORK_RETRY_LIMIT + 1):
                try:
                    _download_file(
                        file_url(spec, item, base_url=base_url),
                        folder / item.name,
                        item,
                        output=output,
                        opener=opener,
                    )
                    break
                except NETWORK_ERRORS as exc:
                    if attempt >= NETWORK_RETRY_LIMIT:
                        raise
                    delay = NETWORK_RETRY_DELAYS[attempt]
                    print(
                        f"network error for {item.name} ({type(exc).__name__}); "
                        f"retry {attempt + 1}/{NETWORK_RETRY_LIMIT} after {delay:g}s; "
                        "continuing the same file",
                        file=output,
                        flush=True,
                    )
                    sleep(delay)
        _write_checksums(models_dir, spec)
        verify_model_files(models_dir, spec)
    except IssueSenseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except NETWORK_ERRORS as exc:
        reason = getattr(exc, "reason", exc)
        print(
            f"error: model download failed (network error: {type(reason).__name__})",
            file=sys.stderr,
        )
        return 1
    print("granite download verified by size and SHA-256.", file=output)
    return 0


__all__ = ["BASE_URL", "download_model", "file_url"]

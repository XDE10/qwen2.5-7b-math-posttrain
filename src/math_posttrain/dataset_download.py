"""Bounded download of data files pinned by SHA-256."""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
import tempfile
import time
import urllib.request
from pathlib import Path

DOWNLOAD_CHUNK_BYTES = 1024 * 1024
DOWNLOAD_MAX_BYTES = 512 * 1024 * 1024
DOWNLOAD_DEADLINE_SECONDS = 300


def _download_to_file(
    url: str, source: str, expected_sha256: str, max_bytes: int, timeout: float,
    body_path: Path, error_path: Path,
) -> None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response, body_path.open('wb') as body:
            read_chunk = getattr(response, 'read1', None) or response.read
            digest = hashlib.sha256()
            received = 0
            while chunk := read_chunk(min(DOWNLOAD_CHUNK_BYTES, max_bytes - received + 1)):
                received += len(chunk)
                if received > max_bytes:
                    raise RuntimeError(f'download exceeds {max_bytes} byte limit')
                digest.update(chunk)
                body.write(chunk)

        actual_digest = digest.hexdigest()
        if actual_digest != expected_sha256:
            raise RuntimeError(f'sha256 {actual_digest} != pinned {expected_sha256}')
    except (OSError, RuntimeError, ValueError) as error:
        error_path.write_text(f'{source}: {type(error).__name__}: {error}', encoding='utf-8')


def download_pinned(spec: dict) -> bytes:
    endpoint = os.environ.get('HF_ENDPOINT', 'https://huggingface.co').rstrip('/')
    prefix = '' if spec.get('kind') == 'model' else 'datasets/'
    url = f"{endpoint}/{prefix}{spec['repo']}/resolve/{spec['revision']}/{spec['file']}"
    source = f"{spec['repo']}/{spec['file']}"
    max_bytes = spec.get('max_bytes', DOWNLOAD_MAX_BYTES)
    if (
        not isinstance(max_bytes, int) or isinstance(max_bytes, bool)
        or not 0 < max_bytes <= DOWNLOAD_MAX_BYTES
    ):
        raise ValueError(f'{source}: max_bytes must be an integer from 1 through {DOWNLOAD_MAX_BYTES}')

    with tempfile.TemporaryDirectory(prefix='math-posttrain-download-') as directory:
        body_path = Path(directory) / 'body'
        error_path = Path(directory) / 'error'
        timeout = DOWNLOAD_DEADLINE_SECONDS
        # A separate process lets the deadline interrupt blocking URL and disk I/O on every platform.
        worker = mp.get_context('spawn').Process(
            target=_download_to_file,
            args=(url, source, spec['sha256'], max_bytes, timeout, body_path, error_path),
        )
        deadline = time.monotonic() + timeout
        worker.start()
        try:
            worker.join(max(0.0, deadline - time.monotonic()))
            if worker.exitcode is None or time.monotonic() >= deadline:
                raise RuntimeError(f'{source}: download exceeded {timeout}s deadline')
            if worker.exitcode != 0:
                raise RuntimeError(f'{source}: download worker exited with code {worker.exitcode}')
            if error_path.is_file():
                raise RuntimeError(error_path.read_text(encoding='utf-8'))
            return body_path.read_bytes()
        finally:
            if worker.is_alive():
                worker.kill()
                worker.join()
            worker.close()

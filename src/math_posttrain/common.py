"""Shared helpers: portable workspace paths, atomic JSON/JSONL IO, hashing, config loading, and GPU profiling.

Standard library only. Importing this module never touches the network or a GPU.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import stat
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[1]
REQUIREMENTS_DIR = ROOT / 'requirements'

BASE_MODEL = 'Qwen/Qwen2.5-7B-Instruct'
BASE_REVISION = 'a09a35458c702b33eeacc393d103063234e8bc28'
GIB = 2 ** 30


@dataclass(frozen=True)
class Workspace:
    """Resolved local workspace directories (all overridable via environment variables)."""

    config_dir: Path
    data_dir: Path
    output_dir: Path

    @property
    def benchmarks(self) -> Path:
        return self.data_dir / 'benchmarks'

    @property
    def train_data(self) -> Path:
        return self.data_dir / 'train'

    @property
    def runs(self) -> Path:
        return self.output_dir / 'runs'

    @property
    def evals(self) -> Path:
        return self.output_dir / 'evals'


def get_config_dir() -> Path:
    env = os.environ.get('MATH_POSTTRAIN_CONFIG_DIR')
    if env:
        return Path(env)
    return ROOT / 'configs' if (ROOT / 'configs').is_dir() else Path.cwd() / 'configs'


def workspace() -> Workspace:
    base_root = ROOT if (ROOT / 'configs').is_dir() else Path.cwd()
    data_dir = Path(os.environ.get('MATH_POSTTRAIN_DATA_DIR') or (base_root / 'data'))
    output_dir = Path(os.environ.get('MATH_POSTTRAIN_OUTPUT_DIR') or (base_root / 'outputs'))
    return Workspace(config_dir=get_config_dir(), data_dir=data_dir, output_dir=output_dir)


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec='seconds')


def log(*parts) -> None:
    print(f'[{datetime.now():%m-%d %H:%M:%S}]', *parts, flush=True)


# ----------------------------------------------------------------------------- JSON / JSONL IO

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


@contextmanager
def lock_directory(path: Path, lock_name: str, activity: str):
    """Hold an OS lock until the writer exits, including on process failure."""
    path.mkdir(parents=True, exist_ok=True)
    with (path / lock_name).open('a+b') as lock:
        lock.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f'{path}: another {activity} process holds the output directory') from exc
        yield


def _replace_with_retry(tmp: Path, path: Path) -> None:
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.1 * (attempt + 1))


def _regular_output_state(path: Path) -> os.stat_result | None:
    """Return lstat state for a safe output file, rejecting links and special files."""
    try:
        state = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(state.st_mode) or state.st_nlink != 1:
        raise RuntimeError(f'{path}: output path must be a single-link regular file')
    return state


@contextmanager
def _atomic_text_writer(path: Path):
    """Write text through an exclusive temporary file without following the destination."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    original = _regular_output_state(path)
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as handle:
            fd = None
            created = os.fstat(handle.fileno())
            yield handle
            handle.flush()
            os.fsync(handle.fileno())

        temporary = _regular_output_state(tmp)
        if temporary is None or not os.path.samestat(created, temporary):
            raise RuntimeError(f'{tmp}: temporary output changed while it was being written')
        current = _regular_output_state(path)
        if ((original is None) != (current is None)
                or (original is not None and not os.path.samestat(original, current))):
            raise RuntimeError(f'{path}: output path changed while it was being written')
        _replace_with_retry(tmp, path)
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        tmp.unlink(missing_ok=True)


def write_text_atomic(path, text: str) -> None:
    """Atomically replace a regular text file without following symbolic links."""
    with _atomic_text_writer(Path(path)) as handle:
        handle.write(text)


def write_json(path, value) -> None:
    """Atomic write: temp file in the same directory, fsync, then replace."""
    with _atomic_text_writer(Path(path)) as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def write_jsonl(path, rows) -> None:
    with _atomic_text_writer(Path(path)) as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def read_jsonl(path, tolerate_torn_tail: bool = True) -> list:
    """Read JSONL; optionally tolerate a single torn trailing line from an interrupted write."""
    path = Path(path)
    if not path.exists():
        return []
    lines = path.read_text(encoding='utf-8').splitlines()
    rows = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if tolerate_torn_tail and i == len(lines) - 1:
                break
            raise
    return rows


class JsonlAppender:
    """Thread-safe append-only JSONL writer with periodic fsync and torn-tail repair."""

    def __init__(self, path, fsync_seconds: float = 2.0):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = self._open_regular_file()
        try:
            self._repair_tail(fd)
            self.handle = os.fdopen(fd, 'a', encoding='utf-8', newline='\n')
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            raise
        self.fsync_seconds = fsync_seconds
        self.last_sync = time.monotonic()
        self.lock = threading.Lock()

    def _open_regular_file(self) -> int:
        flags = os.O_RDWR | os.O_APPEND | os.O_CREAT
        flags |= (
            getattr(os, 'O_CLOEXEC', 0)
            | getattr(os, 'O_NOFOLLOW', 0)
            | getattr(os, 'O_BINARY', 0)
        )
        for _ in range(3):
            original = _regular_output_state(self.path)
            open_flags = flags | (os.O_EXCL if original is None else 0)
            try:
                fd = os.open(self.path, open_flags, 0o600)
            except FileExistsError:
                continue
            except OSError:
                _regular_output_state(self.path)
                raise
            try:
                opened = os.fstat(fd)
                if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1:
                    raise RuntimeError(f'{self.path}: output path must be a single-link regular file')
                current = _regular_output_state(self.path)
                if current is None or not os.path.samestat(opened, current):
                    raise RuntimeError(f'{self.path}: output path changed while it was being opened')
                if original is not None and not os.path.samestat(original, current):
                    raise RuntimeError(f'{self.path}: output path changed while it was being opened')
                return fd
            except BaseException:
                os.close(fd)
                raise
        raise RuntimeError(f'{self.path}: output path changed while it was being opened')

    @staticmethod
    def _repair_tail(fd: int) -> None:
        size = os.fstat(fd).st_size
        if size == 0:
            return
        os.lseek(fd, 0, os.SEEK_SET)
        data = bytearray()
        while len(data) < size:
            block = os.read(fd, min(1024 * 1024, size - len(data)))
            if not block:
                break
            data.extend(block)
        if data.endswith(b'\n'):
            return
        cut = data.rfind(b'\n') + 1
        os.ftruncate(fd, cut)
        os.lseek(fd, 0, os.SEEK_END)

    def write(self, row) -> None:
        with self.lock:
            self.handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            self.handle.flush()
            if time.monotonic() - self.last_sync >= self.fsync_seconds:
                os.fsync(self.handle.fileno())
                self.last_sync = time.monotonic()

    def close(self) -> None:
        with self.lock:
            if not self.handle.closed:
                self.handle.flush()
                os.fsync(self.handle.fileno())
                self.handle.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ----------------------------------------------------------------------------- hashing & configs

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode('utf-8'))


def sha256_json(value) -> str:
    return sha256_text(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')))


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path) -> dict:
    """Load a JSON config (relative to CONFIG_DIR when not found directly) with optional `base` inheritance."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = get_config_dir() / path
    config = read_json(path)
    base = config.pop('base', None)
    if base:
        config = _deep_merge(load_config(path.parent / base), config)
    return config


def latest_checkpoint(run_dir: Path) -> str | None:
    """Return the highest-step `checkpoint-*` directory under `run_dir`, or None."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return None
    ckpts = []
    for p in run_dir.iterdir():
        if p.is_dir() and p.name.startswith('checkpoint-'):
            suffix = p.name.split('-', 1)[1]
            if suffix.isdigit():
                ckpts.append((int(suffix), p))
    return str(max(ckpts)[1]) if ckpts else None


def gpu_profile() -> dict:
    """Hardware info and sensible vLLM defaults for GPU 0; empty dict without CUDA."""
    try:
        import torch
    except ImportError:
        return {}
    if not torch.cuda.is_available():
        return {}
    props = torch.cuda.get_device_properties(0)
    total = props.total_memory / GIB
    major, minor = torch.cuda.get_device_capability(0)
    return {
        'name': props.name,
        'total_gib': round(total, 1),
        'capability': f'{major}.{minor}',
        'vllm_max_num_seqs': 256 if total >= 70 else 64,
        'vllm_gpu_memory_utilization': 0.90,
    }

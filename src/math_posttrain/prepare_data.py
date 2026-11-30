"""Download pinned math benchmarks and build decontaminated SFT/QFFT & RL datasets from public Hugging Face sources.

Usage:
    math-posttrain prepare-data --benchmarks         # 5 pinned benchmarks -> data/benchmarks/
    math-posttrain prepare-data --sft                # decontaminated s1K-1.1 R1 traces -> data/train/r1_qfft.jsonl
    math-posttrain prepare-data --rl --rl-limit 400  # decontaminated OpenR1 RL pool -> data/train/rl_pool.jsonl
    math-posttrain prepare-data --all                # prepare everything in one command
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import os
import tempfile
import time
import urllib.request
from pathlib import Path

from math_posttrain import decontam
from math_posttrain.common import (
    log, now_iso, sha256_bytes, sha256_file, sha256_json, workspace, write_json, write_jsonl,
)
from math_posttrain.formats import ANSWER_TAG, canonical_response
from math_posttrain.grading import reference_for_s1

SEALED_MATH500 = '2d87783f5679c481cbeeb475faf064f6ff08d4ad76c1e5fea5ca383a939ab4c0'
DOWNLOAD_CHUNK_BYTES = 1024 * 1024
DOWNLOAD_MEMORY_BYTES = 8 * 1024 * 1024
DOWNLOAD_MAX_BYTES = 512 * 1024 * 1024
DOWNLOAD_DEADLINE_SECONDS = 300

BENCHMARKS = {
    'math500': {
        'repo': 'HuggingFaceH4/MATH-500',
        'revision': '6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be',
        'file': 'test.jsonl',
        'sha256': '35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132',
        'jsonl_sha256': '63a3cb41174a7e54e564f1ddfd980af52fc0386ff814ec2d4998e6e0ae46ec05',
    },
    'aime24': {
        'repo': 'HuggingFaceH4/aime_2024',
        'revision': '2fe88a2f1091d5048c0f36abc874fb997b3dd99a',
        'file': 'data/train-00000-of-00001.parquet',
        'sha256': '26139847601a5037c237d5928b195e7260ca8074cf4f264b794af42847f79ccf',
        'jsonl_sha256': '9069a0f93b2e7116ff5f03409e047ce6f6115f763eb4541395857024c37df155',
    },
    'aime25': {
        'repo': 'math-ai/aime25',
        'revision': '563bb8404243c5f09de6ec262f2db674fe5bce9b',
        'file': 'test.jsonl',
        'sha256': 'b4e273c02d3e7fe1b74b59eae768fc8230bfb0f79539890cb56f4361caac0331',
        'jsonl_sha256': '29c9ca3ae290868bcdeb2f3281fd3055c6e62aa2c1572c8561562d8f4ebfa66e',
    },
    'amc23': {
        'repo': 'math-ai/amc23',
        'revision': '80815d37005feb82cd7f8fbc6901d5d3eff43057',
        'file': 'test-00000-of-00001.parquet',
        'sha256': 'b696e87ba47be4e879a60fd4ef1d4aa522ba78c5ae013c6aff5cc9788a397c5e',
        'jsonl_sha256': '2dbfde736704ff67139baa8365c55246013ad5af39caa1a989ae4a6a9a437a15',
    },
    'gsm8k': {
        'repo': 'openai/gsm8k',
        'revision': '740312add88f781978c0658806c59bc2815b9866',
        'file': 'main/test-00000-of-00001.parquet',
        'sha256': 'ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59',
        'jsonl_sha256': 'b31c428526c7f9286cd04d35934b20407193c7d68806b9bc481bfa9bdf7967f7',
    },
}

S1K_SPEC = {
    'repo': 'simplescaling/s1K-1.1',
    'revision': '96c411f1fe4c49d20f0e2a1565f61e1a28b0b84d',
    'file': 'data/train-00000-of-00001.parquet',
    'sha256': '10352d1f67d21b95385a364e8cc5a111a82603071acd4e36b0cbfbd6fc628c81',
}
OPENR1_RL_REPO = 'Elliott/Openr1-Math-46k-8192'
OPENR1_RL_REVISION = 'bd025079093aec0409f535a5b2cae1c28019d917'
OPENR1_RL_SPLIT = 'train'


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

    deadline = time.monotonic() + DOWNLOAD_DEADLINE_SECONDS
    with (
        urllib.request.urlopen(url, timeout=DOWNLOAD_DEADLINE_SECONDS) as response,
        tempfile.SpooledTemporaryFile(max_size=DOWNLOAD_MEMORY_BYTES, mode='w+b') as body,
    ):
        # HTTPResponse.read1 performs at most one raw read, so trickled chunks cannot bypass deadline checks.
        read_chunk = getattr(response, 'read1', None) or response.read
        digest = hashlib.sha256()
        received = 0
        while True:
            if time.monotonic() >= deadline:
                raise RuntimeError(f'{source}: download exceeded {DOWNLOAD_DEADLINE_SECONDS}s deadline')
            chunk = read_chunk(min(DOWNLOAD_CHUNK_BYTES, max_bytes - received + 1))
            if time.monotonic() >= deadline:
                raise RuntimeError(f'{source}: download exceeded {DOWNLOAD_DEADLINE_SECONDS}s deadline')
            if not chunk:
                break
            received += len(chunk)
            if received > max_bytes:
                raise RuntimeError(f'{source}: download exceeds {max_bytes} byte limit')
            digest.update(chunk)
            body.write(chunk)

        actual_digest = digest.hexdigest()
        if actual_digest != spec['sha256']:
            raise RuntimeError(f"{source}: sha256 {actual_digest} != pinned {spec['sha256']}")
        body.seek(0)
        return body.read(received)


def _records(data: bytes, filename: str) -> list[dict]:
    if filename.endswith('.jsonl'):
        return [json.loads(line) for line in data.decode('utf-8').splitlines() if line.strip()]
    import pandas as pd
    return pd.read_parquet(io.BytesIO(data)).to_dict('records')


def _clean_number(answer) -> str:
    s = str(answer).strip()
    if s.endswith('.0') and s[:-2].lstrip('-').isdigit():
        s = s[:-2]
    return s


def normalize_benchmark(name: str, raw: list[dict]) -> list[dict]:
    rows = []
    for i, r in enumerate(raw):
        if name == 'math500':
            row = {'sample_id': f'math500/test/{i:05d}', 'problem': str(r['problem']), 'answer': str(r['answer']),
                   'level': int(r['level']), 'subject': r['subject'], 'unique_id': r['unique_id']}
        elif name == 'aime24':
            row = {'sample_id': f'aime24/{i:02d}', 'problem': str(r['problem']), 'answer': _clean_number(r['answer']),
                   'source_id': str(r['id']), 'url': r.get('url')}
        elif name == 'aime25':
            row = {'sample_id': f'aime25/{i:02d}', 'problem': str(r['problem']), 'answer': _clean_number(r['answer']),
                   'source_id': str(r['id'])}
        elif name == 'amc23':
            row = {'sample_id': f'amc23/{i:02d}', 'problem': str(r['question']), 'answer': _clean_number(r['answer']),
                   'source_id': str(r['id']), 'url': r.get('url')}
        elif name == 'gsm8k':
            answer = str(r['answer']).split('####')[-1].strip().replace(',', '')
            row = {'sample_id': f'gsm8k/test/{i:04d}', 'problem': str(r['question']), 'answer': answer}
        else:
            raise KeyError(name)
        row['source_index'] = i
        rows.append(row)
    return rows


def fetch_benchmarks(out_dir: Path | None = None) -> Path:
    out = Path(out_dir) if out_dir else workspace().benchmarks
    out.mkdir(parents=True, exist_ok=True)
    manifest = {'created': now_iso(), 'benchmarks': {}}
    for name, spec in BENCHMARKS.items():
        raw = _records(download_pinned(spec), spec['file'])
        rows = normalize_benchmark(name, raw)
        if name == 'math500':
            digest = sha256_json([(r['sample_id'], r['problem'], str(r['answer'])) for r in rows])
            if digest != SEALED_MATH500:
                raise RuntimeError('MATH-500 sealed digest mismatch')
        path = out / f'{name}.jsonl'
        write_jsonl(path, rows)
        _check_benchmark_cache(path, spec)
        manifest['benchmarks'][name] = {**spec, 'rows': len(rows)}
        log(f'benchmark {name}: {len(rows)} rows -> {path}')
    write_json(out / 'manifest.json', manifest)
    return out


def _check_benchmark_cache(path: Path, spec: dict) -> bytes:
    data = path.read_bytes()
    if sha256_bytes(data) != spec['jsonl_sha256']:
        raise ValueError(f'{path}: normalized benchmark checksum mismatch. Run prepare-data --benchmarks to rebuild.')
    return data


def _ensure_benchmarks(bench_dir: Path) -> dict:
    missing = [name for name in BENCHMARKS if not (bench_dir / f'{name}.jsonl').is_file()]
    if missing:
        log(f'Missing benchmarks ({", ".join(missing)}); downloading pinned benchmarks first...')
        fetch_benchmarks(bench_dir)
    benchmarks = {}
    for name, spec in BENCHMARKS.items():
        path = bench_dir / f'{name}.jsonl'
        data = _check_benchmark_cache(path, spec)
        benchmarks[name] = [(row['sample_id'], row['problem']) for row in _records(data, path.name)]
    return benchmarks


def _parse_meta(value) -> dict:
    if isinstance(value, dict):
        return value
    try:
        return ast.literal_eval(value) if isinstance(value, str) else {}
    except (ValueError, SyntaxError):
        return {}


def build_sft_dataset(out_path: Path | None = None, bench_dir: Path | None = None) -> Path:
    """Build decontaminated DeepSeek-R1 QFFT/SFT training JSONL directly from pinned simplescaling/s1K-1.1."""
    ws = workspace()
    out = Path(out_path) if out_path else ws.train_data / 'r1_qfft.jsonl'
    benchmarks = _ensure_benchmarks(Path(bench_dir) if bench_dir else ws.benchmarks)

    log(f"Downloading {S1K_SPEC['repo']}@{S1K_SPEC['revision'][:12]} ...")
    raw = _records(download_pinned(S1K_SPEC), S1K_SPEC['file'])
    candidates = []
    for i, r in enumerate(raw):
        question = str(r.get('question') or '').strip()
        reasoning = str(r.get('deepseek_thinking_trajectory') or '').strip()
        final = str(r.get('deepseek_attempt') or '').strip()
        if not question or not reasoning or not final:
            continue
        if ANSWER_TAG in reasoning or ANSWER_TAG in final:
            continue
        ref, ref_kind = reference_for_s1(_parse_meta(r.get('metadata')), r.get('solution'))
        candidates.append({
            'sample_id': f's1k11/row/{i:04d}',
            'question': question,
            'response': canonical_response(reasoning, final),
            'reference_answer': ref,
            'reference_kind': ref_kind,
            'source': str(r.get('source_type') or 's1K-1.1'),
        })

    report = decontam.check([(r['sample_id'], r['question']) for r in candidates], benchmarks)
    drop_ids = {d['train_id'] for d in report['duplicates'] + report['unreviewed']}
    kept = []
    for idx, row in enumerate(r for r in candidates if r['sample_id'] not in drop_ids):
        kept.append({'index': idx, **row})

    write_jsonl(out, kept)
    write_json(out.with_suffix('.manifest.json'), {
        'created': now_iso(),
        'source': S1K_SPEC,
        'rows': len(kept),
        'dropped_contaminated': sorted(drop_ids),
        'benchmark_sha256s': {name: BENCHMARKS[name]['jsonl_sha256'] for name in benchmarks},
        'sha256': sha256_file(out),
    })
    log(f'Built SFT/QFFT dataset: {len(kept)} clean rows (dropped {len(drop_ids)} flagged) -> {out}')
    return out


def select_clean_rl_pool(records_iter, benchmarks: dict, *, limit: int, batch_size: int = 256) -> tuple[list[dict], dict]:
    """Scan a deterministic record stream in batches, deduplicating and decontaminating until `limit` rows are found.

    All reported counts are frozen at the exact stream position where the `limit`-th clean prompt is collected,
    so the selected rows and every manifest counter are invariant to `batch_size`.
    """
    if limit <= 0:
        raise ValueError(f'limit must be positive, got {limit}')
    if batch_size <= 0:
        raise ValueError(f'batch_size must be positive, got {batch_size}')

    clean: list[dict] = []
    seen: set[str] = set()
    seen_ids: set[str] = set()
    batch: list[dict] = []
    skipped_empty = 0
    deduped_in_pool = 0
    scanned_candidates = 0
    dropped_contaminated = 0
    final_skipped_empty = 0
    final_deduped_in_pool = 0

    def _flush() -> bool:
        nonlocal scanned_candidates, dropped_contaminated, final_skipped_empty, final_deduped_in_pool
        if not batch:
            return False
        flagged: set[str] = set()
        pairs = [(r['_uid'], r['question']) for r in batch]
        for items in benchmarks.values():
            flagged |= {f['train_id'] for f in decontam.find_flags(pairs, items)}
        for cand in batch:
            if cand['sample_id'] in seen_ids:
                raise ValueError(f"Duplicate source sample_id detected in RL stream: {cand['sample_id']!r}")
            seen_ids.add(cand['sample_id'])
            scanned_candidates += 1
            if cand['_uid'] in flagged:
                dropped_contaminated += 1
                continue
            clean.append({
                'sample_id': cand['sample_id'],
                'question': cand['question'],
                'reference_answer': cand['reference_answer'],
            })
            if len(clean) == limit:
                final_skipped_empty = cand['_skipped_empty']
                final_deduped_in_pool = cand['_deduped_in_pool']
                return True
        batch.clear()
        return False

    for i, r in enumerate(records_iter):
        question = str(r.get('problem') or r.get('question') or '').strip()
        answer = str(r.get('answer') or r.get('solution') or '').strip()
        if not question or not answer:
            skipped_empty += 1
            continue
        key = ' '.join(decontam.words(question))
        if not key:
            skipped_empty += 1
            continue
        if key in seen:
            deduped_in_pool += 1
            continue
        sid = str(r.get('sample_id') or f'openr1/{i:05d}')
        seen.add(key)
        batch.append({
            '_uid': f'stream/{i}',
            'sample_id': sid,
            'question': question,
            'reference_answer': answer,
            '_skipped_empty': skipped_empty,
            '_deduped_in_pool': deduped_in_pool,
        })
        if len(batch) >= batch_size and _flush():
            break

    if len(clean) < limit:
        _flush()
    if len(clean) < limit:
        raise RuntimeError(
            f'RL pool shortfall: requested {limit} clean prompts, only found {len(clean)} '
            f'after scanning {scanned_candidates} unique candidates ({dropped_contaminated} contaminated)'
        )
    return clean, {
        'requested_limit': limit,
        'actual_rows': len(clean),
        'scanned_candidates': scanned_candidates,
        'dropped_contaminated': dropped_contaminated,
        'deduped_in_pool': final_deduped_in_pool,
        'skipped_empty': final_skipped_empty,
    }


def build_rl_pool(out_path: Path | None = None, bench_dir: Path | None = None,
                  limit: int = 400, seed: int = 2025) -> Path:
    """Build a deterministic decontaminated RL prompt pool from pinned Elliott/Openr1-Math-46k-8192."""
    import datasets

    ws = workspace()
    out = Path(out_path) if out_path else ws.train_data / 'rl_pool.jsonl'
    bdir = Path(bench_dir) if bench_dir else ws.benchmarks
    benchmarks = _ensure_benchmarks(bdir)
    benchmark_sha256s = {name: BENCHMARKS[name]['jsonl_sha256'] for name in benchmarks}

    log(f'Loading {OPENR1_RL_REPO}@{OPENR1_RL_REVISION[:12]} ({OPENR1_RL_SPLIT}) from Hugging Face...')
    ds = datasets.load_dataset(
        OPENR1_RL_REPO, revision=OPENR1_RL_REVISION, split=OPENR1_RL_SPLIT,
    ).shuffle(seed=seed)

    clean, stats = select_clean_rl_pool(ds, benchmarks, limit=limit)
    write_jsonl(out, clean)
    write_json(out.with_suffix('.manifest.json'), {
        'created': now_iso(),
        'source': {'repo': OPENR1_RL_REPO, 'revision': OPENR1_RL_REVISION, 'split': OPENR1_RL_SPLIT},
        'seed': seed,
        **stats,
        'count_scope': 'Exact prefix of shuffled stream up to the limit-th clean prompt (batch-size invariant)',
        'benchmark_sha256s': benchmark_sha256s,
        'datasets_version': getattr(datasets, '__version__', 'unknown'),
        'sha256': sha256_file(out),
    })
    log(
        f'Built RL pool: {len(clean)} decontaminated prompts '
        f'(dropped {stats["dropped_contaminated"]} contaminated across {stats["scanned_candidates"]} unique candidates) -> {out}'
    )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--benchmarks', action='store_true', help='Download the 5 pinned math benchmarks')
    p.add_argument('--sft', action='store_true', help='Build decontaminated R1 QFFT/SFT dataset from s1K-1.1')
    p.add_argument('--rl', action='store_true', help='Build decontaminated RL prompt pool from OpenR1-Math-46k')
    p.add_argument('--all', action='store_true', help='Prepare benchmarks, SFT dataset, and RL pool')
    p.add_argument('--rl-limit', type=int, default=400, help='Number of prompts to include in RL pool (default: 400)')
    p.add_argument('--seed', type=int, default=2025)
    a = p.parse_args()

    do_bench = a.all or a.benchmarks or not (a.sft or a.rl)
    if do_bench:
        fetch_benchmarks()
    if a.all or a.sft:
        build_sft_dataset()
    if a.all or a.rl:
        build_rl_pool(limit=a.rl_limit, seed=a.seed)


if __name__ == '__main__':
    main()

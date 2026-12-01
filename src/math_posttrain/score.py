"""Grade saved generations on CPU with Math-Verify and build per-model & paired comparison reports.

Usage:
    math-posttrain score
    math-posttrain score --tags qfft_r1,base --compare qfft_r1:base --per-problem
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from math_posttrain.common import (
    log, now_iso, read_json, read_jsonl, sha256_file, sha256_text, workspace, write_json, write_jsonl,
    write_text_atomic,
)
from math_posttrain.grading import GRADER_VERSION, EquivalenceError, Grader, clean_reference
from math_posttrain.metrics import bootstrap_ci, budget_curve, paired_bootstrap, reflection_count, summarize, tail_repetition

COMPETITION = ('aime24', 'aime25', 'amc23')
GRADABLE_STATUSES = ('correct', 'wrong', 'no_answer')
REQUIRED_IDENTITY_KEYS = ('resolved_model', 'prompt_tokenizer', 'vllm_tokenizer', 'benchmark_sha256')


class UngradableGenerationsError(RuntimeError):
    """One or more draws could not be graded."""


def score_one(grader: Grader, out_dir: Path, rows: dict, *, benchmark_sha256: str | None = None,
              rescore: bool = False, require_gradable: bool = False, strict: bool = False) -> dict | None:
    raw_path = out_dir / 'raw.jsonl'
    if not raw_path.exists():
        return None
    raw_rows = read_jsonl(raw_path)
    raw = {(r['sample_id'], r['draw']): r for r in raw_rows}
    id_path = out_dir / 'identity.json'
    protocol: dict = {}
    if id_path.is_file():
        protocol = read_json(id_path).get('protocol', {})
        recorded_sha = protocol.get('benchmark_sha256')
        if recorded_sha and benchmark_sha256 and recorded_sha != benchmark_sha256:
            raise RuntimeError(
                f'{out_dir}: benchmark sha256 mismatch '
                f'(recorded {recorded_sha[:12]} != current {benchmark_sha256[:12]})'
            )
        if protocol.get('limit'):
            rows = dict(list(rows.items())[:protocol['limit']])
        if protocol.get('n') is not None:
            expected = {(sid, draw) for sid in rows for draw in range(protocol['n'])}
            if raw.keys() != expected or len(raw) != len(raw_rows):
                raise RuntimeError(
                    f'{out_dir}: incomplete draws ({len(expected - raw.keys())} missing, '
                    f'{len(raw.keys() - expected)} unexpected, {len(raw_rows) - len(raw)} duplicates)'
                )

    if require_gradable and (not id_path.is_file() or protocol.get('n') is None):
        if len(raw) != len(raw_rows):
            raise RuntimeError(f'{out_dir}: duplicate (sample_id, draw) rows in legacy raw.jsonl')
        by_sid: dict[str, list[int]] = {}
        for sid, draw in raw:
            if sid in rows:
                by_sid.setdefault(sid, []).append(draw)
        missing_sids = sorted(set(rows) - set(by_sid))
        if missing_sids:
            raise RuntimeError(
                f'{out_dir}: incomplete legacy evaluation ({len(missing_sids)}/{len(rows)} benchmark problems missing)'
            )
        draw_counts = {len(draws) for draws in by_sid.values()}
        non_contig = [sid for sid, draws in by_sid.items() if sorted(draws) != list(range(len(draws)))]
        if len(draw_counts) != 1 or non_contig:
            raise RuntimeError(
                f'{out_dir}: uneven or non-contiguous draw indices in legacy evaluation '
                f'(counts={sorted(draw_counts)}, bad_problems={len(non_contig)})'
            )

    legacy_identity = (not id_path.is_file()) or any(k not in protocol for k in REQUIRED_IDENTITY_KEYS)
    if legacy_identity:
        log(f'WARNING: {out_dir}: legacy_identity (missing full model/tokenizer/benchmark identity fields)')

    scored_path = out_dir / 'scored.jsonl'
    cached: dict = {}
    if scored_path.exists() and not rescore:
        for row in read_jsonl(scored_path):
            if (
                row.get('grader') == GRADER_VERSION
                and bool(row.get('strict', False)) == bool(strict)
                and row.get('status') in GRADABLE_STATUSES
                and row.get('text_sha256')
                and 'reference_clean' in row
                and 'pred_full' in row
            ):
                cached[(row['sample_id'], row['draw'])] = row

    reusable: dict = {}
    todo: list = []
    meta_by_key: dict = {}
    for key in sorted(raw):
        if key[0] not in rows:
            continue
        r = raw[key]
        text_sha = sha256_text(r['text'])
        ref_clean = clean_reference(rows[key[0]].get('answer'))
        meta_by_key[key] = (text_sha, ref_clean)
        prev = cached.get(key)
        if prev and prev.get('text_sha256') == text_sha and prev.get('reference_clean') == ref_clean:
            reusable[key] = {
                'sample_id': key[0], 'draw': key[1], 'status': prev['status'],
                'correct': prev['status'] == 'correct',
                'pred': prev.get('pred'), 'pred_full': prev.get('pred_full'), 'how': prev.get('how'),
                'tokens': r['tokens'], 'finish_reason': r['finish_reason'],
                'tail_repetition': tail_repetition(r['text']), 'reflections': reflection_count(r['text']),
                'grader': GRADER_VERSION, 'strict': bool(strict),
                'text_sha256': text_sha, 'reference_clean': ref_clean,
            }
        else:
            todo.append(key)

    results = grader.grade_many([(raw[k]['text'], rows[k[0]].get('answer')) for k in todo], strict=strict) if todo else []
    for key, grade in zip(todo, results):
        r = raw[key]
        text_sha, ref_clean = meta_by_key[key]
        reusable[key] = {
            'sample_id': key[0], 'draw': key[1], 'status': grade['status'],
            'correct': grade['status'] == 'correct',
            'pred': grade.get('pred'), 'pred_full': grade.get('pred_full'), 'how': grade.get('how'),
            'tokens': r['tokens'], 'finish_reason': r['finish_reason'],
            'tail_repetition': tail_repetition(r['text']), 'reflections': reflection_count(r['text']),
            'grader': GRADER_VERSION, 'strict': bool(strict),
            'text_sha256': text_sha, 'reference_clean': ref_clean,
        }

    records = [reusable[key] for key in sorted(reusable)]
    write_jsonl(scored_path, records)

    status_counts = dict(sorted(Counter(r['status'] for r in records).items()))
    how_counts = dict(sorted(Counter(r.get('how') or 'none' for r in records).items()))
    summary_path = out_dir / 'summary.json'
    failure_path = out_dir / 'score_failure.json'
    ungradable = [row for row in records if row['status'] not in GRADABLE_STATUSES]
    if ungradable:
        summary_path.unlink(missing_ok=True)
        write_json(failure_path, {
            'failed': now_iso(),
            'grader': GRADER_VERSION,
            'strict': bool(strict),
            'ungradable_count': len(ungradable),
            'status_counts': status_counts,
            'how_counts': how_counts,
            'sample_failures': [
                {'sample_id': r['sample_id'], 'draw': r['draw'], 'status': r['status'], 'how': r.get('how')}
                for r in ungradable[:20]
            ],
        })
        raise UngradableGenerationsError(
            f'{out_dir}: {len(ungradable)} unscorable generations (status_counts={status_counts})'
        )
    by_problem = {}
    for r in records:
        by_problem.setdefault(r['sample_id'], []).append(r)
    majority = {}
    for sid, group in by_problem.items():
        if len(group) > 1:
            try:
                cluster = grader.majority_cluster([
                    g['pred_full'] if g['status'] in ('correct', 'wrong') else None for g in group
                ])
            except EquivalenceError as error:
                summary_path.unlink(missing_ok=True)
                write_json(failure_path, {
                    'failed': now_iso(), 'grader': GRADER_VERSION, 'strict': bool(strict),
                    'phase': 'majority_equivalence', 'sample_id': sid, 'error': str(error),
                    'status_counts': status_counts, 'how_counts': how_counts,
                })
                raise EquivalenceError(f'{out_dir}: maj@n failed for {sid}: {error}') from error
            # Every gradable member's status was independently verified from this complete value.
            majority[sid] = bool(cluster) and group[cluster[0]]['status'] == 'correct'

    protocol_summary = {
        k: protocol.get(k)
        for k in ('temperature', 'top_p', 'seed', 'max_model_len', 'max_tokens_cap', 'engine',
                  'prompt_tokenizer', 'execution')
        if k in protocol
    }
    if 'system_prompt' in protocol:
        protocol_summary['system_prompt_sha256'] = sha256_text(str(protocol['system_prompt']))

    summary = summarize(records, rows, majority or None)
    summary['budget_curve_no_forcing'] = budget_curve(records)
    summary.update(
        grader=GRADER_VERSION,
        strict=bool(strict),
        scored=now_iso(),
        benchmark_problems=len(rows),
        benchmark_sha256=protocol.get('benchmark_sha256') or benchmark_sha256,
        max_model_len=protocol.get('max_model_len'),
        protocol_summary=protocol_summary or None,
        legacy_identity=legacy_identity,
        expected_n_verified=bool(id_path.is_file() and protocol.get('n') is not None),
        status_counts=status_counts,
        how_counts=how_counts,
    )
    write_json(summary_path, summary)
    failure_path.unlink(missing_ok=True)
    return summary


def pooled(summaries: dict, names=COMPETITION) -> dict | None:
    accs = []
    for name in names:
        s = summaries.get(name)
        if not s:
            return None
        accs += list(s['per_problem_acc'].values())
    return {'problems': len(accs), 'mean_at_n': sum(accs) / len(accs), 'mean_at_n_ci95': bootstrap_ci(accs)}


def fmt(summary) -> str:
    if not summary:
        return '–'
    lo, hi = summary['mean_at_n_ci95']
    half = (hi - lo) / 2 * 100 if lo is not None else 0
    tokens = summary.get('mean_tokens')
    return f"{summary['mean_at_n'] * 100:.1f} ±{half:.1f}" + (f" / {tokens / 1000:.1f}K" if tokens else '')


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False,
    )
    p.add_argument('--evals-root', help='Evaluation output root (default: outputs/evals)')
    p.add_argument('--report-dir', help='Directory for results.md / results.json (default: evals-root)')
    p.add_argument('--bench-dir', help='Benchmark JSONL directory (default: data/benchmarks)')
    p.add_argument('--benchmarks', help='Comma-separated subset of benchmarks')
    p.add_argument('--tags', help='Comma-separated model tags (default: all folders under evals-root)')
    p.add_argument('--compare', action='append', default=[], help='Paired comparison `A:B` (repeatable)')
    p.add_argument('--per-problem', action='store_true', help='Export per-problem scores for --compare')
    p.add_argument('--rescore', action='store_true')
    p.add_argument('--require-gradable', action='store_true',
                   help='Also enforce complete draw coverage for legacy or explicitly requested evaluations')
    p.add_argument('--strict', action='store_true', help='Require explicit answer tag and \\boxed{} in final segment')
    p.add_argument('--workers', type=int)
    a = p.parse_args()
    if a.per_problem and not a.compare:
        p.error('--per-problem requires --compare')

    ws = workspace()
    evals = Path(a.evals_root) if a.evals_root else ws.evals
    report_dir = Path(a.report_dir) if a.report_dir else evals
    bench_dir = Path(a.bench_dir) if a.bench_dir else ws.benchmarks

    paths = sorted(bench_dir.glob('*.jsonl'))
    if not paths:
        raise FileNotFoundError(
            f'No benchmark JSONLs found in {bench_dir}. Run `math-posttrain prepare-data --benchmarks` first.'
        )
    if a.benchmarks:
        names = set(a.benchmarks.split(','))
        if missing := names - {path.stem for path in paths}:
            p.error(f'Unknown benchmark(s) in {bench_dir}: {", ".join(sorted(missing))}')
        paths = [path for path in paths if path.stem in names]

    benchmarks = {path.stem: {r['sample_id']: r for r in read_jsonl(path, tolerate_torn_tail=False)} for path in paths}
    bench_hashes = {path.stem: sha256_file(path) for path in paths}
    order = list(benchmarks)
    tags = a.tags.split(',') if a.tags else sorted(p.name for p in evals.iterdir() if p.is_dir())

    table = {}
    with Grader(workers=a.workers) as grader:
        for tag in tags:
            table[tag] = {}
            for name, rows in benchmarks.items():
                try:
                    summary = score_one(
                        grader, evals / tag / name, rows,
                        benchmark_sha256=bench_hashes[name],
                        rescore=a.rescore, require_gradable=a.require_gradable, strict=a.strict,
                    )
                except (EquivalenceError, UngradableGenerationsError):
                    # A previous aggregate in this destination does not describe the failed scoring run.
                    for filename in ('results.json', 'results.md', 'per_problem_pairs.jsonl'):
                        report_path = report_dir / filename
                        try:
                            report_path.unlink(missing_ok=True)
                        except OSError as error:
                            log(f'WARNING: could not remove stale report {report_path}: {error}')
                    raise
                if summary is None:
                    if a.require_gradable and (a.tags or a.benchmarks):
                        raise FileNotFoundError(
                            f'{evals / tag / name / "raw.jsonl"}: missing expected generations under --require-gradable'
                        )
                    continue
                table[tag][name] = summary
                log(f"{tag}/{name}: mean@n={summary['mean_at_n']:.3f} tokens={summary['mean_tokens']:.0f} "
                    f"trunc={summary['truncation_rate']:.3f}")

    def _check_pair_protocol(left: str, right: str, bname: str, ls: dict, rs: dict) -> tuple[bool, list[str]]:
        if set(ls.get('per_problem_acc', {})) != set(rs.get('per_problem_acc', {})):
            raise RuntimeError(
                f'Paired comparison {left}:{right} on {bname} mismatched sample_id sets'
            )
        ln_map, rn_map = ls.get('per_problem_n'), rs.get('per_problem_n')
        if ln_map is not None and rn_map is not None:
            if ln_map != rn_map:
                raise RuntimeError(
                    f'Paired comparison {left}:{right} on {bname} mismatched per-problem sample counts'
                )
        elif ls.get('samples_per_problem') != rs.get('samples_per_problem'):
            raise RuntimeError(
                f'Paired comparison {left}:{right} on {bname} mismatched samples_per_problem: '
                f'{ls.get("samples_per_problem")} vs {rs.get("samples_per_problem")}'
            )
        lsha, rsha = ls.get('benchmark_sha256'), rs.get('benchmark_sha256')
        if lsha and rsha and lsha != rsha:
            raise RuntimeError(
                f'Paired comparison {left}:{right} on {bname} mismatched benchmark_sha256: '
                f'{lsha[:12]} vs {rsha[:12]}'
            )
        notes = []
        unverified = bool(ls.get('legacy_identity') or rs.get('legacy_identity'))
        if unverified:
            notes.append('legacy_identity: protocol unverified')
        lp_sum = ls.get('protocol_summary') or {}
        rp_sum = rs.get('protocol_summary') or {}
        if any(p.get('engine') == 'vllm' and 'execution' not in p for p in (lp_sum, rp_sum)):
            unverified = True
            notes.append('vLLM execution settings missing from legacy protocol')
        for field in ('temperature', 'top_p', 'seed', 'max_model_len', 'max_tokens_cap',
                      'system_prompt_sha256', 'prompt_tokenizer', 'engine', 'execution'):
            if field in lp_sum and field in rp_sum and lp_sum[field] != rp_sum[field]:
                if field in ('prompt_tokenizer', 'system_prompt_sha256', 'execution'):
                    notes.append(f'{field} differs')
                else:
                    notes.append(f'{field} differs ({left}={lp_sum[field]}, {right}={rp_sum[field]})')
        lml, rml = ls.get('max_model_len'), rs.get('max_model_len')
        if 'max_model_len' not in lp_sum or 'max_model_len' not in rp_sum:
            if lml is not None and rml is not None and lml != rml:
                notes.append(f'max_model_len differs ({left}={lml}, {right}={rml})')
        return unverified, notes

    comparisons, per_problem = [], []
    for pair in a.compare:
        parts = pair.split(':')
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            p.error(f'Invalid --compare pair {pair!r}; expected `LEFT:RIGHT`')
        left, right = parts[0].strip(), parts[1].strip()
        pair_before = len(comparisons)
        for name in order + (['competition'] if set(COMPETITION) <= benchmarks.keys() else []):
            if name == 'competition':
                if not all(n in table.get(left, {}) and n in table.get(right, {}) for n in COMPETITION):
                    continue
                unverified, notes = False, []
                for n in COMPETITION:
                    u, ns = _check_pair_protocol(left, right, n, table[left][n], table[right][n])
                    unverified = unverified or u
                    for note in ns:
                        if note not in notes:
                            notes.append(note)
                lp = {(n, sid): v for n in COMPETITION for sid, v in
                      table[left][n].get('per_problem_acc', {}).items()}
                rp = {(n, sid): v for n in COMPETITION for sid, v in
                      table[right][n].get('per_problem_acc', {}).items()}
                keys = sorted(lp) if lp.keys() == rp.keys() else []
                la, ra = [lp[k] for k in keys], [rp[k] for k in keys]
            else:
                ls = table.get(left, {}).get(name)
                rs = table.get(right, {}).get(name)
                if not ls or not rs:
                    continue
                unverified, notes = _check_pair_protocol(left, right, name, ls, rs)
                lp = ls.get('per_problem_acc', {})
                rp = rs.get('per_problem_acc', {})
                common = sorted(lp) if lp.keys() == rp.keys() else []
                la, ra = [lp[s] for s in common], [rp[s] for s in common]
                if a.per_problem:
                    per_problem.extend({
                        'left': left, 'right': right, 'benchmark': name, 'sample_id': sid,
                        'left_pct': lp[sid] * 100, 'right_pct': rp[sid] * 100,
                        'diff_pp': (lp[sid] - rp[sid]) * 100,
                    } for sid in common)
            if la and len(la) == len(ra):
                comparisons.append({
                    'left': left, 'right': right, 'benchmark': name,
                    'protocol_unverified': unverified,
                    'protocol_notes': notes,
                    **paired_bootstrap(la, ra),
                })
        if len(comparisons) == pair_before:
            log(f'WARNING: --compare {left}:{right} produced no paired benchmarks (check --tags and scored outputs)')

    lines = [
        '# Evaluation Results (mean@n %, ±95% CI half-width / mean output tokens)', '',
        f'Grader: {GRADER_VERSION}; generated {now_iso()}.', '',
        '| model | ' + ' | '.join(order) + ' | AIME24+25+AMC23 |',
        '|---|' + '---|' * (len(order) + 1),
    ]
    for tag, summaries in table.items():
        lines.append(
            f'| {tag} | ' + ' | '.join(fmt(summaries.get(n)) for n in order) + f' | {fmt(pooled(summaries))} |'
        )
    if comparisons:
        lines += ['', '## Paired Comparisons (per-problem bootstrap)', '',
                  '| A − B | benchmark | Δ (pp) | 95% CI | p | notes |', '|---|---|---|---|---|---|']
        for c in comparisons:
            note_str = '; '.join(c.get('protocol_notes') or []) or '–'
            lines.append(
                f"| {c['left']} − {c['right']} | {c['benchmark']} | {c['diff'] * 100:+.1f} | "
                f"[{c['ci95'][0] * 100:+.1f}, {c['ci95'][1] * 100:+.1f}] | {c['p_two_sided']:.3f} | {note_str} |"
            )

    report_dir.mkdir(parents=True, exist_ok=True)
    write_text_atomic(report_dir / 'results.md', '\n'.join(lines) + '\n')
    slim = {tag: {n: {k: v for k, v in s.items() if k not in ('per_problem_acc', 'per_problem_n')} for n, s in sm.items()}
            for tag, sm in table.items()}
    write_json(report_dir / 'results.json', {
        'grader': GRADER_VERSION, 'updated': now_iso(), 'results': slim, 'comparisons': comparisons,
    })
    if a.per_problem:
        write_jsonl(report_dir / 'per_problem_pairs.jsonl', per_problem)
    log('Wrote', report_dir / 'results.md')


if __name__ == '__main__':
    main()

"""Zero-GPU verification of the compact Tier-A per-problem evaluation ledger.

Usage:
    math-posttrain verify-results
    math-posttrain verify-results --ledger results/per_problem_ledger.json
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from math_posttrain.common import ROOT, read_json, sha256_json
from math_posttrain.metrics import paired_bootstrap

DEFAULT_LEDGER = ROOT / 'results' / 'per_problem_ledger.json'
TOL = 1e-5
ALL_BENCHMARKS = ('aime24', 'aime25', 'amc23', 'math500', 'gsm8k')
REQUIRED_SAMPLE_IDS_SHA256: dict[str, str] = {
    'aime24': '30202c7fc680692a1726bb5f784aba9d761a686cdd3b8a8417708424e787311b',
    'aime25': '4bcefa7f747edb6209bb320af9569225c60394f95b4a22f86c685c993451b20e',
    'amc23': '4aff4c293ece3e0be6ce66d3c8b6714760e002275f7a42045cbd6c5a9f756387',
    'math500': '02757c2dd4397b86c400950d58cc928e6b208b6be7d6e36c56a393ee1384ed28',
    'gsm8k': '8ac642cb4e3efc62f6013412d56d14c67682903e42f3a03280aeac218e5b9a3c',
}
REQUIRED_MODEL_BENCHMARKS: dict[str, tuple[str, ...]] = {
    'base': ALL_BENCHMARKS,
    'qfft_official': ALL_BENCHMARKS,
    'sft_repro': ALL_BENCHMARKS,
    'qwen_math': ALL_BENCHMARKS,
    'flash_qfft': ALL_BENCHMARKS,
    'qfft_r1': ALL_BENCHMARKS,
    'dapo30': ('aime24', 'aime25', 'amc23'),
    'mmr50': ALL_BENCHMARKS,
    'mmr80': ALL_BENCHMARKS,
    'mmr100': ALL_BENCHMARKS,
    'mmr250': ('aime25', 'amc23', 'math500', 'gsm8k'),
}
REQUIRED_COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ('qfft_r1', 'base', 'competition'),
    ('qfft_r1', 'qfft_official', 'competition'),
    ('qfft_r1', 'flash_qfft', 'competition'),
    ('mmr50', 'qfft_r1', 'competition'),
    ('mmr50', 'qfft_r1', 'gsm8k'),
    ('mmr100', 'qfft_r1', 'gsm8k'),
    ('mmr100', 'qfft_r1', 'competition'),
    ('mmr250', 'qfft_r1', 'aime25'),
    ('mmr250', 'qfft_r1', 'amc23'),
    ('mmr250', 'qfft_r1', 'math500'),
    ('mmr250', 'qfft_r1', 'gsm8k'),
)


def _finite_float(value, label: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f'{label}: missing or invalid numeric value {value!r}')
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{label}: non-numeric value {value!r}') from exc
    if not math.isfinite(num):
        raise ValueError(f'{label}: non-finite numeric value {value!r}')
    return num


def verify_ledger(ledger: dict, *, tol: float = TOL, check_required_coverage: bool = True) -> dict:
    """Validate integrity and recompute all model means and paired bootstrap CIs from per-problem counts."""
    benchmarks = ledger.get('benchmarks') or {}
    models = ledger.get('models') or {}
    boot_cfg = ledger.get('bootstrap') or {}
    iters = int(boot_cfg.get('iters', 10000))
    seed = int(boot_cfg.get('seed', 0))
    comp_benches = tuple(boot_cfg.get('competition_benchmarks', ('aime24', 'aime25', 'amc23')))

    if not benchmarks or not models:
        raise ValueError('Ledger must contain non-empty `benchmarks` and `models` sections')

    if check_required_coverage:
        missing_benches = [b for b in ALL_BENCHMARKS if b not in benchmarks]
        if missing_benches:
            raise ValueError(f'Ledger missing required benchmarks: {", ".join(missing_benches)}')
        for req_model, req_benches in REQUIRED_MODEL_BENCHMARKS.items():
            if req_model not in models:
                raise ValueError(f'Ledger missing required model: {req_model}')
            present = set((models[req_model].get('benchmarks') or {}).keys())
            missing_mb = [b for b in req_benches if b not in present]
            if missing_mb:
                raise ValueError(f'Ledger model {req_model} missing required benchmarks: {", ".join(missing_mb)}')

    for bname, bmeta in benchmarks.items():
        sids = bmeta.get('sample_ids')
        if not isinstance(sids, list) or not sids:
            raise ValueError(f'benchmark {bname}: missing sample_ids')
        if len(sids) != int(bmeta.get('problems', -1)):
            raise ValueError(f'benchmark {bname}: problems={bmeta.get("problems")} != len(sample_ids)={len(sids)}')
        if len(set(sids)) != len(sids):
            raise ValueError(f'benchmark {bname}: duplicate sample_ids detected')
        if check_required_coverage and bname in REQUIRED_SAMPLE_IDS_SHA256:
            actual_ids_sha = sha256_json(sids)
            if actual_ids_sha != REQUIRED_SAMPLE_IDS_SHA256[bname]:
                raise ValueError(
                    f'benchmark {bname}: sample_ids sha256 mismatch '
                    f'({actual_ids_sha[:12]} != {REQUIRED_SAMPLE_IDS_SHA256[bname][:12]})'
                )
        if int(bmeta.get('n', 0)) <= 0:
            raise ValueError(f'benchmark {bname}: invalid denominator n={bmeta.get("n")}')

    recomputed_models: dict[str, dict[str, float]] = {}
    for mkey, mdata in models.items():
        recomputed_models[mkey] = {}
        mbenches = mdata.get('benchmarks') or {}
        for bname, rec in mbenches.items():
            if bname not in benchmarks:
                raise ValueError(f'{mkey}/{bname}: unknown benchmark')
            bmeta = benchmarks[bname]
            expected_n = int(bmeta['n'])
            expected_probs = int(bmeta['problems'])
            n = rec.get('n')
            probs = rec.get('problems')
            counts = rec.get('correct_counts')
            if n != expected_n:
                raise ValueError(f'{mkey}/{bname}: denominator mismatch n={n} != expected {expected_n}')
            if probs != expected_probs:
                raise ValueError(f'{mkey}/{bname}: problem count mismatch {probs} != expected {expected_probs}')
            if not isinstance(counts, list) or len(counts) != expected_probs:
                raise ValueError(
                    f'{mkey}/{bname}: correct_counts length {len(counts) if isinstance(counts, list) else None} '
                    f'!= expected {expected_probs}'
                )
            if any(not isinstance(c, int) or isinstance(c, bool) or c < 0 or c > expected_n for c in counts):
                raise ValueError(f'{mkey}/{bname}: invalid integer count outside [0, {expected_n}]')
            if rec.get('benchmark_sha256') != bmeta.get('benchmark_sha256'):
                raise ValueError(
                    f'{mkey}/{bname}: benchmark_sha256 mismatch '
                    f'({rec.get("benchmark_sha256")} != {bmeta.get("benchmark_sha256")})'
                )
            mean_val = sum(c / expected_n for c in counts) / expected_probs
            recorded_mean = _finite_float(rec.get('mean_at_n'), f'{mkey}/{bname} mean_at_n')
            if abs(mean_val - recorded_mean) > tol:
                raise ValueError(
                    f'{mkey}/{bname}: recomputed mean_at_n={mean_val:.6f} != recorded {recorded_mean}'
                )
            recomputed_models[mkey][bname] = mean_val

        if all(cb in mbenches for cb in comp_benches):
            comp_accs = [
                c / int(mbenches[cb]['n'])
                for cb in comp_benches
                for c in mbenches[cb]['correct_counts']
            ]
            recomputed_models[mkey]['competition'] = sum(comp_accs) / len(comp_accs)

    def _per_problem_vec(mkey: str, target: str) -> list[float]:
        mbenches = models[mkey]['benchmarks']
        if target == 'competition':
            for cb in comp_benches:
                if cb not in mbenches:
                    raise ValueError(f'{mkey}: missing competition component {cb}')
            return [
                c / int(mbenches[cb]['n'])
                for cb in comp_benches
                for c in mbenches[cb]['correct_counts']
            ]
        if target not in mbenches:
            raise ValueError(f'{mkey}: missing benchmark {target}')
        rec = mbenches[target]
        return [c / int(rec['n']) for c in rec['correct_counts']]

    expected_list = ledger.get('expected_comparisons') or []
    if check_required_coverage:
        present_pairs = {(e['left'], e['right'], e['benchmark']) for e in expected_list}
        missing_pairs = [p for p in REQUIRED_COMPARISONS if p not in present_pairs]
        if missing_pairs:
            raise ValueError(f'Ledger missing required paired comparisons: {missing_pairs}')

    recomputed_pairs = []
    for exp in expected_list:
        left, right, target = exp['left'], exp['right'], exp['benchmark']
        if left not in models or right not in models:
            raise ValueError(f'Unknown model in comparison {left}:{right}')
        la = _per_problem_vec(left, target)
        ra = _per_problem_vec(right, target)
        if len(la) != len(ra) or len(la) != int(exp['problems']):
            raise ValueError(
                f'Comparison {left}:{right} ({target}): problem count mismatch '
                f'{len(la)}/{len(ra)} vs expected {exp["problems"]}'
            )
        pb = paired_bootstrap(la, ra, iters=iters, seed=seed)
        exp_diff = _finite_float(exp.get('diff'), f'{left}-{right} ({target}) diff')
        ci = exp.get('ci95')
        if not isinstance(ci, list) or len(ci) != 2:
            raise ValueError(f'{left}-{right} ({target}): invalid ci95 {ci!r}')
        exp_lo = _finite_float(ci[0], f'{left}-{right} ({target}) ci95[0]')
        exp_hi = _finite_float(ci[1], f'{left}-{right} ({target}) ci95[1]')
        exp_p = _finite_float(exp.get('p_two_sided'), f'{left}-{right} ({target}) p_two_sided')
        if abs(pb['diff'] - exp_diff) > tol:
            raise ValueError(f'{left}-{right} ({target}): diff {pb["diff"]:.6f} != {exp_diff}')
        if abs(pb['ci95'][0] - exp_lo) > tol or abs(pb['ci95'][1] - exp_hi) > tol:
            raise ValueError(f'{left}-{right} ({target}): ci95 {pb["ci95"]} != {[exp_lo, exp_hi]}')
        if abs(pb['p_two_sided'] - exp_p) > 1e-3:
            raise ValueError(f'{left}-{right} ({target}): p={pb["p_two_sided"]:.4f} != {exp_p}')
        recomputed_pairs.append({'left': left, 'right': right, 'benchmark': target, **pb})

    return {'models': recomputed_models, 'comparisons': recomputed_pairs}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ledger', type=Path, default=DEFAULT_LEDGER, help='Path to per_problem_ledger.json')
    a = p.parse_args()

    ledger = read_json(a.ledger)
    result = verify_ledger(ledger)
    print(f'[ok] Verified {len(result["models"])} models and {len(result["comparisons"])} paired bootstrap CIs from {a.ledger}')
    for c in result['comparisons']:
        print(
            f"  {c['left']:8s} - {c['right']:13s} | {c['benchmark']:11s} | "
            f"{c['diff']*100:+6.2f} pp [{c['ci95'][0]*100:+6.2f}, {c['ci95'][1]*100:+6.2f}] "
            f"(p={c['p_two_sided']:.4f}, n={c['problems']})"
        )


if __name__ == '__main__':
    main()

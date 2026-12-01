"""Core pipeline unit & zero-GPU end-to-end tests."""
from __future__ import annotations

import importlib
import subprocess
import sys
import types
import pytest

from math_posttrain import cli, dataset_download, decontam, formats, grading, metrics, models, prepare_data, score
from math_posttrain.common import (
    JsonlAppender, REQUIREMENTS_DIR, ROOT, get_config_dir, load_config, read_json, read_jsonl, sha256_file,
    write_json, write_jsonl, write_text_atomic,
)


class _FakeTokenizer:
    def __init__(self) -> None:
        self.vocab = {'<|im_end|>': 151645}

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.vocab[tok]

    def convert_ids_to_tokens(self, idx: int) -> str:
        return '<|im_end|>' if idx == 151645 else f't{idx}'

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, return_dict=False):
        return [ord(c) for c in formats.render_prompt(messages[1]['content'])]

    def decode(self, ids, skip_special_tokens=False) -> str:
        return ''.join(chr(i) for i in ids)

    def __call__(self, text: str, add_special_tokens=False):
        return {'input_ids': [ord(c) for c in text]}


class _FakeDownloadResponse:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.offset = 0
        self.read_sizes = []

    def read1(self, size: int) -> bytes:
        self.read_sizes.append(size)
        chunk = self.data[self.offset : self.offset + size]
        self.offset += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None


def test_all_shipped_configs_load_without_hardcoded_paths():
    cfg_dir = get_config_dir()
    cfg_files = sorted(cfg_dir.rglob('*.json'))
    assert len(cfg_files) >= 6
    for path in cfg_files:
        raw = path.read_text(encoding='utf-8')
        for forbidden in ('/content/', 'mydrive', 'project1', 'rclone', 'P1_'):
            assert forbidden not in raw, f'Found legacy hardcoded token {forbidden!r} in {path}'
        data = load_config(path.relative_to(cfg_dir).as_posix())
        assert isinstance(data, dict)


def test_stage_requirements_cover_auto_data_prep():
    for name in ('eval.txt', 'train.txt', 'rl.txt'):
        raw = (REQUIREMENTS_DIR / name).read_text(encoding='utf-8').lower()
        assert 'pandas' in raw and 'pyarrow' in raw, f'{name} must include pandas & pyarrow for auto data prep'


def test_pinned_download_is_chunked_bounded_and_preserves_valid_bytes(tmp_path, monkeypatch):
    valid = b'pinned dataset bytes'
    valid_response = _FakeDownloadResponse(valid)
    oversized_response = _FakeDownloadResponse(valid + b'!')
    responses = iter((valid_response, oversized_response))
    monkeypatch.setattr(dataset_download.urllib.request, 'urlopen', lambda *args, **kwargs: next(responses))
    body_path, error_path = tmp_path / 'body', tmp_path / 'error'

    dataset_download._download_to_file('unused', 'test', prepare_data.sha256_bytes(valid),
                                       len(valid), 1, body_path, error_path)
    assert body_path.read_bytes() == valid
    assert not error_path.exists()
    assert all(0 < size <= dataset_download.DOWNLOAD_CHUNK_BYTES for size in valid_response.read_sizes)

    dataset_download._download_to_file('unused', 'test', prepare_data.sha256_bytes(valid + b'!'),
                                       len(valid), 1, body_path, error_path)
    assert 'byte limit' in error_path.read_text(encoding='utf-8')
    assert oversized_response.offset == len(valid) + 1


def _slow_download_worker(*args):
    import os
    import time
    from pathlib import Path

    Path(os.environ['TEST_DOWNLOAD_WORKER_READY']).touch()
    time.sleep(30)


def test_pinned_download_enforces_deadline_while_worker_is_blocked(tmp_path, monkeypatch):
    import time

    ready = tmp_path / 'download-worker-ready'
    monkeypatch.setenv('TEST_DOWNLOAD_WORKER_READY', str(ready))
    monkeypatch.setattr(dataset_download, '_download_to_file', _slow_download_worker)
    monkeypatch.setattr(dataset_download, 'DOWNLOAD_DEADLINE_SECONDS', 5)
    spec = {
        'repo': 'owner/dataset',
        'revision': 'a' * 40,
        'file': 'data.jsonl',
        'sha256': prepare_data.sha256_bytes(b'late'),
    }

    started = time.monotonic()
    with pytest.raises(RuntimeError, match='deadline'):
        prepare_data.download_pinned(spec)
    assert ready.is_file()
    assert time.monotonic() - started < 15


def test_pinned_download_spawn_verifies_digest(tmp_path, monkeypatch):
    spec = {'repo': 'owner/dataset', 'revision': 'a' * 40, 'file': 'data.jsonl'}
    path = tmp_path / 'datasets' / spec['repo'] / 'resolve' / spec['revision'] / spec['file']
    path.parent.mkdir(parents=True)
    payload = b'{"answer":"4"}\n'
    path.write_bytes(payload)
    monkeypatch.setenv('HF_ENDPOINT', tmp_path.as_uri())

    assert prepare_data.download_pinned({**spec, 'sha256': prepare_data.sha256_bytes(payload)}) == payload
    with pytest.raises(RuntimeError, match='sha256 .* != pinned'):
        prepare_data.download_pinned({**spec, 'sha256': '0' * 64})


def test_dtype_kwarg_adapts_to_transformers_version(monkeypatch):
    monkeypatch.setitem(sys.modules, 'transformers', types.SimpleNamespace(__version__='4.48.2'))
    assert models.dtype_kwarg('bf16') == {'torch_dtype': 'bf16'}

    monkeypatch.setitem(sys.modules, 'transformers', types.SimpleNamespace(__version__='5.20.2'))
    assert models.dtype_kwarg('bf16') == {'dtype': 'bf16'}


def test_grader_missing_math_verify_surfaces_import_error(monkeypatch):
    real_import_module = importlib.import_module

    def _block_mv(name, *args, **kwargs):
        if name == 'math_verify' or name.startswith('math_verify.'):
            raise ImportError('blocked for test')
        return real_import_module(name, *args, **kwargs)

    monkeypatch.setattr(importlib, 'import_module', _block_mv)
    with pytest.raises(ImportError, match='math-verify'):
        grading.Grader(workers=1)


def test_qfft_and_sft_encoding_invariants():
    tok = _FakeTokenizer()
    response = formats.canonical_response('Wait, check 2+2=4.', r'Therefore \boxed{4}.')
    qfft = formats.encode(tok, 'qfft', 'What is 2+2?', response, max_length=4096)
    sft = formats.encode(tok, 'sft', 'What is 2+2?', response, max_length=4096)

    assert qfft['prompt_tokens'] == 0
    assert qfft['input_ids'] == qfft['labels']
    assert qfft['input_ids'][-1] != 151645

    assert sft['labels'][: sft['prompt_tokens']] == [-100] * sft['prompt_tokens']
    assert sft['labels'][sft['prompt_tokens'] : -1] == qfft['labels']
    assert sft['labels'][-1] == 151645
    assert sft['supervised_tokens'] == qfft['supervised_tokens'] + 1


def test_qfft_truncation_behavior():
    tok = _FakeTokenizer()
    response = formats.canonical_response('a' * 50, 'b' * 10)
    with pytest.raises(OverflowError):
        formats.encode(tok, 'qfft', 'q', response, max_length=20, truncate=False)
    trunc = formats.encode(tok, 'qfft', 'q', response, max_length=20, truncate=True)
    assert len(trunc['input_ids']) == 20
    assert trunc['truncated_tokens'] == len(response) - 20


def test_final_segment_and_box_extraction():
    text = r'Try \boxed{999} first.' + formats.ANSWER_SEP + r'Correct is \boxed{\frac{1}{2}}.'
    assert formats.final_segment(text) == r'Correct is \boxed{\frac{1}{2}}.'
    assert grading.boxed_contents(formats.final_segment(text)) == [r'\frac{1}{2}']
    assert grading.boxed_contents(r'\boxed{outer \fbox{inner} tail}') == [
        r'outer \fbox{inner} tail', 'inner',
    ]
    assert formats.final_segment('No separator here', strict=True) == ''
    assert grading.last_box_without_final_tag(r'Draft \boxed{1} final \boxed{2}') == '<|im_start|>answer\n\\boxed{2}'

    with pytest.raises(grading.BoxExtractionLimitError, match='more than 256 box markers'):
        grading.boxed_contents(r'\boxed{' * (grading.MAX_BOX_MARKERS + 1))


def test_grade_task_runs_last_box_fallback_inside_worker(monkeypatch):
    errors = types.ModuleType('math_verify.errors')
    errors.TimeoutException = type('TimeoutException', (Exception,), {})
    math_verify = types.ModuleType('math_verify')
    math_verify.__path__ = []
    math_verify.errors = errors
    monkeypatch.setitem(sys.modules, 'math_verify', math_verify)
    monkeypatch.setitem(sys.modules, 'math_verify.errors', errors)
    monkeypatch.setattr(grading, '_math_verify', lambda: math_verify)

    raw = r'Draft \boxed{1} final \boxed{2}'
    calls = []

    def _grade(text, reference, inner_timeout, strict=False):
        calls.append((text, reference, inner_timeout, strict))
        if text == raw:
            return {'status': 'no_answer', 'how': 'missing_answer_tag', 'pred': None}
        return {'status': 'correct', 'how': 'last_box', 'pred': '2'}

    monkeypatch.setattr(grading, 'grade_text', _grade)
    result = grading._grade_task((raw, '2', 5.0, True, True))

    assert result == {'status': 'correct', 'how': 'last_box_fallback', 'pred': '2'}
    assert calls == [
        (raw, '2', 5.0, True),
        ('<|im_start|>answer\n\\boxed{2}', '2', 5.0, True),
    ]


def test_math_verify_grading_edge_cases():
    pytest.importorskip('math_verify')
    ok = grading.grade_text(r'Wrong \boxed{1}' + formats.ANSWER_SEP + r'Final \boxed{\frac{2}{4}}', '0.5')
    assert ok['status'] == 'correct'

    wrong = grading.grade_text(formats.ANSWER_SEP + r'\boxed{42}', '43')
    assert wrong['status'] == 'wrong'

    strict_missing = grading.grade_text(r'No answer tag \boxed{42}', '42', strict=True)
    assert strict_missing['status'] == 'no_answer' and strict_missing['how'] == 'missing_answer_tag'


def test_metrics_pass_at_k_and_paired_bootstrap():
    assert metrics.pass_at_k(16, 0, 1) == 0.0
    assert metrics.pass_at_k(16, 16, 1) == 1.0
    assert abs(metrics.pass_at_k(4, 2, 1) - 0.5) < 1e-12
    assert abs(metrics.pass_at_k(4, 2, 2) - (1 - 1 / 6)) < 1e-12

    paired = metrics.paired_bootstrap([1.0, 1.0, 0.5, 0.5] * 5, [0.5, 0.5, 0.5, 0.5] * 5, iters=500, seed=0)
    assert paired['diff'] > 0 and paired['ci95'][0] > 0


def test_decontamination_detects_exact_and_near_duplicates():
    q = 'Find the sum of all positive integers n such that n squared plus 12n minus 2007 is a perfect square.'
    flags = decontam.find_flags([('train/1', q)], [('math500/1', q + ' ')])
    assert len(flags) == 1 and flags[0]['train_id'] == 'train/1'


def test_cli_doctor_runs_cleanly(capsys):
    rc = cli.main(['doctor'])
    out = capsys.readouterr().out
    assert rc == 0
    assert '[ok] eval.json' in out
    assert '[ok] train/qfft_r1.json' in out
    assert '[ok] grpo/mmr_dr50.json' in out


def test_end_to_end_fake_eval_and_score(tmp_path, monkeypatch):
    pytest.importorskip('math_verify')
    data_dir = tmp_path / 'data'
    out_dir = tmp_path / 'outputs'
    monkeypatch.setenv('MATH_POSTTRAIN_DATA_DIR', str(data_dir))
    monkeypatch.setenv('MATH_POSTTRAIN_OUTPUT_DIR', str(out_dir))

    bench_dir = data_dir / 'benchmarks'
    write_jsonl(bench_dir / 'aime24.jsonl', [
        {'sample_id': 'aime24/00', 'problem': 'What is 6 * 7?', 'answer': '42'},
        {'sample_id': 'aime24/01', 'problem': 'What is 10 + 5?', 'answer': '15'},
    ])
    write_jsonl(bench_dir / 'math500.jsonl', [
        {'sample_id': 'math500/00', 'problem': 'Simplify 2/4.', 'answer': '0.5', 'level': 1},
    ])

    assert cli.main(['generate', '--model', 'base', '--tag', 'demo', '--suite', 'smoke', '--engine', 'fake']) == 0
    assert cli.main(['score', '--tags', 'demo', '--workers', '1']) == 0

    results = read_json(out_dir / 'evals' / 'results.json')
    assert results['results']['demo']['math500']['mean_at_n'] == 1.0
    assert results['results']['demo']['aime24']['mean_at_n'] == 0.5
    assert 'status_counts' in results['results']['demo']['aime24']
    assert 'how_counts' in results['results']['demo']['aime24']
    assert (out_dir / 'evals' / 'results.md').is_file()


def test_score_rejects_results_symlink_without_changing_target(tmp_path, monkeypatch):
    bench_dir = tmp_path / 'benchmarks'
    evals_root = tmp_path / 'imported_evals'
    write_jsonl(bench_dir / 'math500.jsonl', [
        {'sample_id': 'math500/00', 'problem': '2+2', 'answer': '4', 'level': 1},
    ])
    evals_root.mkdir()
    target = tmp_path / 'operator_file'
    target.write_text('keep me', encoding='utf-8')
    try:
        (evals_root / 'results.md').symlink_to(target)
    except (NotImplementedError, OSError):
        pytest.skip('symbolic links are unavailable')

    class _StubGrader:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    monkeypatch.setattr(score, 'Grader', _StubGrader)
    monkeypatch.setattr(sys, 'argv', [
        'math-posttrain score', '--evals-root', str(evals_root), '--bench-dir', str(bench_dir),
        '--tags', 'demo', '--benchmarks', 'math500',
    ])
    with pytest.raises(RuntimeError, match='single-link regular file'):
        score.main()
    assert target.read_text(encoding='utf-8') == 'keep me'


def test_secure_output_writers_preserve_regular_file_behavior(tmp_path):
    text_path = tmp_path / 'report.txt'
    write_text_atomic(text_path, 'first')
    write_text_atomic(text_path, 'second')
    assert text_path.read_text(encoding='utf-8') == 'second'

    json_path = tmp_path / 'record.json'
    write_json(json_path, {'value': 1})
    write_json(json_path, {'value': 2})
    assert read_json(json_path) == {'value': 2}

    jsonl_path = tmp_path / 'rows.jsonl'
    write_jsonl(jsonl_path, [{'value': 1}])
    write_jsonl(jsonl_path, [{'value': 2}])
    assert read_jsonl(jsonl_path, tolerate_torn_tail=False) == [{'value': 2}]

    append_path = tmp_path / 'append.jsonl'
    append_path.write_bytes(b'{"value": 1}\n{"torn":')
    with JsonlAppender(append_path, fsync_seconds=0) as appender:
        appender.write({'value': 2})
    assert read_jsonl(append_path, tolerate_torn_tail=False) == [{'value': 1}, {'value': 2}]


def test_jsonl_appender_rejects_symlink_without_changing_target(tmp_path):
    target = tmp_path / 'operator_file.jsonl'
    target.write_text('{"keep": true}\n', encoding='utf-8')
    link = tmp_path / 'journal.jsonl'
    try:
        link.symlink_to(target)
    except (NotImplementedError, OSError):
        pytest.skip('symbolic links are unavailable')

    with pytest.raises(RuntimeError, match='single-link regular file'):
        JsonlAppender(link)
    assert target.read_text(encoding='utf-8') == '{"keep": true}\n'

    directory = tmp_path / 'not_a_regular_file'
    directory.mkdir()
    with pytest.raises(RuntimeError, match='single-link regular file'):
        write_text_atomic(directory, 'replacement')
    with pytest.raises(RuntimeError, match='single-link regular file'):
        JsonlAppender(directory)


def test_select_clean_rl_pool_cross_batch_invariant_and_shortfall():
    contaminated_q1 = (
        'Find the sum of all positive integers n such that n squared plus 12n minus 2007 is a perfect square.'
    )
    contaminated_q2 = (
        'Let triangle ABC have side lengths thirteen fourteen and fifteen and compute the area of its inscribed circle.'
    )
    benchmarks = {'math500': [('math500/0', contaminated_q1), ('math500/1', contaminated_q2)]}
    stream = [
        {'sample_id': 's/0', 'problem': contaminated_q1, 'answer': '1'},
        {'sample_id': 's/1', 'problem': '', 'answer': '2'},
        {'sample_id': 's/2', 'problem': 'Compute the integer value of three plus four plus five.', 'answer': '12'},
        {'sample_id': 's/3', 'problem': 'Compute the integer value of three plus four plus five.', 'answer': '12'},
        {'sample_id': 's/4', 'problem': contaminated_q2, 'answer': '1'},
        {'sample_id': 's/5', 'problem': 'Evaluate the product of seven and eleven minus three.', 'answer': '74'},
        {'sample_id': 's/6', 'problem': 'Determine the remainder when nineteen is divided by five.', 'answer': '4'},
        {'sample_id': 's/7', 'problem': 'Find the greatest common divisor of thirty six and forty eight.', 'answer': '12'},
    ]
    rows_b2, stats_b2 = prepare_data.select_clean_rl_pool(stream, benchmarks, limit=3, batch_size=2)
    rows_b7, stats_b7 = prepare_data.select_clean_rl_pool(stream, benchmarks, limit=3, batch_size=7)

    assert [r['sample_id'] for r in rows_b2] == ['s/2', 's/5', 's/6']
    assert rows_b2 == rows_b7
    assert stats_b2 == stats_b7
    assert stats_b2['dropped_contaminated'] == 2
    assert stats_b2['deduped_in_pool'] == 1
    assert stats_b2['skipped_empty'] == 1
    assert stats_b2['scanned_candidates'] == 5

    with pytest.raises(RuntimeError, match='shortfall'):
        prepare_data.select_clean_rl_pool(stream, benchmarks, limit=5, batch_size=2)


def test_multi_box_how_pred_and_majority_clustering(tmp_path):
    pytest.importorskip('math_verify')
    res = grading.grade_text(formats.ANSWER_SEP + r'The roots are \boxed{4} and \boxed{5}.', '4, 5')
    assert res['status'] == 'correct'
    assert res['how'] == 'multi_box'
    assert res['pred'] == '4, 5'

    out_dir = tmp_path / 'eval_multi'
    raw_rows = [
        {'sample_id': 'p/0', 'draw': 0, 'text': formats.ANSWER_SEP + r'\boxed{4} and \boxed{5}', 'tokens': 20, 'finish_reason': 'stop'},
        {'sample_id': 'p/0', 'draw': 1, 'text': formats.ANSWER_SEP + r'\boxed{4} and \boxed{5}', 'tokens': 22, 'finish_reason': 'stop'},
        {'sample_id': 'p/0', 'draw': 2, 'text': formats.ANSWER_SEP + r'\boxed{9}', 'tokens': 18, 'finish_reason': 'stop'},
    ]
    write_jsonl(out_dir / 'raw.jsonl', raw_rows)
    rows = {'p/0': {'sample_id': 'p/0', 'problem': 'Find roots', 'answer': '4, 5'}}
    with grading.Grader(workers=1) as grader:
        summary = score.score_one(grader, out_dir, rows, require_gradable=True)
    assert summary['maj_at_n'] == 1.0
    assert summary['how_counts']['multi_box'] == 2
    assert summary['status_counts']['correct'] == 2
    assert summary['status_counts']['wrong'] == 1


def test_long_prediction_display_does_not_change_majority_clustering(tmp_path, monkeypatch):
    pytest.importorskip('math_verify')

    class Verifier:
        LatexExtractionConfig = staticmethod(dict)

        def parse(self, text, **kwargs):
            return [text]

        def verify(self, gold, prediction, **kwargs):
            return gold == prediction

    monkeypatch.setattr(grading, '_math_verify', Verifier)
    shared_prefix = 'x' * 500
    correct_answer = shared_prefix + '4'
    wrong_answer = shared_prefix + '5'
    correct = grading.grade_text(formats.ANSWER_SEP + rf'\boxed{{{correct_answer}}}', correct_answer)
    wrong = grading.grade_text(formats.ANSWER_SEP + rf'\boxed{{{wrong_answer}}}', correct_answer)

    assert correct['status'] == 'correct'
    assert wrong['status'] == 'wrong'
    assert correct['pred'] == wrong['pred'] == shared_prefix
    assert correct['pred_full'] == correct_answer
    assert wrong['pred_full'] == wrong_answer

    class StaticGrader:
        def grade_many(self, items, strict=False):
            return [correct, wrong, wrong]

        def equivalent_many(self, pairs):
            return [a == b for a, b in pairs]

        def majority_cluster(self, predictions):
            self.predictions = predictions
            return grading.Grader.majority_cluster(self, predictions)

    out_dir = tmp_path / 'eval_long_predictions'
    write_jsonl(out_dir / 'raw.jsonl', [
        {
            'sample_id': 'p/0', 'draw': draw, 'text': answer,
            'tokens': 20, 'finish_reason': 'stop',
        }
        for draw, answer in enumerate((correct_answer, wrong_answer, wrong_answer))
    ])
    rows = {'p/0': {'sample_id': 'p/0', 'problem': 'Choose the answer', 'answer': correct_answer}}
    grader = StaticGrader()
    summary = score.score_one(grader, out_dir, rows, require_gradable=True)

    assert grader.predictions == [correct_answer, wrong_answer, wrong_answer]
    assert summary['maj_at_n'] == 0.0
    scored = read_jsonl(out_dir / 'scored.jsonl')
    assert {row['pred'] for row in scored} == {shared_prefix}
    assert [row['pred_full'] for row in scored] == [correct_answer, wrong_answer, wrong_answer]


def test_majority_merges_all_draws_before_choosing_plurality(tmp_path):
    pytest.importorskip('math_verify')
    wrong = ['2'] * 3 + ['3', '4', '5', '6', '7', '8', '9', '10', '11']
    correct = ['1', r'\frac{2}{2}', r'\frac{3}{3}', '1.0']
    write_jsonl(tmp_path / 'raw.jsonl', [
        {'sample_id': 'p/0', 'draw': draw, 'text': rf'\boxed{{{answer}}}',
         'tokens': 10, 'finish_reason': 'stop'}
        for draw, answer in enumerate(wrong + correct)
    ])
    rows = {'p/0': {'sample_id': 'p/0', 'answer': '1', 'problem': 'Evaluate 1'}}

    with grading.Grader(workers=1) as grader:
        summary = score.score_one(grader, tmp_path, rows, require_gradable=True)

    assert summary['status_counts'] == {'correct': 4, 'wrong': 12}
    assert summary['maj_at_n'] == 1.0


def test_equivalence_worker_distinguishes_failure_from_non_equivalence(monkeypatch):
    pytest.importorskip('math_verify')
    from math_verify.errors import TimeoutException

    assert grading._equiv_task(('4', '5', 5)) is False
    assert grading._equiv_task((r'\frac{1}{2}', '0.5', 5)) is True

    class Verifier:
        LatexExtractionConfig = staticmethod(dict)
        error = TimeoutException()

        def parse(self, _text, *, raise_on_error, **_kwargs):
            assert raise_on_error
            return [1]

        def verify(self, _a, _b, *, raise_on_error, **_kwargs):
            assert raise_on_error
            raise self.error

    verifier = Verifier()
    monkeypatch.setattr(grading, '_math_verify', lambda: verifier)
    assert grading._equiv_task(('4', '5', 5)) == 'Math-Verify comparison timed out'
    verifier.error = ValueError('comparison failed')
    assert grading._equiv_task(('4', '5', 5)) == 'ValueError: comparison failed'


@pytest.mark.parametrize('require_gradable', [False, True])
def test_majority_worker_timeout_invalidates_summary_but_preserves_draw_cache(tmp_path, require_gradable):
    class GraderWithoutPool(grading.Grader):
        inner_timeout = 5
        timed_out = True

        def __init__(self):
            self.grade_calls = 0

        def grade_many(self, items, strict=False):
            self.grade_calls += 1
            return [{'status': 'correct' if text == answer else 'wrong', 'pred_full': text}
                    for text, answer in items]

        def _map(self, _func, payloads, on_timeout):
            assert len(payloads) == 1
            return [on_timeout if self.timed_out else False]

    grader = GraderWithoutPool()
    write_jsonl(tmp_path / 'raw.jsonl', [
        {'sample_id': 'p/0', 'draw': draw, 'text': text, 'tokens': 10, 'finish_reason': 'stop'}
        for draw, text in enumerate(('4', '5', '5'))
    ])
    summary_path = tmp_path / 'summary.json'
    failure_path = tmp_path / 'score_failure.json'
    write_json(summary_path, {'maj_at_n': 1.0})
    rows = {'p/0': {'sample_id': 'p/0', 'answer': '4', 'problem': '2+2'}}

    with pytest.raises(grading.EquivalenceError, match=r'maj@n failed for p/0.*worker timed out'):
        score.score_one(grader, tmp_path, rows, require_gradable=require_gradable)
    assert not summary_path.exists()
    assert len(read_jsonl(tmp_path / 'scored.jsonl')) == 3
    failure = read_json(failure_path)
    assert failure['phase'] == 'majority_equivalence'
    assert failure['sample_id'] == 'p/0'

    grader.timed_out = False
    recovered = score.score_one(grader, tmp_path, rows, require_gradable=require_gradable)
    assert recovered['maj_at_n'] == 0.0
    assert grader.grade_calls == 1
    assert not failure_path.exists()


def test_score_cli_invalidates_aggregate_after_majority_failure(tmp_path, monkeypatch):
    pytest.importorskip('math_verify')
    bench_dir = tmp_path / 'benchmarks'
    evals = tmp_path / 'evals'
    report_dir = tmp_path / 'reports'
    out_dir = evals / 'demo' / 'math500'
    write_jsonl(bench_dir / 'math500.jsonl', [
        {'sample_id': 'p/0', 'problem': '2+2', 'answer': '4'},
    ])
    write_jsonl(out_dir / 'raw.jsonl', [
        {'sample_id': 'p/0', 'draw': draw, 'text': rf'\boxed{{{answer}}}',
         'tokens': 10, 'finish_reason': 'stop'}
        for draw, answer in enumerate(('4', '5'))
    ])

    class GraderWithInjectedFailure(grading.Grader):
        failing = False

        def equivalent_many(self, pairs):
            if self.failing:
                raise grading.EquivalenceError('comparison worker timed out')
            return super().equivalent_many(pairs)

    monkeypatch.setattr(score, 'Grader', GraderWithInjectedFailure)
    monkeypatch.setattr(sys, 'argv', [
        'score', '--tags', 'demo', '--benchmarks', 'math500', '--workers', '1',
        '--evals-root', str(evals), '--bench-dir', str(bench_dir), '--report-dir', str(report_dir),
        '--require-gradable',
    ])
    score.main()
    report = report_dir / 'results.json'
    assert read_json(report)['results']['demo']['math500']['maj_at_n'] == 1.0
    assert (report_dir / 'results.md').is_file()
    write_jsonl(report_dir / 'per_problem_pairs.jsonl', [{'old': True}])

    GraderWithInjectedFailure.failing = True
    with pytest.raises(grading.EquivalenceError, match='maj@n failed for p/0'):
        score.main()
    assert not list(report_dir.iterdir())
    assert not (out_dir / 'summary.json').exists()
    assert read_json(out_dir / 'score_failure.json')['phase'] == 'majority_equivalence'

    GraderWithInjectedFailure.failing = False
    score.main()
    assert read_json(report)['results']['demo']['math500']['maj_at_n'] == 1.0
    assert not (out_dir / 'score_failure.json').exists()


def test_score_benchmark_hash_mismatch_and_cache_invalidation(tmp_path):
    pytest.importorskip('math_verify')
    # Layer 1: formal identity with benchmark_sha256 rejects modified benchmark file
    bench_path = tmp_path / 'math500.jsonl'
    write_jsonl(bench_path, [{'sample_id': 'm/0', 'problem': '2+2', 'answer': '4'}])
    orig_sha = sha256_file(bench_path)
    out_dir = tmp_path / 'formal'
    write_json(out_dir / 'identity.json', {
        'protocol': {
            'model': 'base',
            'resolved_model': {'engine': 'fake', 'spec': 'base'},
            'prompt_tokenizer': {'engine': 'fake'},
            'vllm_tokenizer': {'engine': 'fake'},
            'benchmark': 'math500',
            'benchmark_sha256': orig_sha,
            'n': 1,
            'limit': None,
        },
    })
    write_jsonl(out_dir / 'raw.jsonl', [
        {'sample_id': 'm/0', 'draw': 0, 'text': formats.ANSWER_SEP + r'\boxed{4}', 'tokens': 10, 'finish_reason': 'stop'},
    ])
    with grading.Grader(workers=1) as grader:
        s1 = score.score_one(grader, out_dir, {'m/0': {'sample_id': 'm/0', 'answer': '4'}}, benchmark_sha256=orig_sha)
        assert s1['mean_at_n'] == 1.0
        assert s1['legacy_identity'] is False

        write_jsonl(bench_path, [{'sample_id': 'm/0', 'problem': '2+2', 'answer': '5'}])
        new_sha = sha256_file(bench_path)
        with pytest.raises(RuntimeError, match='benchmark sha256 mismatch'):
            score.score_one(grader, out_dir, {'m/0': {'sample_id': 'm/0', 'answer': '5'}}, benchmark_sha256=new_sha)

    # Layer 2: legacy directory without benchmark_sha256 invalidates cache when reference or raw text changes
    legacy_dir = tmp_path / 'legacy'
    write_jsonl(legacy_dir / 'raw.jsonl', [
        {'sample_id': 'm/0', 'draw': 0, 'text': formats.ANSWER_SEP + r'\boxed{4}', 'tokens': 10, 'finish_reason': 'stop'},
    ])
    with grading.Grader(workers=1) as grader:
        l1 = score.score_one(grader, legacy_dir, {'m/0': {'sample_id': 'm/0', 'answer': '4'}})
        assert l1['mean_at_n'] == 1.0
        assert l1['legacy_identity'] is True

        # Reference changed 4 -> 5 without --rescore must re-grade and yield 0.0
        l2 = score.score_one(grader, legacy_dir, {'m/0': {'sample_id': 'm/0', 'answer': '5'}})
        assert l2['mean_at_n'] == 0.0

        # Raw metadata change with same text must refresh tokens & finish_reason even on cache hit
        write_jsonl(legacy_dir / 'raw.jsonl', [
            {'sample_id': 'm/0', 'draw': 0, 'text': formats.ANSWER_SEP + r'\boxed{4}', 'tokens': 99, 'finish_reason': 'length'},
        ])
        l3 = score.score_one(grader, legacy_dir, {'m/0': {'sample_id': 'm/0', 'answer': '5'}})
        assert l3['mean_tokens'] == 99
        assert l3['truncation_rate'] == 1.0


def test_default_score_rejects_ungradable_and_clears_stale_summary(tmp_path):
    class _StubGrader:
        def __init__(self, status: str):
            self.status = status

        def grade_many(self, items, strict=False):
            return [{'status': self.status, 'how': self.status} for _ in items]

        def majority_cluster(self, preds):
            return []

    out_dir = tmp_path / 'strict_fail'
    write_jsonl(out_dir / 'raw.jsonl', [
        {'sample_id': 'p/0', 'draw': 0, 'text': formats.ANSWER_SEP + r'\boxed{4}', 'tokens': 12, 'finish_reason': 'stop'},
    ])
    rows = {'p/0': {'sample_id': 'p/0', 'answer': '4'}}

    # Seed a stale passing summary first
    write_json(out_dir / 'summary.json', {'mean_at_n': 1.0})

    for bad_status in ('timeout', 'error', 'no_reference', 'ref_unparsed'):
        write_json(out_dir / 'summary.json', {'mean_at_n': 1.0})
        with pytest.raises(RuntimeError, match='unscorable'):
            score.score_one(_StubGrader(bad_status), out_dir, rows, rescore=True)
        assert not (out_dir / 'summary.json').exists()
        assert (out_dir / 'scored.jsonl').is_file()
        failure = read_json(out_dir / 'score_failure.json')
        assert failure['status_counts'][bad_status] == 1

    # Legitimate no_answer is gradable and succeeds
    ok = score.score_one(_StubGrader('no_answer'), out_dir, rows, rescore=True, require_gradable=True)
    assert ok['status_counts']['no_answer'] == 1
    assert not (out_dir / 'score_failure.json').exists()


def test_generate_rejects_resuming_into_legacy_identity_raw(tmp_path, monkeypatch):
    bench_dir = tmp_path / 'bench'
    evals_root = tmp_path / 'evals'
    write_jsonl(bench_dir / 'math500.jsonl', [{'sample_id': 'm/0', 'problem': '2+2', 'answer': '4'}])
    out_dir = evals_root / 'old_tag' / 'math500'
    write_json(out_dir / 'identity.json', {'protocol': {'model': 'base', 'benchmark': 'math500', 'n': 1}})
    write_jsonl(out_dir / 'raw.jsonl', [{'sample_id': 'm/0', 'draw': 0, 'text': 'old', 'tokens': 5, 'finish_reason': 'stop'}])

    with pytest.raises(RuntimeError, match='legacy identity'):
        cli.main([
            'generate', '--model', 'base', '--tag', 'old_tag', '--suite', 'smoke',
            '--benchmarks', 'math500', '--bench-dir', str(bench_dir), '--evals-root', str(evals_root),
            '--engine', 'fake',
        ])


def test_run_eval_sh_aligns_custom_dirs_and_rejects_conflicting_flags(tmp_path, bash_executable):
    pytest.importorskip('math_verify')
    bash = bash_executable
    if not bash:
        pytest.skip('bash not available')

    bench_dir = tmp_path / 'custom_bench'
    evals_root = tmp_path / 'custom_evals'
    write_jsonl(bench_dir / 'math500.jsonl', [{'sample_id': 'math500/00', 'problem': '2+2', 'answer': '4', 'level': 1}])
    write_jsonl(bench_dir / 'aime24.jsonl', [{'sample_id': 'aime24/00', 'problem': '3*7', 'answer': '21'}])

    env = dict(**__import__('os').environ, PYTHON=sys.executable)
    res = subprocess.run(
        [
            bash, str(ROOT / 'scripts' / 'run_eval.sh'), 'base', 'aligned_tag', 'smoke',
            '--engine', 'fake', '--bench-dir', str(bench_dir), '--evals-root', str(evals_root),
            '--benchmarks', 'math500',
        ],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120,
    )
    assert res.returncode == 0, res.stderr + '\n' + res.stdout
    results = read_json(evals_root / 'results.json')
    assert list(results['results']['aligned_tag'].keys()) == ['math500']
    assert results['results']['aligned_tag']['math500']['mean_at_n'] == 1.0

    # Conflicting / duplicate flags rejected
    bad = subprocess.run(
        [
            bash, str(ROOT / 'scripts' / 'run_eval.sh'), 'base', 'aligned_tag', 'smoke',
            '--engine', 'fake', '--tag', 'other_tag',
        ],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=60,
    )
    assert bad.returncode != 0


def test_verify_results_ledger_passes_and_rejects_tampering(bash_executable):
    import copy
    from math_posttrain import verify_results

    ledger = read_json(verify_results.DEFAULT_LEDGER)
    res = verify_results.verify_ledger(ledger)
    assert abs(res['models']['qfft_r1']['competition'] - 0.33625) < 1e-4
    assert abs(res['models']['base']['competition'] - 0.260625) < 1e-4
    assert len(res['comparisons']) == 11

    # Missing problem
    bad_missing = copy.deepcopy(ledger)
    bad_missing['models']['base']['benchmarks']['aime24']['correct_counts'].pop()
    with pytest.raises(ValueError, match='correct_counts length'):
        verify_results.verify_ledger(bad_missing)

    # Duplicate sample_id
    bad_dup = copy.deepcopy(ledger)
    bad_dup['benchmarks']['aime24']['sample_ids'][1] = bad_dup['benchmarks']['aime24']['sample_ids'][0]
    with pytest.raises(ValueError, match='duplicate sample_ids'):
        verify_results.verify_ledger(bad_dup)

    # Denominator mismatch
    bad_denom = copy.deepcopy(ledger)
    bad_denom['models']['base']['benchmarks']['aime24']['n'] = 8
    with pytest.raises(ValueError, match='denominator mismatch'):
        verify_results.verify_ledger(bad_denom)

    # Metric drift
    bad_drift = copy.deepcopy(ledger)
    bad_drift['models']['qfft_r1']['benchmarks']['aime24']['mean_at_n'] = 0.99
    with pytest.raises(ValueError, match='recomputed mean_at_n'):
        verify_results.verify_ledger(bad_drift)

    # Missing required model/benchmark coverage
    bad_cov = copy.deepcopy(ledger)
    del bad_cov['models']['base']['benchmarks']['math500']
    with pytest.raises(ValueError, match='missing required benchmarks'):
        verify_results.verify_ledger(bad_cov)

    # Missing required paired comparisons
    bad_pairs = copy.deepcopy(ledger)
    bad_pairs['expected_comparisons'] = []
    with pytest.raises(ValueError, match='missing required paired comparisons'):
        verify_results.verify_ledger(bad_pairs)

    # Tampered sample_id identity
    bad_sid = copy.deepcopy(ledger)
    bad_sid['benchmarks']['math500']['sample_ids'][0] = 'math500/test/99999'
    with pytest.raises(ValueError, match='sample_ids sha256 mismatch'):
        verify_results.verify_ledger(bad_sid)

    # Non-finite metric ("nan")
    bad_nan = copy.deepcopy(ledger)
    bad_nan['models']['base']['benchmarks']['math500']['mean_at_n'] = 'nan'
    with pytest.raises(ValueError, match='non-finite'):
        verify_results.verify_ledger(bad_nan)

    # Custom MATH_POSTTRAIN_CONFIG_DIR suite resolution in run_eval.sh
    bash = bash_executable
    if bash:
        pytest.importorskip('math_verify')
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tdp = __import__('pathlib').Path(td)
            cfg_dir = tdp / 'configs'
            eval_cfg = read_json(ROOT / 'configs' / 'eval.json')
            eval_cfg['eval']['suites']['smoke'] = {'math500': {'n': 1, 'limit': 1, 'max_tokens': 2048}}
            write_json(cfg_dir / 'eval.json', eval_cfg)
            bdir = tdp / 'data' / 'benchmarks'
            edir = tdp / 'outputs' / 'evals'
            write_jsonl(bdir / 'math500.jsonl', [{'sample_id': 'math500/00', 'problem': '2+2', 'answer': '4', 'level': 1}])
            env = dict(
                **__import__('os').environ,
                PYTHON=sys.executable,
                MATH_POSTTRAIN_CONFIG_DIR=str(cfg_dir),
                MATH_POSTTRAIN_DATA_DIR=str(tdp / 'data'),
                MATH_POSTTRAIN_OUTPUT_DIR=str(tdp / 'outputs'),
            )
            r = subprocess.run(
                [bash, str(ROOT / 'scripts' / 'run_eval.sh'), 'base', 'cfg_suite_tag', 'smoke', '--engine', 'fake'],
                cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120,
            )
            assert r.returncode == 0, r.stderr + '\n' + r.stdout
            res_json = read_json(edir / 'results.json')
            assert list(res_json['results']['cfg_suite_tag'].keys()) == ['math500']


def test_model_identity_detects_same_size_weight_swap_and_hf_snapshot(tmp_path):
    from math_posttrain import generate

    snap_dir = tmp_path / 'hub' / 'models--owner--demo' / 'snapshots' / 'abcdef1234567890abcdef1234567890abcdef12'
    snap_dir.mkdir(parents=True)
    (snap_dir / 'config.json').write_text('{"arch":"qwen2"}\n', encoding='utf-8')
    w = snap_dir / 'model.safetensors'
    w.write_bytes(b'AAAA')
    id1 = generate._describe_artifact('owner/demo', snap_dir, kind='model')
    assert id1['resolved_revision'] == 'abcdef1234567890abcdef1234567890abcdef12'
    assert id1['repo'] == 'owner/demo'

    # Same filename and exact same byte size, different content -> must change fingerprint
    w.write_bytes(b'BBBB')
    id2 = generate._describe_artifact('owner/demo', snap_dir, kind='model')
    assert id1['fingerprint']['weights_sha256'] != id2['fingerprint']['weights_sha256']


def test_rl_pool_rejects_duplicate_source_sample_id():
    contaminated_q = (
        'Find the sum of all positive integers n such that n squared plus 12n minus 2007 is a perfect square.'
    )
    benchmarks = {'math500': [('math500/0', contaminated_q)]}
    # Contaminated item followed by clean item with identical sample_id: both bs=1 and bs=2 must raise
    stream_bad = [
        {'sample_id': 'dup/0', 'problem': contaminated_q, 'answer': '1'},
        {'sample_id': 'dup/0', 'problem': 'Compute the integer value of three plus four plus five.', 'answer': '12'},
    ]
    for bs in (1, 2):
        with pytest.raises(ValueError, match='Duplicate source sample_id'):
            prepare_data.select_clean_rl_pool(stream_bad, benchmarks, limit=1, batch_size=bs)

    # Duplicate occurring strictly AFTER limit is already met must be ignored identically across batch sizes
    stream_after = [
        {'sample_id': 'dup/0', 'problem': 'Compute the integer value of three plus four plus five.', 'answer': '12'},
        {'sample_id': 'dup/0', 'problem': contaminated_q, 'answer': '1'},
    ]
    r1, s1 = prepare_data.select_clean_rl_pool(stream_after, benchmarks, limit=1, batch_size=1)
    r2, s2 = prepare_data.select_clean_rl_pool(stream_after, benchmarks, limit=1, batch_size=2)
    assert r1 == r2 and s1 == s2 and len(r1) == 1


def test_abbreviated_flags_missing_raw_and_per_problem_n_mismatch(tmp_path, bash_executable):
    pytest.importorskip('math_verify')
    bash = bash_executable
    bench_dir = tmp_path / 'bench'
    evals_root = tmp_path / 'evals'
    write_jsonl(bench_dir / 'math500.jsonl', [
        {'sample_id': 'm/0', 'problem': '2+2', 'answer': '4'},
        {'sample_id': 'm/1', 'problem': '3+3', 'answer': '6'},
    ])

    # Abbreviated flags rejected by generate (allow_abbrev=False) and run_eval.sh
    with pytest.raises(SystemExit):
        cli.main(['generate', '--model', 'base', '--ta=other', '--suite', 'smoke', '--engine', 'fake'])
    if bash:
        env = dict(**__import__('os').environ, PYTHON=sys.executable)
        bad = subprocess.run(
            [bash, str(ROOT / 'scripts' / 'run_eval.sh'), 'base', 'orig_tag', 'smoke', '--engine', 'fake', '--ta=other'],
            cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=60,
        )
        assert bad.returncode != 0

    # --require-gradable fails when expected raw.jsonl is missing
    with pytest.raises(FileNotFoundError, match='missing expected generations'):
        cli.main([
            'score', '--evals-root', str(evals_root), '--bench-dir', str(bench_dir),
            '--tags', 'nonexistent_tag', '--benchmarks', 'math500', '--require-gradable', '--workers', '1',
        ])

    # Paired compare rejects per-problem n swap even when sorted unique n-sets are both [1, 2]
    write_jsonl(evals_root / 'left_tag' / 'math500' / 'raw.jsonl', [
        {'sample_id': 'm/0', 'draw': 0, 'text': formats.ANSWER_SEP + r'\boxed{4}', 'tokens': 10, 'finish_reason': 'stop'},
        {'sample_id': 'm/1', 'draw': 0, 'text': formats.ANSWER_SEP + r'\boxed{6}', 'tokens': 10, 'finish_reason': 'stop'},
        {'sample_id': 'm/1', 'draw': 1, 'text': formats.ANSWER_SEP + r'\boxed{6}', 'tokens': 10, 'finish_reason': 'stop'},
    ])
    write_jsonl(evals_root / 'right_tag' / 'math500' / 'raw.jsonl', [
        {'sample_id': 'm/0', 'draw': 0, 'text': formats.ANSWER_SEP + r'\boxed{4}', 'tokens': 10, 'finish_reason': 'stop'},
        {'sample_id': 'm/0', 'draw': 1, 'text': formats.ANSWER_SEP + r'\boxed{4}', 'tokens': 10, 'finish_reason': 'stop'},
        {'sample_id': 'm/1', 'draw': 0, 'text': formats.ANSWER_SEP + r'\boxed{6}', 'tokens': 10, 'finish_reason': 'stop'},
    ])
    with pytest.raises(RuntimeError, match='mismatched per-problem sample counts'):
        cli.main([
            'score', '--evals-root', str(evals_root), '--bench-dir', str(bench_dir),
            '--tags', 'left_tag,right_tag', '--benchmarks', 'math500',
            '--compare', 'left_tag:right_tag', '--workers', '1',
        ])


def test_legacy_incomplete_rejected_and_compare_annotates_sampling_diffs(tmp_path):
    pytest.importorskip('math_verify')
    bench_dir = tmp_path / 'bench'
    bench_path = bench_dir / 'math500.jsonl'
    write_jsonl(bench_path, [
        {'sample_id': 'm/0', 'problem': '2+2', 'answer': '4'},
        {'sample_id': 'm/1', 'problem': '3+3', 'answer': '6'},
    ])
    bsha = sha256_file(bench_path)

    # Incomplete legacy directory (only 1 of 2 benchmark problems) must fail under --require-gradable
    legacy_dir = tmp_path / 'legacy_partial'
    write_jsonl(legacy_dir / 'raw.jsonl', [
        {'sample_id': 'm/0', 'draw': 0, 'text': formats.ANSWER_SEP + r'\boxed{4}', 'tokens': 10, 'finish_reason': 'stop'},
    ])
    rows = {'m/0': {'sample_id': 'm/0', 'answer': '4'}, 'm/1': {'sample_id': 'm/1', 'answer': '6'}}
    with grading.Grader(workers=1) as grader:
        with pytest.raises(RuntimeError, match='incomplete legacy evaluation'):
            score.score_one(grader, legacy_dir, rows, require_gradable=True)

    # Paired comparison annotates differing sampling temperature in protocol_notes instead of silently mixing
    evals_root = tmp_path / 'evals'
    for tag, temp in (('tag_t06', 0.6), ('tag_t00', 0.0)):
        d = evals_root / tag / 'math500'
        write_json(d / 'identity.json', {
            'protocol': {
                'model': 'base',
                'resolved_model': {'engine': 'fake', 'spec': 'base'},
                'prompt_tokenizer': {'engine': 'fake'},
                'vllm_tokenizer': {'engine': 'fake'},
                'benchmark': 'math500',
                'benchmark_sha256': bsha,
                'n': 1,
                'limit': None,
                'temperature': temp,
                'top_p': 0.95,
                'max_model_len': 32768,
                'seed': 42,
                'system_prompt': formats.SYSTEM_PROMPT,
                'engine': 'fake',
            },
        })
        write_jsonl(d / 'raw.jsonl', [
            {'sample_id': 'm/0', 'draw': 0, 'text': formats.ANSWER_SEP + r'\boxed{4}', 'tokens': 10, 'finish_reason': 'stop'},
            {'sample_id': 'm/1', 'draw': 0, 'text': formats.ANSWER_SEP + r'\boxed{6}', 'tokens': 10, 'finish_reason': 'stop'},
        ])

    assert cli.main([
        'score', '--evals-root', str(evals_root), '--bench-dir', str(bench_dir),
        '--tags', 'tag_t06,tag_t00', '--benchmarks', 'math500',
        '--compare', 'tag_t06:tag_t00', '--require-gradable', '--workers', '1',
    ]) == 0
    res = read_json(evals_root / 'results.json')
    notes = res['comparisons'][0]['protocol_notes']
    assert any('temperature differs' in n for n in notes)


def test_generate_qwen_tokenizer_compat_rejects_shuffled_and_wrong_stop_ids():
    from math_posttrain.generate import verify_qwen_tokenizer_compat

    class _Tok:
        def __init__(self, vocab_map, size=152000):
            self._id_to_tok = dict(vocab_map)
            self._tok_to_id = {v: k for k, v in vocab_map.items()}
            self._size = size

        def __len__(self):
            return self._size

        def convert_tokens_to_ids(self, tok):
            return self._tok_to_id.get(tok)

        def convert_ids_to_tokens(self, tid):
            return self._id_to_tok.get(tid)

    base_vocab = {10: 'hello', 20: 'world', 151645: '<|im_end|>', 151643: '<|endoftext|>'}
    ptok = _Tok(base_vocab)
    verify_qwen_tokenizer_compat(ptok, _Tok(base_vocab), [[10, 20]])

    # Wrong stop token ID
    bad_stop = _Tok({10: 'hello', 20: 'world', 999: '<|im_end|>', 151643: '<|endoftext|>'})
    with pytest.raises(ValueError, match='stop token'):
        verify_qwen_tokenizer_compat(ptok, bad_stop, [[10, 20]])

    # Same vocab size and same stop IDs, but shuffled normal token IDs
    shuffled = _Tok({10: 'DIFFERENT', 20: 'world', 151645: '<|im_end|>', 151643: '<|endoftext|>'})
    with pytest.raises(ValueError, match='disagrees with prompt tokenizer'):
        verify_qwen_tokenizer_compat(ptok, shuffled, [[10, 20]])


def test_generate_validates_later_prompts_and_binds_backend(tmp_path, monkeypatch):
    from math_posttrain import generate
    from math_posttrain.common import lock_directory

    model_path, tokenizer_path = tmp_path / 'model', tmp_path / 'tokenizer'
    model_path.mkdir()
    tokenizer_path.mkdir()
    evals = tmp_path / 'evals'
    vocab = {151643: '<|endoftext|>', 151645: '<|im_end|>'}

    class Tokenizer:
        def __init__(self, mismatched=False):
            self.mismatched = mismatched

        def __len__(self):
            return 152000

        def convert_tokens_to_ids(self, token):
            return next(key for key, name in vocab.items() if token == name)

        def convert_ids_to_tokens(self, token_id):
            return 'wrong token' if self.mismatched and token_id == 99 else vocab.get(token_id, str(token_id))

    target = Tokenizer(mismatched=True)
    transformers = types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(
        from_pretrained=lambda p: target if p == model_path else Tokenizer(),
    ))
    monkeypatch.setitem(sys.modules, 'transformers', transformers)
    monkeypatch.setattr(generate, 'resolve_model', lambda spec: model_path)
    monkeypatch.setattr(generate, 'resolve_tokenizer', lambda spec: tokenizer_path)
    monkeypatch.setattr(generate, 'prompt_ids', lambda tokenizer, problem: [int(problem)])
    monkeypatch.setattr(generate.metadata, 'version', lambda name: '0.33.0')
    monkeypatch.setattr(generate, 'gpu_profile', lambda: {})
    for name, tokens in [('math500', [1, 2, 3]), ('aime24', [4, 5, 6, 99])]:
        write_jsonl(tmp_path / f'{name}.jsonl', [
            {'sample_id': f'{name}/{t}', 'problem': str(t), 'answer': '4'} for t in tokens
        ])
    args = [
        'generate', '--model', 'base', '--tag', 'target', '--suite', 'smoke',
        '--bench-dir', str(tmp_path), '--evals-root', str(evals),
    ]
    monkeypatch.setattr(sys, 'argv', args)
    with pytest.raises(ValueError, match='token id 99'):
        generate.main()
    assert not (evals / 'target' / 'math500' / 'identity.json').exists()

    target.mismatched = False
    calls = []

    class Engine:
        def __init__(self, model_path, max_len, seed, memory, max_num_seqs, backend):
            calls.append(backend)

        def run(self, jobs, temperature, top_p, on_finish):
            for job in jobs:
                on_finish(job, generate.FakeEngine._Out(r'\boxed{4}', 1))

    monkeypatch.setattr(generate, 'VLLMEngine', Engine)
    monkeypatch.setattr(sys, 'argv', args + ['--attention-backend', 'flash_attn'])
    generate.main()
    with lock_directory(evals / 'target', '.generation.lock', 'generation'):
        with pytest.raises(RuntimeError, match='another generation process'):
            generate.main()
    raw = evals / 'target' / 'math500' / 'raw.jsonl'
    partial = read_jsonl(raw)[:-1]
    write_jsonl(raw, partial)
    monkeypatch.setattr(sys, 'argv', args + ['--attention-backend', 'TRITON_ATTN'])
    with pytest.raises(RuntimeError, match='protocol differs'):
        generate.main()
    assert read_jsonl(raw) == partial
    assert calls == ['FLASH_ATTN']


def test_grade_checks_last_box_before_parsing_multi_box(monkeypatch):
    pytest.importorskip('math_verify')
    from math_verify.errors import TimeoutException

    class Verifier:
        LatexExtractionConfig = staticmethod(dict)

        def parse(self, text, **kwargs):
            if text == r'\boxed{5, 4}':
                raise TimeoutException()
            return [text]

        def verify(self, gold, prediction, **kwargs):
            return gold == prediction

    monkeypatch.setattr(grading, '_math_verify', Verifier)
    response = formats.ANSWER_SEP + r'\boxed{5} then \boxed{4}'
    assert grading.grade_text(response, '4') == {
        'status': 'correct', 'how': 'last_box', 'pred': '4', 'pred_full': '4',
    }
    assert grading.grade_text(response, '7') == {'status': 'timeout', 'how': 'parse_timeout'}


def test_decontamination_refuses_empty_or_modified_benchmark_cache(tmp_path, monkeypatch):
    for name in prepare_data.BENCHMARKS:
        (tmp_path / f'{name}.jsonl').touch()
    with pytest.raises(ValueError, match='normalized benchmark checksum mismatch'):
        prepare_data._ensure_benchmarks(tmp_path)

    specs = {}
    for name, spec in prepare_data.BENCHMARKS.items():
        path = tmp_path / f'{name}.jsonl'
        write_jsonl(path, [{'sample_id': f'{name}/0', 'problem': '2+2', 'answer': '4'}])
        specs[name] = {**spec, 'jsonl_sha256': sha256_file(path)}
    monkeypatch.setattr(prepare_data, 'BENCHMARKS', specs)
    assert len(prepare_data._ensure_benchmarks(tmp_path)) == 5
    write_jsonl(tmp_path / 'math500.jsonl', [{'sample_id': 'math500/0', 'problem': '2+2', 'answer': '5'}])
    with pytest.raises(ValueError, match='math500.jsonl'):
        prepare_data._ensure_benchmarks(tmp_path)


def test_normalize_answer_preserves_leading_decimal_and_latex_commands(tmp_path):
    assert grading.normalize_answer('.5') == '.5'
    assert grading.normalize_answer('5.') == '5'
    assert grading.normalize_answer('.5.') == '.5'
    assert grading.normalize_answer('0.333...') == '0.333...'
    assert grading.normalize_answer(r'\leftarrow') == r'\leftarrow'
    assert grading.normalize_answer(r'\rightarrow') == r'\rightarrow'
    assert grading.normalize_answer(r'\left(\dfrac{1}{2}\right).') == r'(\frac{1}{2})'

    pytest.importorskip('math_verify')
    assert grading.equivalent('.5', '5') is False
    assert grading.equivalent('.5', '0.5') is True

    out_dir = tmp_path / 'decimal_maj'
    write_jsonl(out_dir / 'raw.jsonl', [
        {'sample_id': 'p/0', 'draw': 0, 'text': formats.ANSWER_SEP + r'\boxed{5}', 'tokens': 10, 'finish_reason': 'stop'},
        {'sample_id': 'p/0', 'draw': 1, 'text': formats.ANSWER_SEP + r'\boxed{.5}', 'tokens': 10, 'finish_reason': 'stop'},
        {'sample_id': 'p/0', 'draw': 2, 'text': formats.ANSWER_SEP + r'\boxed{0.5}', 'tokens': 10, 'finish_reason': 'stop'},
    ])
    rows = {'p/0': {'sample_id': 'p/0', 'problem': '1/2', 'answer': '0.5'}}
    with grading.Grader(workers=1) as grader:
        summary = score.score_one(grader, out_dir, rows, require_gradable=True)
    assert summary['status_counts'] == {'correct': 2, 'wrong': 1}
    assert summary['maj_at_n'] == 1.0


def test_boxed_contents_handles_latex_newline_before_closing_brace():
    assert grading.boxed_contents(r'\boxed{1 \\}') == ['1 \\\\']
    assert grading.boxed_contents(r'\boxed{\text{a}\\}') == [r'\text{a}\\']
    assert grading.boxed_contents(r'\boxed{1 \\\}}') == [r'1 \\\}']
    assert grading.boxed_contents(r'\boxed{x} \boxed{y \\}') == ['x', 'y \\\\']
    assert grading.boxed_contents(r'\\boxed{42}') == ['42']
    assert grading.boxed_contents(r'\\\boxed{42}') == ['42']


def test_multi_box_wrong_uses_parsed_candidate_and_bounds_no_answer_pred(tmp_path):
    pytest.importorskip('math_verify')
    res = grading.grade_text(formats.ANSWER_SEP + r'\boxed{42} and \boxed{$}', '100')
    assert res['status'] == 'wrong'
    assert res['how'] == 'multi_box'
    assert res['pred_full'] == '42, $'
    assert grading.equivalent(res['pred_full'], '100') is False

    out_dir = tmp_path / 'multi_wrong_maj'
    write_jsonl(out_dir / 'raw.jsonl', [
        {'sample_id': 'p/0', 'draw': 0, 'text': formats.ANSWER_SEP + r'\boxed{42} and \boxed{$}', 'tokens': 12, 'finish_reason': 'stop'},
        {'sample_id': 'p/0', 'draw': 1, 'text': formats.ANSWER_SEP + r'\boxed{100}', 'tokens': 12, 'finish_reason': 'stop'},
        {'sample_id': 'p/0', 'draw': 2, 'text': formats.ANSWER_SEP + r'\boxed{100}', 'tokens': 12, 'finish_reason': 'stop'},
    ])
    rows = {'p/0': {'sample_id': 'p/0', 'problem': 'Evaluate 100', 'answer': '100'}}
    with grading.Grader(workers=1) as grader:
        summary = score.score_one(grader, out_dir, rows, require_gradable=True)
    assert summary['status_counts'] == {'correct': 2, 'wrong': 1}
    assert summary['maj_at_n'] == 1.0

    long_unparsed = '$' * 600
    no_ans = grading.grade_text(formats.ANSWER_SEP + rf'\boxed{{{long_unparsed}}}', '100')
    assert no_ans['status'] == 'no_answer'
    assert len(no_ans['pred']) == 500


def test_generate_deduplicates_benchmarks_and_prevalidates_all_protocols(tmp_path):
    bench_dir = tmp_path / 'bench'
    evals_root = tmp_path / 'evals'
    write_jsonl(bench_dir / 'math500.jsonl', [{'sample_id': 'm/0', 'problem': '2+2', 'answer': '4'}])
    write_jsonl(bench_dir / 'aime24.jsonl', [{'sample_id': 'a/0', 'problem': '3+3', 'answer': '6'}])

    # Duplicate --benchmarks must not write duplicate draws into raw.jsonl
    assert cli.main([
        'generate', '--model', 'base', '--tag', 'dedup', '--suite', 'smoke',
        '--benchmarks', 'math500,math500', '--bench-dir', str(bench_dir), '--evals-root', str(evals_root),
        '--engine', 'fake',
    ]) == 0
    raw = read_jsonl(evals_root / 'dedup' / 'math500' / 'raw.jsonl', tolerate_torn_tail=False)
    assert [(r['sample_id'], r['draw']) for r in raw] == [('m/0', 0)]

    # Protocol mismatch on later benchmark must not write identity.json for earlier benchmark
    write_json(evals_root / 'atomic' / 'aime24' / 'identity.json', {
        'protocol': {
            'model': 'other', 'resolved_model': {}, 'prompt_tokenizer': {}, 'vllm_tokenizer': {},
        },
    })
    with pytest.raises(RuntimeError, match='protocol differs'):
        cli.main([
            'generate', '--model', 'base', '--tag', 'atomic', '--suite', 'smoke',
            '--bench-dir', str(bench_dir), '--evals-root', str(evals_root), '--engine', 'fake',
        ])
    assert not (evals_root / 'atomic' / 'math500' / 'identity.json').exists()


def test_static_jsonl_inputs_reject_torn_tail_and_preserve_numeric_zero(tmp_path):
    import json
    from math_posttrain import grpo

    # Numeric 0 answer must not fall back to solution or be dropped
    stream = [
        {'sample_id': 'z/0', 'problem': 'Compute one minus one cleanly.', 'answer': 0, 'solution': 'Long prose'},
        {'sample_id': 'z/1', 'problem': 'Compute two minus two cleanly.', 'answer': 0},
    ]
    clean, _ = prepare_data.select_clean_rl_pool(stream, {}, limit=2)
    assert [r['reference_answer'] for r in clean] == ['0', '0']

    pool_zero = tmp_path / 'pool_zero.jsonl'
    write_jsonl(pool_zero, [{'sample_id': 'z/0', 'question': '1-1', 'answer': 0}])
    assert grpo.load_pool(pool_zero)[0]['reference_answer'] == '0'

    # Static JSONLs reject torn trailing lines instead of silently dropping records
    torn_pool = tmp_path / 'torn_pool.jsonl'
    torn_pool.write_text('{"sample_id":"a","question":"q1","reference_answer":"1"}\n{"sample_id":"b"\n', encoding='utf-8')
    with pytest.raises(json.JSONDecodeError):
        grpo.load_pool(torn_pool)

    torn_bench_dir = tmp_path / 'torn_bench'
    torn_bench_dir.mkdir()
    (torn_bench_dir / 'math500.jsonl').write_text(
        '{"sample_id":"m/0","problem":"2+2","answer":"4"}\n{"sample_id":"m/1"\n', encoding='utf-8',
    )
    with pytest.raises(json.JSONDecodeError):
        decontam.load_benchmarks(torn_bench_dir)
    with pytest.raises(json.JSONDecodeError):
        cli.main(['score', '--bench-dir', str(torn_bench_dir), '--evals-root', str(tmp_path / 'evals'), '--tags', 'demo'])


def test_cli_rejects_malformed_compare_and_nonpositive_max_steps(tmp_path, monkeypatch):
    from math_posttrain import grpo, train_sft

    bench_dir = tmp_path / 'bench'
    write_jsonl(bench_dir / 'math500.jsonl', [{'sample_id': 'm/0', 'problem': '2+2', 'answer': '4'}])
    monkeypatch.setattr(sys, 'argv', [
        'score', '--bench-dir', str(bench_dir), '--evals-root', str(tmp_path / 'evals'),
        '--tags', 'demo', '--compare', 'bad_pair_without_colon',
    ])
    with pytest.raises(SystemExit):
        score.main()

    for mod, name in ((train_sft, 'train_sft'), (grpo, 'grpo')):
        monkeypatch.setattr(sys, 'argv', [name, '--max-steps', '0'])
        with pytest.raises(SystemExit):
            mod.main()

"""Unit tests for MMR-DR-GRPO algorithm components and RL config wiring."""
from __future__ import annotations

import math
import numpy as np
import pytest

from math_posttrain.common import load_config


def test_mmr_reweight_group_penalizes_duplicates():
    from math_posttrain.mmr_grpo import reweight_group

    rewards = np.array([2.0, 2.0, 2.0], dtype=np.float32)
    # Completions 0 and 1 are identical; completion 2 is orthogonal.
    embeddings = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    order: list[int] = []
    adjusted = reweight_group(rewards, embeddings, order=order)

    assert order[0] == 0
    assert order[1] == 2  # orthogonal completion preferred over identical duplicate
    assert adjusted[2] > adjusted[1]


def test_cosine_reward_bounds():
    from math_posttrain.mmr_grpo import cosine_reward

    assert math.isclose(cosine_reward(True, 0, 16384), 1.0, rel_tol=1e-6)
    assert math.isclose(cosine_reward(True, 16384, 16384), 0.5, rel_tol=1e-6)
    assert math.isclose(cosine_reward(False, 0, 16384), 0.0, abs_tol=1e-6)
    assert math.isclose(cosine_reward(False, 16384, 16384), -0.5, rel_tol=1e-6)


def test_grpo_configs_build_cleanly(tmp_path):
    pytest.importorskip('trl')
    from math_posttrain.grpo import build_grpo_config

    for cfg_name in ('grpo/mmr_dr50.json', 'grpo/dapo_16k.json'):
        cfg = load_config(cfg_name)
        args = build_grpo_config(cfg, tmp_path / cfg['run_name'], smoke=True, max_steps=2)
        assert args.max_steps == 2
        assert args.use_vllm is False
        assert args.loss_type == cfg['loss_type']


def test_grpo_semantic_field_guard_without_trl(tmp_path):
    """Exercise semantic vs auxiliary GRPOConfig filtering even when TRL is not installed."""
    from math_posttrain.grpo import build_grpo_config

    cfg = load_config('grpo/mmr_dr50.json')

    class _FullStub:
        def __init__(
            self, output_dir=None, max_steps=None, learning_rate=None, lr_scheduler_type=None,
            lr_scheduler_kwargs=None, warmup_steps=None, per_device_train_batch_size=None,
            gradient_accumulation_steps=None, num_generations=None, max_completion_length=None,
            temperature=None, top_p=None, beta=None, epsilon=None, epsilon_high=None,
            loss_type=None, scale_rewards=None, mask_truncated_completions=None,
            num_iterations=None, disable_dropout=None, shuffle_dataset=None,
            remove_unused_columns=None, bf16=None, gradient_checkpointing=None,
            gradient_checkpointing_kwargs=None, logging_steps=None, save_strategy=None,
            save_steps=None, save_total_limit=None, seed=None, report_to=None,
            optim=None, vllm_importance_sampling_mode=None, use_vllm=None, use_cpu=None,
        ):
            self.loss_type = loss_type
            self.vllm_importance_sampling_mode = vllm_importance_sampling_mode
            self.max_steps = max_steps

    # Missing auxiliary field `log_completions` is tolerated with warning
    built = build_grpo_config(cfg, tmp_path / 'ok', smoke=True, max_steps=2, config_cls=_FullStub)
    assert built.loss_type == 'dr_grpo'
    assert built.vllm_importance_sampling_mode == 'token_mask'

    class _MissingSemanticStub:
        def __init__(
            self, output_dir=None, max_steps=None, learning_rate=None, lr_scheduler_type=None,
            lr_scheduler_kwargs=None, warmup_steps=None, per_device_train_batch_size=None,
            gradient_accumulation_steps=None, num_generations=None, max_completion_length=None,
            temperature=None, top_p=None, beta=None, epsilon=None, epsilon_high=None,
            scale_rewards=None, mask_truncated_completions=None, num_iterations=None,
            disable_dropout=None, shuffle_dataset=None, remove_unused_columns=None,
            bf16=None, gradient_checkpointing=None, gradient_checkpointing_kwargs=None,
            logging_steps=None, save_strategy=None, save_steps=None, save_total_limit=None,
            seed=None, report_to=None, optim=None, use_vllm=None, use_cpu=None,
        ):
            pass

    with pytest.raises(RuntimeError, match='loss_type'):
        build_grpo_config(cfg, tmp_path / 'bad', smoke=True, max_steps=2, config_cls=_MissingSemanticStub)


def test_resume_fails_before_model_resolution(tmp_path, monkeypatch):
    from math_posttrain import grpo, train_sft

    def _boom(*args, **kwargs):
        raise AssertionError('resolve_model must not be called when --resume has no checkpoint')

    monkeypatch.setattr(train_sft, 'resolve_model', _boom)
    monkeypatch.setattr(grpo, 'resolve_model', _boom)

    monkeypatch.setattr('sys.argv', ['train_sft', '--config', 'train/qfft_r1.json', '--out', str(tmp_path / 'sft'), '--resume'])
    with pytest.raises(FileNotFoundError, match='--resume'):
        train_sft.main()

    monkeypatch.setattr('sys.argv', ['grpo', '--config', 'grpo/mmr_dr50.json', '--out', str(tmp_path / 'rl'), '--resume'])
    with pytest.raises(FileNotFoundError, match='--resume'):
        grpo.main()


def test_final_answer_reward_excludes_timeouts_and_rejects_bad_references(tmp_path):
    from math_posttrain.common import JsonlAppender
    from math_posttrain.grpo import FinalAnswerReward

    class _Tok:
        def batch_decode(self, ids, skip_special_tokens=False):
            return [f'text_{i}' for i in range(len(ids))]

    class _StubGrader:
        def __init__(self, statuses):
            self.statuses = list(statuses)

        def grade_many(self, items, strict=False):
            if len(items) == len(self.statuses):
                return [{'status': s, 'how': s} for s in self.statuses]
            # Retry still fails
            return [{'status': 'timeout', 'how': 'timeout'} for _ in items]

    journal_path = tmp_path / 'journal.jsonl'
    with JsonlAppender(journal_path) as journal:
        reward = FinalAnswerReward(_Tok(), _StubGrader(['correct', 'wrong', 'timeout', 'error']), journal)
        out = reward(
            prompts=['p'] * 4,
            completions=[[{'content': 'a'}]] * 4,
            completion_ids=[[1]] * 4,
            reference_answer=['1', '2', '3', '4'],
        )
        assert out == [1.0, 0.0, None, None]

        bad_reward = FinalAnswerReward(_Tok(), _StubGrader(['correct', 'ref_unparsed']), journal)
        with pytest.raises(ValueError, match='ungradable reference'):
            bad_reward(
                prompts=['p'] * 2,
                completions=[[{'content': 'a'}]] * 2,
                completion_ids=[[1]] * 2,
                reference_answer=['1', 'bad'],
            )


def test_final_answer_reward_does_not_retry_box_extraction_limit(tmp_path):
    from math_posttrain.common import JsonlAppender
    from math_posttrain.grpo import FinalAnswerReward

    class _StubGrader:
        calls = 0

        def grade_many(self, items, strict=False, last_box_fallback=False):
            self.calls += 1
            assert strict and last_box_fallback
            return [
                {'status': 'error', 'how': 'box_extraction_limit', 'error': 'marker limit'}
                for _ in items
            ]

    grader = _StubGrader()
    with JsonlAppender(tmp_path / 'journal.jsonl') as journal:
        reward = FinalAnswerReward(None, grader, journal, last_box_fallback=True)
        out = reward(
            prompts=['p'],
            completions=[[{'content': r'\boxed{' * 257}]],
            reference_answer=['1'],
        )

    assert out == [None]
    assert grader.calls == 1


def test_training_resume_identity_mismatch_and_legacy_compat(tmp_path, monkeypatch):
    from math_posttrain import grpo, train_sft
    from math_posttrain.common import read_json, write_json, write_jsonl

    def _boom(*args, **kwargs):
        raise AssertionError('resolve_model must not be called when pre-model run_identity mismatches')

    monkeypatch.setattr(train_sft, 'resolve_model', _boom)
    monkeypatch.setattr(grpo, 'resolve_model', _boom)

    # SFT mismatch before model download and without touching tokenization.json
    sft_dir = tmp_path / 'sft_run'
    (sft_dir / 'checkpoint-10').mkdir(parents=True)
    tok_file = sft_dir / 'tokenization.json'
    write_json(tok_file, {'preserved': True})
    sft_data = tmp_path / 'sft.jsonl'
    write_jsonl(sft_data, [{'index': 0, 'question': 'q', 'response': 'r\n<|im_start|>answer\n\\boxed{1}'}])
    write_json(sft_dir / 'run_identity.json', {
        'identity': {'kind': 'sft', 'data_sha256': '0' * 64, 'config': {}, 'init_model': {'spec': 'base'}},
    })
    monkeypatch.setattr('sys.argv', [
        'train_sft', '--config', 'train/qfft_r1.json', '--data', str(sft_data), '--out', str(sft_dir), '--resume',
    ])
    with pytest.raises(RuntimeError, match='identity mismatch'):
        train_sft.main()
    assert read_json(tok_file) == {'preserved': True}

    # GRPO mismatch before model download
    rl_dir = tmp_path / 'rl_run'
    (rl_dir / 'checkpoint-10').mkdir(parents=True)
    rl_pool = tmp_path / 'pool.jsonl'
    write_jsonl(rl_pool, [{'sample_id': 'p/0', 'question': '2+2', 'reference_answer': '4'}])
    write_json(rl_dir / 'run_identity.json', {
        'identity': {'kind': 'grpo', 'pool_sha256': '0' * 64, 'config': {}, 'init_model': {'spec': 'qfft_r1'}},
    })
    monkeypatch.setattr('sys.argv', [
        'grpo', '--config', 'grpo/mmr_dr50.json', '--pool', str(rl_pool), '--out', str(rl_dir), '--resume',
    ])
    with pytest.raises(RuntimeError, match='identity mismatch'):
        grpo.main()


def test_lora_portable_export_and_base_mismatch_guard(tmp_path):
    from math_posttrain.common import read_json, write_json
    from math_posttrain.models import sanitize_adapter_export, verify_adapter_base

    base_a = tmp_path / 'hub' / 'models--XDE10--Qwen2.5-7B-Math-QFFT-R1' / 'snapshots' / '2afcc6360893fd8955aa15c61145f7f391c64a85'
    base_b = tmp_path / 'hub' / 'models--Qwen--Qwen2.5-7B-Instruct' / 'snapshots' / 'a09a35458c702b33eeacc393d103063234e8bc28'
    for d, payload in ((base_a, b'AAAA'), (base_b, b'BBBB')):
        d.mkdir(parents=True)
        (d / 'config.json').write_text('{"arch":"qwen2"}\n', encoding='utf-8')
        (d / 'model.safetensors').write_bytes(payload)

    adapter_dir = tmp_path / 'adapter'
    adapter_dir.mkdir()
    write_json(adapter_dir / 'adapter_config.json', {'base_model_name_or_path': str(base_a), 'r': 64})
    sanitize_adapter_export(adapter_dir, 'qfft_r1', base_a)

    sanitized_cfg = read_json(adapter_dir / 'adapter_config.json')
    assert sanitized_cfg['base_model_name_or_path'] == 'XDE10/Qwen2.5-7B-Math-QFFT-R1'
    assert (adapter_dir / 'adapter_base_identity.json').is_file()

    # Registry adapter mmr50_lora matches qfft_r1, rejects base
    verify_adapter_base('qfft_r1', base_a, 'mmr50_lora', adapter_dir)
    with pytest.raises(ValueError, match='requires base'):
        verify_adapter_base('base', base_b, 'mmr50_lora', adapter_dir)
    verify_adapter_base('base', base_b, 'mmr50_lora', adapter_dir, allow_mismatch=True)

    # Local exported adapter rejects mismatched base
    with pytest.raises(ValueError, match='requires base'):
        verify_adapter_base('base', base_b, str(adapter_dir), adapter_dir)

    # A copied base is verifiable by content, but a bare local directory or an
    # unrelated model must not fall through when the adapter declares an HF base.
    copied_base = tmp_path / 'copied'
    copied_base.mkdir()
    for name in ('config.json', 'model.safetensors'):
        (copied_base / name).write_bytes((base_a / name).read_bytes())
    verify_adapter_base(str(copied_base), copied_base, str(adapter_dir), adapter_dir)
    (copied_base / 'model.safetensors').write_bytes(b'XXXX')
    with pytest.raises(ValueError, match='could not verify'):
        verify_adapter_base(str(copied_base), copied_base, str(adapter_dir), adapter_dir)

    (adapter_dir / 'adapter_base_identity.json').unlink()
    with pytest.raises(ValueError, match='could not verify'):
        verify_adapter_base(str(copied_base), copied_base, str(adapter_dir), adapter_dir)
    verify_adapter_base(str(copied_base), copied_base, str(adapter_dir), adapter_dir, allow_mismatch=True)
    verify_adapter_base(str(base_a), base_a, str(adapter_dir), adapter_dir)


def test_checkpoint_binding_rejects_foreign_incomplete_and_config_drift(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from math_posttrain.common import write_json
    from math_posttrain.training_run import (
        CHECKPOINT_IDENTITY, bind_run, check_resume, checkpoint_binding_callback, select_checkpoint, training_lock,
    )

    monkeypatch.setitem(__import__('sys').modules, 'transformers', SimpleNamespace(TrainerCallback=object))
    identity = {'kind': 'sft', 'max_steps_override': 3, 'tokenizer': {'files_sha256': {'tokenizer.json': 'old'}}}
    one, two = tmp_path / 'one', tmp_path / 'two'
    for out in (one, two):
        with training_lock(out):
            with pytest.raises(RuntimeError, match='another training process'):
                with training_lock(out):
                    pytest.fail('same training directory was locked twice')
            assert select_checkpoint(out, resume=False) is None
            record = bind_run(out, None, identity, None)
            checkpoint = out / 'checkpoint-3'
            write_json(checkpoint / 'trainer_state.json', {'global_step': 3})
            (checkpoint / 'optimizer.pt').write_bytes(b'state')
            callback = checkpoint_binding_callback(record)
            callback.on_save(SimpleNamespace(output_dir=out),
                             SimpleNamespace(global_step=3, is_world_process_zero=True), None)
            assert check_resume(out, select_checkpoint(out, resume=True), identity, allow_legacy=False) == record

    with pytest.raises(FileExistsError, match='training output is not empty'):
        select_checkpoint(one, resume=False)
    checkpoint = one / 'checkpoint-3'
    for key, changed in [('max_steps_override', 6), ('tokenizer', {'files_sha256': {'tokenizer.json': 'new'}})]:
        with pytest.raises(RuntimeError, match=key):
            check_resume(one, checkpoint, {**identity, key: changed}, allow_legacy=False)
    (checkpoint / 'optimizer.pt').write_bytes(b'')
    with pytest.raises(RuntimeError, match='missing or truncated'):
        check_resume(one, checkpoint, identity, allow_legacy=False)
    (checkpoint / CHECKPOINT_IDENTITY).write_bytes((two / 'checkpoint-3' / CHECKPOINT_IDENTITY).read_bytes())
    with pytest.raises(RuntimeError, match='does not match this run'):
        check_resume(one, checkpoint, identity, allow_legacy=True)
    (checkpoint / CHECKPOINT_IDENTITY).unlink()
    with pytest.raises(RuntimeError, match='no completed run binding'):
        check_resume(one, checkpoint, identity, allow_legacy=True)

    legacy = tmp_path / 'legacy'
    old_checkpoint = legacy / 'checkpoint-9'
    write_json(old_checkpoint / 'trainer_state.json', {'global_step': 9})
    with pytest.raises(RuntimeError, match='allow-legacy-resume'):
        check_resume(legacy, old_checkpoint, identity, allow_legacy=False)
    previous = check_resume(legacy, old_checkpoint, identity, allow_legacy=True)
    migrated = bind_run(legacy, old_checkpoint, identity, previous)
    assert migrated['legacy_checkpoint'] == old_checkpoint.name
    assert not (old_checkpoint / CHECKPOINT_IDENTITY).exists()
    (old_checkpoint / 'trainer_state.json').unlink()
    with pytest.raises(RuntimeError, match='inconsistent Trainer state'):
        check_resume(legacy, old_checkpoint, identity, allow_legacy=True)


def test_dapo_prompt_length_guard_and_train_wrappers_skip_prepare(tmp_path, bash_executable):
    import subprocess
    from math_posttrain.common import ROOT
    from math_posttrain.grpo import validate_dapo_prompt_lengths

    class _Tok:
        def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True, return_dict=False):
            return list(range(len(msgs[1]['content'])))

    validate_dapo_prompt_lengths(_Tok(), [{'sample_id': 'ok/0', 'question': 'short'}], max_prompt_tokens=10)
    with pytest.raises(ValueError, match='exceed max_prompt_tokens=10'):
        validate_dapo_prompt_lengths(_Tok(), [{'sample_id': 'long/0', 'question': 'x' * 25}], max_prompt_tokens=10)

    bash = bash_executable
    if bash:
        env = dict(**__import__('os').environ, PYTHON='echo', MATH_POSTTRAIN_DATA_DIR=str(tmp_path / 'empty_data'))
        for script, extra in (
            ('run_train_qfft.sh', ['--resume', '--data', str(tmp_path / 'custom.jsonl')]),
            ('run_train_qfft.sh', ['--help']),
            ('run_train_grpo.sh', ['--resume', '--pool', str(tmp_path / 'custom.jsonl')]),
            ('run_train_grpo.sh', ['--help']),
        ):
            res = subprocess.run(
                [bash, str(ROOT / 'scripts' / script), *extra],
                cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=60,
            )
            assert res.returncode == 0, res.stderr + '\n' + res.stdout
            assert 'prepare_data' not in res.stdout


def test_mmr_reward_groups_and_format_scoring():
    pytest.importorskip('math_verify')
    from math_posttrain.mmr_grpo import MmrReward

    class _Tok:
        eos_token_id = 151645
        pad_token_id = 151643

    cfg = load_config('grpo/mmr_dr50.json')
    cfg['num_generations'] = 2
    embed = lambda texts: np.eye(len(texts), dtype=np.float32)  # noqa: E731
    reward = MmrReward(_Tok(), cfg, embed)

    metrics = {}
    scores = reward(
        completions=[
            [{'content': 'work\n</think>\n<answer>\\boxed{42}</answer>'}],
            [{'content': 'work\n</think>\n<answer>\\boxed{99}</answer>'}],
        ],
        completion_ids=[[1, 2, 151645], [1, 2, 151645]],
        reference_answer=['42', '42'],
        sample_id=['p/0', 'p/0'],
        log_metric=lambda k, v: metrics.__setitem__(k, v),
    )
    assert len(scores) == 2
    assert scores[0] > scores[1]
    assert metrics['reward/correct_frac'] == 0.5
    assert metrics['reward/format_frac'] == 1.0
    assert metrics['reward/grader_error_frac'] == 0.0


def test_mmr_reward_isolates_parse_and_verify_failures(monkeypatch):
    pytest.importorskip('math_verify')
    from math_verify.errors import TimeoutException
    from math_posttrain.mmr_grpo import MmrReward

    class _Tok:
        eos_token_id = 151645
        pad_token_id = 151643

    cfg = load_config('grpo/mmr_dr50.json')
    cfg['num_generations'] = 2
    embed = lambda texts: np.eye(len(texts), dtype=np.float32)  # noqa: E731
    reward = MmrReward(_Tok(), cfg, embed)

    orig_parse = reward.mv.parse

    def _flaky_parse(text, *args, **kwargs):
        if 'TRIGGER_TIMEOUT' in text:
            raise TimeoutException('parse timeout')
        return orig_parse(text, *args, **kwargs)

    monkeypatch.setattr(reward.mv, 'parse', _flaky_parse)
    metrics = {}
    scores = reward(
        completions=[
            [{'content': 'TRIGGER_TIMEOUT\n</think>\n<answer>\\boxed{1}</answer>'}],
            [{'content': 'work\n</think>\n<answer>\\boxed{42}</answer>'}],
        ],
        completion_ids=[[1, 2, 151645], [1, 2, 151645]],
        reference_answer=['42', '42'],
        sample_id=['p/0', 'p/0'],
        log_metric=lambda k, v: metrics.__setitem__(k, v),
    )
    assert scores[0] is None
    assert scores[1] is not None and scores[1] > 2.0
    assert metrics['reward/grader_error_frac'] == 0.5

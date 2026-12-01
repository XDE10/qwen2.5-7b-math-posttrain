"""Single-GPU full-parameter QFFT or SFT training for Qwen2.5-7B-Instruct.

Usage:
    torchrun --standalone --nnodes=1 --nproc_per_node=1 \
        -m math_posttrain.train_sft --config train/qfft_r1.json

Memory plan (7.62B params, single GPU): bf16 weights + bf16 grads on GPU (~30 GB), fp32 master
weights and AdamW moments offloaded to host RAM via DeepSpeed ZeRO-2 offload, gradient checkpointing,
and Liger fused linear cross-entropy.
"""
from __future__ import annotations

import argparse
import inspect
import math
import time
from pathlib import Path

from math_posttrain.common import (
    get_config_dir, load_config, log, now_iso, read_jsonl, sha256_file, workspace,
    write_json,
)
from math_posttrain.formats import IGNORE_INDEX, encode
from math_posttrain.models import describe_artifact, dtype_kwarg, resolve_model
from math_posttrain.training_run import (
    CHECKPOINT_IDENTITY, bind_run, check_resume, checkpoint_binding_callback, select_checkpoint, training_lock,
)


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, rows):
        import torch
        width = max(len(r['input_ids']) for r in rows)
        pad = lambda seq, value: seq + [value] * (width - len(seq))  # noqa: E731
        return {
            'input_ids': torch.tensor([pad(r['input_ids'], self.pad_id) for r in rows]),
            'attention_mask': torch.tensor([pad([1] * len(r['input_ids']), 0) for r in rows]),
            'labels': torch.tensor([pad(r['labels'], IGNORE_INDEX) for r in rows]),
        }


def training_steps(cfg: dict, rows: int) -> int:
    eff_batch = cfg['per_device_train_batch_size'] * cfg['gradient_accumulation_steps']
    return math.ceil(rows / eff_batch) * cfg['num_train_epochs']


def build_training_args(cfg: dict, out_dir: Path, rows: int, *, smoke: bool, max_steps: int | None):
    from transformers import TrainingArguments

    fields = set(inspect.signature(TrainingArguments).parameters)
    total = training_steps(cfg, rows)
    warmup_steps = max(1, math.ceil((max_steps or total) * cfg['warmup_fraction']))
    kwargs = dict(
        output_dir=str(out_dir),
        num_train_epochs=cfg['num_train_epochs'],
        max_steps=max_steps or -1,
        learning_rate=cfg['learning_rate'],
        lr_scheduler_type=cfg['lr_scheduler_type'],
        warmup_steps=warmup_steps,
        per_device_train_batch_size=cfg['per_device_train_batch_size'],
        gradient_accumulation_steps=cfg['gradient_accumulation_steps'],
        weight_decay=cfg['weight_decay'],
        adam_beta1=cfg['adam_beta1'],
        adam_beta2=cfg['adam_beta2'],
        max_grad_norm=cfg['max_grad_norm'],
        bf16=not smoke,
        fp16=False,
        gradient_checkpointing=not smoke,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        logging_steps=1,
        save_strategy='steps',
        save_steps=cfg['save_steps'],
        save_total_limit=cfg.get('save_total_limit', 2),
        seed=cfg['seed'],
        data_seed=cfg['seed'],
        dataloader_num_workers=0,
        remove_unused_columns=False,
        report_to='none',
    )
    if not smoke:
        if cfg.get('deepspeed'):
            kwargs['deepspeed'] = str(get_config_dir() / cfg['deepspeed'])
        if cfg.get('liger'):
            kwargs['use_liger_kernel'] = True
    elif 'use_cpu' in fields:
        kwargs['use_cpu'] = True
    return TrainingArguments(**{k: v for k, v in kwargs.items() if k in fields})


_SFT_IDENTITY_CFG_KEYS = (
    'format', 'max_length', 'truncate', 'num_train_epochs', 'learning_rate', 'warmup_fraction',
    'lr_scheduler_type', 'per_device_train_batch_size', 'gradient_accumulation_steps',
    'weight_decay', 'adam_beta1', 'adam_beta2', 'max_grad_norm', 'seed', 'liger', 'attn_implementation', 'deepspeed',
)


def build_sft_run_identity(cfg: dict, data_sha256: str, init_model_identity: dict | None = None, *,
                           max_steps_override: int | None = None) -> dict:
    ident = {
        'kind': 'sft',
        'run_name': cfg['run_name'],
        'data_sha256': data_sha256,
        'max_steps_override': max_steps_override,
        'config': {k: cfg.get(k) for k in _SFT_IDENTITY_CFG_KEYS if k in cfg},
    }
    if init_model_identity is not None:
        ident['init_model'] = init_model_identity
    return ident


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default='train/qfft_r1.json', help='Config path under configs/ or filesystem')
    p.add_argument('--model', help='Override init_model (alias, HF repo ID, or local directory)')
    p.add_argument('--data', help='Override training JSONL path (default: data/<config.data>)')
    p.add_argument('--out', help='Override output directory (default: outputs/runs/<run_name>)')
    p.add_argument('--max-steps', type=int, help='Override total optimizer steps')
    p.add_argument('--resume', action='store_true', help='Resume from the latest checkpoint in output dir')
    p.add_argument('--allow-legacy-resume', action='store_true',
                   help='Accept a pre-binding checkpoint after independently checking its provenance')
    p.add_argument('--smoke', action='store_true', help='CPU/fp32 plumbing test without DeepSpeed/Liger')
    a = p.parse_args()
    if a.allow_legacy_resume and not a.resume:
        p.error('--allow-legacy-resume requires --resume')
    if a.max_steps is not None and a.max_steps <= 0:
        p.error('--max-steps must be a positive integer')

    cfg = load_config(a.config)
    ws = workspace()
    run_name = cfg['run_name']
    out_dir = Path(a.out) if a.out else ws.runs / run_name
    with training_lock(out_dir):
        _run(a, cfg, ws, out_dir)


def _run(a, cfg, ws, out_dir):
    run_name = cfg['run_name']
    checkpoint = select_checkpoint(out_dir, resume=a.resume)

    data_path = Path(a.data) if a.data else ws.data_dir / cfg['data']
    if not data_path.is_file():
        raise FileNotFoundError(
            f'Training data not found: {data_path}. Run `math-posttrain prepare-data --sft` first.'
        )

    data_sha = sha256_file(data_path)
    pre_identity = build_sft_run_identity(cfg, data_sha, max_steps_override=a.max_steps)
    pre_identity['smoke'] = a.smoke
    if not a.smoke and cfg.get('deepspeed'):
        pre_identity['deepspeed_sha256'] = sha256_file(get_config_dir() / cfg['deepspeed'])
    check_resume(out_dir, checkpoint, pre_identity, allow_legacy=a.allow_legacy_resume)

    rows = sorted(read_jsonl(data_path, tolerate_torn_tail=False), key=lambda r: r.get('index', 0))
    model_spec = a.model or cfg.get('init_model', 'base')
    model_path = resolve_model(model_spec)
    full_identity = {
        **pre_identity,
        'init_model': describe_artifact(model_spec, model_path, kind='model'),
        'tokenizer': describe_artifact(model_spec, model_path, kind='tokenizer'),
    }
    previous = check_resume(out_dir, checkpoint, full_identity, allow_legacy=a.allow_legacy_resume)
    legacy_resume = checkpoint is not None and not (checkpoint / CHECKPOINT_IDENTITY).is_file()

    import torch
    from torch.utils.data import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer

    if not a.smoke and not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required for full-parameter training (pass --smoke for CPU check).')

    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    truncate = bool(cfg.get('truncate', False))
    encoded = [
        encode(tok, cfg['format'], r['question'], r['response'], cfg['max_length'], truncate=truncate)
        for r in rows
    ]
    stats = {
        'examples': len(encoded),
        'format': cfg['format'],
        'total_tokens': sum(len(e['input_ids']) for e in encoded),
        'supervised_tokens': sum(e['supervised_tokens'] for e in encoded),
        'max_tokens': max(len(e['input_ids']) for e in encoded),
        'data_sha256': sha256_file(data_path),
    }
    write_json(out_dir / 'tokenization.json', stats)
    log(f"{run_name}: {stats['examples']} examples, {stats['total_tokens']:,} tokens ({stats['supervised_tokens']:,} supervised)")

    args = build_training_args(cfg, out_dir, len(encoded), smoke=a.smoke, max_steps=a.max_steps)
    dtype = torch.float32 if a.smoke else torch.bfloat16
    load_kwargs = {'attn_implementation': cfg.get('attn_implementation', 'sdpa'), **dtype_kwarg(dtype)}
    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    model.config.use_cache = False

    class _Rows(Dataset):
        def __len__(self):
            return len(encoded)

        def __getitem__(self, i):
            return encoded[i]

    record = bind_run(out_dir, checkpoint, full_identity, previous)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=_Rows(),
        data_collator=Collator(tok.pad_token_id),
        callbacks=[checkpoint_binding_callback(record)],
    )
    t0 = time.monotonic()
    result = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)

    # Restore KV-cache for fast downstream inference before exporting final weights.
    model.config.use_cache = True
    final_dir = out_dir / 'final'
    trainer.save_model(str(final_dir))
    tok.save_pretrained(str(final_dir))
    write_json(out_dir / 'train_summary.json', {
        'run_name': run_name,
        'steps': trainer.state.global_step,
        'metrics': result.metrics,
        'legacy_run_identity': legacy_resume,
        'wall_hours': round((time.monotonic() - t0) / 3600, 3),
        'final_dir': str(final_dir),
        'completed': now_iso(),
    })
    log(f'{run_name}: training complete -> {final_dir}')


if __name__ == '__main__':
    main()

"""Bind Trainer checkpoints to one run and validate the binding before resuming."""
from pathlib import Path
from uuid import uuid4

from math_posttrain.common import latest_checkpoint, lock_directory, log, now_iso, read_json, sha256_json, write_json

LOCK_NAME = '.training.lock'
CHECKPOINT_IDENTITY = 'checkpoint_identity.json'


def training_lock(out_dir: Path):
    return lock_directory(out_dir, LOCK_NAME, 'training')


def select_checkpoint(out_dir: Path, *, resume: bool) -> Path | None:
    if not resume:
        if any(path.name != LOCK_NAME for path in out_dir.iterdir()):
            raise FileExistsError(f'{out_dir}: training output is not empty; use a new --out or --resume')
        return None
    checkpoint = latest_checkpoint(out_dir)
    if checkpoint is None:
        raise FileNotFoundError(f'--resume requested, but no checkpoint-* directory exists under {out_dir}')
    return Path(checkpoint)


def _checkpoint_step(checkpoint: Path) -> int:
    step = int(checkpoint.name.removeprefix('checkpoint-'))
    state_file = checkpoint / 'trainer_state.json'
    if not state_file.is_file() or read_json(state_file).get('global_step') != step:
        raise RuntimeError(f'{checkpoint}: missing or inconsistent Trainer state')
    return step


def _checkpoint_files(checkpoint: Path) -> dict[str, int]:
    return {
        path.relative_to(checkpoint).as_posix(): path.stat().st_size
        for path in sorted(checkpoint.rglob('*'))
        if path.is_file() and path != checkpoint / CHECKPOINT_IDENTITY
    }


def check_resume(out_dir: Path, checkpoint: Path | None, identity: dict, *, allow_legacy: bool) -> dict | None:
    if checkpoint is None:
        return None
    identity_path = out_dir / 'run_identity.json'
    record = read_json(identity_path) if identity_path.is_file() else {}
    previous = record.get('identity', {})
    # Older runs recorded fewer fields. Compare all evidence that exists before accepting an explicit migration.
    keys = identity.keys() if record.get('run_id') else identity.keys() & previous.keys()
    mismatches = []
    for key in keys:
        current = identity[key]
        old = previous.get(key)
        if key == 'config' and not record.get('run_id') and isinstance(old, dict):
            current = {name: current.get(name) for name in old}
        if old != current:
            mismatches.append(key)
    if mismatches:
        raise RuntimeError(f'{identity_path}: --resume identity mismatch on {", ".join(sorted(mismatches))}')

    step = _checkpoint_step(checkpoint)
    marker = checkpoint / CHECKPOINT_IDENTITY
    if marker.is_file():
        saved = read_json(marker)
        expected = {'run_id': record.get('run_id'), 'identity_sha256': sha256_json(previous), 'step': step}
        if not record.get('run_id') or any(saved.get(key) != value for key, value in expected.items()):
            raise RuntimeError(f'{checkpoint}: checkpoint identity does not match this run')
        files = saved.get('files')
        actual = _checkpoint_files(checkpoint)
        if not files or any(actual.get(name) != size for name, size in files.items()):
            raise RuntimeError(f'{checkpoint}: checkpoint files are missing or truncated')
        return record

    if allow_legacy and (not record.get('run_id') or record.get('legacy_checkpoint') == checkpoint.name):
        return record
    raise RuntimeError(
        f'{checkpoint}: checkpoint has no completed run binding. Use a complete checkpoint. '
        'For a checkpoint created before bindings were introduced, verify its provenance '
        'and pass --allow-legacy-resume.'
    )


def bind_run(out_dir: Path, checkpoint: Path | None, identity: dict, previous: dict | None) -> dict:
    if previous and previous.get('run_id'):
        return previous
    record = {'run_id': uuid4().hex, 'identity': identity, 'updated': now_iso()}
    if checkpoint is not None:
        record['legacy_checkpoint'] = checkpoint.name
        log(f'WARNING: {checkpoint}: explicitly resuming a legacy checkpoint without a verified binding')
    write_json(out_dir / 'run_identity.json', record)
    return record


def checkpoint_binding_callback(record: dict):
    from transformers import TrainerCallback

    class CheckpointBinding(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            if state.is_world_process_zero:
                checkpoint = Path(args.output_dir) / f'checkpoint-{state.global_step}'
                step = _checkpoint_step(checkpoint)
                write_json(checkpoint / CHECKPOINT_IDENTITY, {
                    'run_id': record['run_id'],
                    'identity_sha256': sha256_json(record['identity']),
                    'step': step,
                    'files': _checkpoint_files(checkpoint),
                })

    return CheckpointBinding()

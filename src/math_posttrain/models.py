"""Model and tokenizer resolution via local paths, training runs, registry aliases, or Hugging Face repo IDs."""
from __future__ import annotations

from pathlib import Path

from math_posttrain.common import load_config, log, read_json, sha256_file, sha256_text, workspace, write_json

WEIGHT_PATTERNS = ['*.json', '*.safetensors', '*.txt', '*.model', '*.jinja', '*.tiktoken', 'merges.txt', 'vocab.json']
TOKENIZER_PATTERNS = [
    'tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt',
    'special_tokens_map.json', 'added_tokens.json', 'chat_template.jinja', 'config.json',
]
MODEL_FINGERPRINT_FILES = (
    'config.json', 'generation_config.json', 'adapter_config.json',
    'model.safetensors.index.json', 'p1_model_identity.json',
)
TOKENIZER_FINGERPRINT_FILES = (
    'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
    'added_tokens.json', 'chat_template.jinja', 'vocab.json', 'merges.txt',
)


def registry() -> dict:
    return load_config('eval.json')['models']


def resolve_model(spec: str) -> Path:
    """Resolve a model spec to a local directory, downloading once via Hugging Face Hub cache when needed.

    Accepted formats:
    - Existing local directory path (e.g. `./outputs/runs/qfft_r1_16k_b8/final`)
    - `run:<run_name>` or `run:<run_name>/<subdir>` under `workspace().runs`
    - Registry alias from `configs/eval.json` (e.g. `base`, `qfft_r1`, `qfft_official`)
    - Any Hugging Face repository ID (`owner/repo`)
    """
    local = Path(spec)
    if local.exists():
        return local.resolve()

    if spec.startswith('run:'):
        rel = spec[4:]
        target = workspace().runs / (rel if '/' in rel else f'{rel}/final')
        if not target.is_dir():
            raise FileNotFoundError(f'No trained weights found for {spec!r} at {target}')
        return target.resolve()

    models = registry()
    if spec in models:
        entry = models[spec]
        repo, rev = entry['repo'], entry.get('revision')
        log(f'Resolving model {spec} -> {repo}@{rev[:12] if rev else "main"}')
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(repo_id=repo, revision=rev, allow_patterns=WEIGHT_PATTERNS))

    if '/' in spec:
        log(f'Resolving Hugging Face model {spec}')
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(repo_id=spec, allow_patterns=WEIGHT_PATTERNS))

    raise ValueError(
        f'Unknown model spec {spec!r}. Pass a local directory, Hugging Face repo ID (owner/repo), '
        f'`run:<name>`, or one of {sorted(models)}.'
    )


def resolve_tokenizer(spec: str = 'base') -> Path:
    """Resolve only tokenizer files (~11 MB for Qwen2.5) without downloading full 14 GB weights."""
    local = Path(spec)
    if local.exists():
        return local.resolve()
    if spec.startswith('run:'):
        return resolve_model(spec)
    models = registry()
    if spec in models:
        entry = models[spec]
        repo, rev = entry['repo'], entry.get('revision')
    elif '/' in spec:
        repo, rev = spec, None
    else:
        raise ValueError(f'Unknown tokenizer spec {spec!r}')
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=repo, revision=rev, allow_patterns=TOKENIZER_PATTERNS))


def max_model_len(spec: str, model_path: Path | None = None) -> int:
    models = registry()
    if spec in models and 'max_model_len' in models[spec]:
        return int(models[spec]['max_model_len'])
    if model_path is not None:
        cfg_file = Path(model_path) / 'config.json'
        if cfg_file.is_file():
            return int(read_json(cfg_file).get('max_position_embeddings', 32768))
    return 32768


def dtype_kwarg(dtype) -> dict:
    """Return `{'dtype': ...}` on transformers >= 4.56, else `{'torch_dtype': ...}`."""
    import re
    import transformers

    match = re.match(r'(\d+)\.(\d+)', getattr(transformers, '__version__', '0.0'))
    ver = (int(match.group(1)), int(match.group(2))) if match else (0, 0)
    return {'dtype' if ver >= (4, 56) else 'torch_dtype': dtype}


def dir_fingerprint(path: Path, filenames: tuple[str, ...], *, include_weights: bool = False) -> dict:
    files = {}
    for name in filenames:
        fp = path / name
        if fp.is_file():
            files[name] = sha256_file(fp)
    out: dict = {'files_sha256': files}
    if include_weights:
        weights = sorted(list(path.glob('*.safetensors')) + list(path.glob('*.bin')))
        if weights:
            out['weights_sha256'] = {w.name: sha256_file(w) for w in weights}
    return out


def snapshot_revision(resolved_path: Path | None) -> str | None:
    if resolved_path is not None and resolved_path.parent.name == 'snapshots' and len(resolved_path.name) >= 7:
        return resolved_path.name
    return None


def describe_artifact(spec: str, resolved_path: Path | None, *, kind: str = 'model', tok=None) -> dict:
    models = registry()
    info: dict = {'spec': spec}
    if spec in models:
        entry = models[spec]
        info['repo'] = entry['repo']
        if entry.get('revision'):
            info['revision'] = entry['revision']
    elif '/' in spec and not Path(spec).exists():
        info['repo'] = spec
    snap_rev = snapshot_revision(resolved_path)
    if snap_rev:
        info['resolved_revision'] = snap_rev
    if resolved_path is not None and resolved_path.is_dir():
        fnames = TOKENIZER_FINGERPRINT_FILES if kind == 'tokenizer' else MODEL_FINGERPRINT_FILES
        info['fingerprint'] = dir_fingerprint(
            resolved_path, fnames, include_weights=(kind == 'model'),
        )
    if tok is not None:
        tpl = getattr(tok, 'chat_template', None)
        if tpl is not None:
            info['chat_template_sha256'] = sha256_text(str(tpl))
    return info


def portable_base_name(spec: str, resolved_path: Path | None = None) -> str | None:
    """Return a portable Hugging Face repo ID when available, else None for purely local directories."""
    models = registry()
    if spec in models:
        return models[spec]['repo']
    if '/' in spec and not Path(spec).exists() and not spec.startswith('run:'):
        return spec
    return None


def sanitize_adapter_export(adapter_dir: Path, base_spec: str, base_path: Path) -> dict:
    """Ensure exported LoRA `adapter_config.json` never embeds a local cache path when a portable HF base exists,
    and write `adapter_base_identity.json` for downstream verification."""
    identity = describe_artifact(base_spec, base_path, kind='model')
    portable = portable_base_name(base_spec, base_path)
    cfg_path = adapter_dir / 'adapter_config.json'
    if cfg_path.is_file():
        cfg = read_json(cfg_path)
        if portable:
            cfg['base_model_name_or_path'] = portable
            write_json(cfg_path, cfg)
    write_json(adapter_dir / 'adapter_base_identity.json', identity)
    return identity


def _looks_like_hf_repo(value: str | None) -> bool:
    if not value or not isinstance(value, str):
        return False
    if value.startswith(('/', '.', '~')) or '\\' in value or ':' in value:
        return False
    parts = value.split('/')
    return len(parts) == 2 and all(bool(p.strip()) for p in parts)


def verify_adapter_base(base_spec: str, base_path: Path, adapter_spec: str, adapter_path: Path, *,
                        allow_mismatch: bool = False) -> None:
    """Verify that a LoRA adapter matches the selected base model (repo/revision or local fingerprint)."""
    if allow_mismatch:
        log('WARNING: --allow-base-mismatch enabled; skipping LoRA base-model compatibility check')
        return

    models = registry()
    base_id = describe_artifact(base_spec, base_path, kind='model')
    base_rev = base_id.get('revision') or base_id.get('resolved_revision')

    # 1. Registry-declared base_model for published adapters (e.g. mmr50_lora -> qfft_r1)
    if adapter_spec in models and models[adapter_spec].get('base_model'):
        exp_alias = models[adapter_spec]['base_model']
        exp_entry = models[exp_alias]
        exp_repo = exp_entry['repo']
        exp_rev = exp_entry.get('revision')
        if base_id.get('repo') != exp_repo or (exp_rev and base_rev != exp_rev):
            raise ValueError(
                f'Adapter {adapter_spec!r} requires base {exp_alias!r} ({exp_repo}@{exp_rev[:12] if exp_rev else "any"}), '
                f'but got {base_spec!r} ({base_id.get("repo") or base_path}@{base_rev[:12] if base_rev else "unknown"}). '
                'Pass --allow-base-mismatch to override intentionally.'
            )
        return

    # 2. Project-exported `adapter_base_identity.json`
    ident_path = adapter_path / 'adapter_base_identity.json'
    if ident_path.is_file():
        expected = read_json(ident_path)
        exp_repo = expected.get('repo')
        exp_rev = expected.get('revision') or expected.get('resolved_revision')
        if exp_repo:
            if base_id.get('repo') != exp_repo or (exp_rev and base_rev and base_rev != exp_rev):
                raise ValueError(
                    f'Adapter at {adapter_path} expects base {exp_repo}@{exp_rev[:12] if exp_rev else "any"}, '
                    f'got {base_spec!r} ({base_id.get("repo") or base_path}@{base_rev[:12] if base_rev else "unknown"}).'
                )
            return
        exp_fp = expected.get('fingerprint')
        if exp_fp and base_id.get('fingerprint') != exp_fp:
            raise ValueError(
                f'Adapter at {adapter_path} expects a different local base model fingerprint than {base_spec!r}.'
            )
        return

    # 3. Fallback to portable HF repo in `adapter_config.json`
    cfg_path = adapter_path / 'adapter_config.json'
    if cfg_path.is_file():
        cfg_base = read_json(cfg_path).get('base_model_name_or_path')
        if _looks_like_hf_repo(cfg_base) and base_id.get('repo') and base_id['repo'] != cfg_base:
            raise ValueError(
                f'Adapter {adapter_spec!r} declares base_model_name_or_path={cfg_base!r}, '
                f'which does not match base {base_spec!r} ({base_id["repo"]!r}).'
            )

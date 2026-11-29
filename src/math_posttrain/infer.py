"""Quick one-shot or interactive inference against the published QFFT-R1 model (with optional MMR-50 LoRA).

Usage:
    math-posttrain infer --prompt "Solve x^2 - 5x + 6 = 0."
    math-posttrain infer --adapter mmr50_lora --prompt "Find the remainder when 2^100 is divided by 7."
"""
from __future__ import annotations

import argparse

from math_posttrain.formats import messages
from math_posttrain.models import dtype_kwarg, resolve_model, verify_adapter_base


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', default='qfft_r1', help='Model alias, HF repo ID, or local path (default: qfft_r1)')
    p.add_argument('--adapter', help='Optional LoRA adapter alias (e.g. mmr50_lora), HF repo ID, or local path')
    p.add_argument('--allow-base-mismatch', action='store_true', help='Bypass LoRA base-model compatibility check')
    p.add_argument('--prompt', help='Math problem to solve (omit for interactive REPL)')
    p.add_argument('--max-new-tokens', type=int, default=4096)
    p.add_argument('--temperature', type=float, default=0.6)
    p.add_argument('--top-p', type=float, default=0.95)
    a = p.parse_args()

    model_path = resolve_model(a.model)
    adapter_path = resolve_model(a.adapter) if a.adapter else None
    if adapter_path is not None:
        verify_adapter_base(a.model, model_path, a.adapter, adapter_path, allow_mismatch=a.allow_base_mismatch)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_path, device_map='auto', **dtype_kwarg(dtype))

    if adapter_path is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter_path))

    def answer_one(question: str) -> str:
        prompt_text = tokenizer.apply_chat_template(
            messages(question), tokenize=False, add_generation_prompt=True,
        )
        inputs = tokenizer(prompt_text, return_tensors='pt').to(model.device)
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=a.max_new_tokens,
                do_sample=a.temperature > 0,
                temperature=a.temperature if a.temperature > 0 else None,
                top_p=a.top_p if a.temperature > 0 else None,
            )
        return tokenizer.decode(output[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)

    if a.prompt:
        print(answer_one(a.prompt))
        return

    print('Interactive math inference (Ctrl+D / empty line to exit):')
    while True:
        try:
            q = input('\nProblem> ').strip()
        except EOFError:
            break
        if not q:
            break
        print('\n' + answer_one(q))


if __name__ == '__main__':
    main()

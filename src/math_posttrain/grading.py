r"""Final-answer grading for mathematical reasoning evaluation and RL rewards.

Policy:

1. Only the final answer segment is graded: text after the last ``<|im_start|>answer`` or ``</think>``;
   the whole output when neither exists (plain Instruct models). Boxes written while still thinking are
   ignored, so self-corrected traces are not punished.
2. Inside that segment the last ``\boxed{}`` is the prediction. If the segment contains several distinct
   boxes, their comma-joined set is tried as well (multi-answer questions such as "find all x").
3. Without any box, Math-Verify's own extraction runs on the tail of the final segment.
4. Every comparison runs in a worker process with a hard timeout; infrastructure failures are reported
   as ``timeout``/``error`` and never silently become wrong answers.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import re
from collections import Counter

GRADER_VERSION = 'final-segment-last-box/math-verify-0.9.0-r5'
_BOX = re.compile(r'\\(?:boxed|fbox)\s*\{')
MAX_BOX_MARKERS = 256


class BoxExtractionLimitError(ValueError):
    """Raised when model output exceeds the bounded box-extraction budget."""


class EquivalenceError(RuntimeError):
    """A comparison could not determine whether two answers are equivalent."""


def final_segment(text: str, strict: bool = False) -> str:
    # Local copy keeps worker start-up light; must match formats.final_segment.
    i = text.rfind('<|im_start|>answer')
    if i >= 0:
        return text[i + len('<|im_start|>answer'):].lstrip('\n')
    j = text.rfind('</think>')
    if j >= 0:
        return text[j + len('</think>'):].lstrip('\n')
    return "" if strict else text


def boxed_contents(text: str) -> list:
    """Contents of every balanced \\boxed{...} / \\fbox{...}, in order of appearance."""
    # Track global brace depth and each box's opening depth so every character is scanned once.
    # Slots preserve marker order when nested boxes close before their parents.
    out: list[str | None] = []
    active: list[tuple[int, int, int]] = []  # (output slot, content start, opening depth)
    matches = iter(_BOX.finditer(text))
    match = next(matches, None)
    depth = 0
    backslashes = 0
    i = 0
    while i < len(text):
        if match is not None and i == match.start():
            if len(out) >= MAX_BOX_MARKERS:
                raise BoxExtractionLimitError(
                    f'completion contains more than {MAX_BOX_MARKERS} box markers'
                )
            slot = len(out)
            out.append(None)
            active.append((slot, match.end(), depth))
            depth += 1  # The marker's opening brace is part of the regex match.
            backslashes = 0
            i = match.end()
            match = next(matches, None)
            continue
        ch = text[i]
        if ch == '\\':
            backslashes += 1
            i += 1
            continue
        escaped = (backslashes % 2 == 1)
        backslashes = 0
        if not escaped:
            if ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if active and active[-1][2] == depth:
                    slot, start, _ = active.pop()
                    out[slot] = text[start:i]
        i += 1
    return [box for box in out if box is not None]


def last_box_without_final_tag(text: str) -> str | None:
    if '<|im_start|>answer' in text or '</think>' in text:
        return None
    boxes = [box for box in boxed_contents(text) if box.strip()]
    if boxes:
        return '<|im_start|>answer\n\\boxed{' + boxes[-1] + '}'
    return None


def clean_reference(reference) -> str:
    ref = str(reference if reference is not None else '').strip()
    if len(ref) >= 2 and ref[0] == ref[-1] == '$':
        ref = ref[1:-1].strip()
    if re.fullmatch(r'-?\d+\.0+', ref):  # AMC23 stores integers as "27.0"
        ref = ref.split('.')[0]
    return ref


def normalize_answer(answer: str) -> str:
    """Cheap canonical form used only to group identical answers before Math-Verify comparisons."""
    s = answer.strip()
    if len(s) > 1 and s.endswith('.') and not s.endswith('..'):
        s = s[:-1].strip()
    s = re.sub(r'\\(?:left|right|displaystyle)(?![a-zA-Z])|\\[!,:;]', '', s)
    s = s.replace('\\dfrac', '\\frac').replace('\\tfrac', '\\frac').replace('$', '')
    return re.sub(r'\s+', '', s)


def _math_verify():
    import importlib
    try:
        return importlib.import_module('math_verify')
    except ImportError as exc:
        raise ImportError(
            "math-verify is required for answer grading. Install with: pip install -e '.[eval]'"
        ) from exc


def _timeout(seconds: float) -> int:
    # Math-Verify timeouts use signal.alarm, which needs an int and does not exist on Windows;
    # there the parent process enforces the bound instead.
    return 0 if os.name == 'nt' else max(1, int(round(seconds)))


def _parse_gold(mv, reference: str, t: float):
    gold = mv.parse('\\boxed{' + reference + '}', extraction_config=[mv.LatexExtractionConfig()],
                    parsing_timeout=t, raise_on_error=True)
    if not gold:
        gold = mv.parse(reference, extraction_config=[mv.LatexExtractionConfig(), mv.ExprExtractionConfig()],
                        parsing_timeout=t, raise_on_error=True)
    return gold


def grade_text(text: str, reference, inner_timeout: float = 5.0, strict: bool = False) -> dict:
    """Grade one output; ``pred`` is display-bounded and ``pred_full`` is the clustering value."""
    mv = _math_verify()
    t = _timeout(inner_timeout)
    ref = clean_reference(reference)
    if not ref:
        return {'status': 'no_reference'}
    from math_verify.errors import TimeoutException
    try:
        gold = _parse_gold(mv, ref, t)
    except TimeoutException:
        return {'status': 'timeout', 'how': 'reference_timeout'}
    if not gold:
        return {'status': 'ref_unparsed'}
    segment = final_segment(text or '', strict=strict)
    if strict and not segment:
        return {'status': 'no_answer', 'how': 'missing_answer_tag', 'pred': None, 'pred_full': None}
    boxes = [b.strip() for b in boxed_contents(segment) if b.strip()]
    if boxes:
        raw_candidates = [('last_box', boxes[-1])]
        if not strict:
            distinct = list(dict.fromkeys(boxes))
            if len(distinct) > 1:
                raw_candidates.append(('multi_box', ', '.join(distinct)))
        default_how, default_full = 'last_box', boxes[-1]
        default_shown = default_full
    elif strict:
        return {'status': 'no_answer', 'how': 'missing_box', 'pred': None, 'pred_full': None}
    else:
        tail = segment[-3000:]
        default_how, default_full, default_shown = 'no_box_fallback', None, None
        raw_candidates = [(default_how, tail)]
    failure = None
    parsed_any = False
    parsed_default = None
    for cand_how, cand_str in raw_candidates:
        try:
            if cand_how == 'no_box_fallback':
                prediction = mv.parse(
                    cand_str, extraction_config=[mv.LatexExtractionConfig(boxed_match_priority=0),
                                                 mv.ExprExtractionConfig()],
                    parsing_timeout=t, raise_on_error=True,
                )
                default_full = cand_str = str(prediction[-1]) if prediction else None
                default_shown = default_full[:200] if default_full else None
            else:
                prediction = mv.parse(
                    '\\boxed{' + cand_str + '}', extraction_config=[mv.LatexExtractionConfig()],
                    parsing_timeout=t, raise_on_error=True,
                )
        except TimeoutException:
            failure = {'status': 'timeout', 'how': 'parse_timeout'}
            continue
        except Exception as error:
            failure = {'status': 'error', 'error': f'{type(error).__name__}: {error}'[:300]}
            continue
        if not prediction:
            continue
        parsed_any = True
        pred_full = cand_str or ''
        display_limit = 200 if cand_how == 'no_box_fallback' else 500
        if parsed_default is None:
            parsed_default = (cand_how, pred_full[:display_limit], pred_full)
        try:
            if mv.verify(gold, prediction, timeout_seconds=t, raise_on_error=True):
                return {
                    'status': 'correct', 'how': cand_how,
                    'pred': pred_full[:display_limit], 'pred_full': pred_full,
                }
        except TimeoutException:
            failure = {'status': 'timeout', 'how': 'comparison_timeout'}
        except Exception as error:
            failure = {'status': 'error', 'error': f'{type(error).__name__}: {error}'[:300]}
    if failure:
        return failure
    if not parsed_any:
        return {
            'status': 'no_answer', 'how': default_how,
            'pred': default_shown[:500] if default_shown else default_shown,
            'pred_full': default_full,
        }
    wrong_how, wrong_shown, wrong_full = parsed_default
    return {
        'status': 'wrong', 'how': wrong_how,
        'pred': wrong_shown, 'pred_full': wrong_full,
    }


def equivalent(a: str, b: str, inner_timeout: float = 5.0) -> bool:
    if normalize_answer(a) == normalize_answer(b):
        return True
    mv = _math_verify()
    t = _timeout(inner_timeout)
    pa = _parse_gold(mv, a, t)
    pb = _parse_gold(mv, b, t)
    if not pa or not pb:
        raise EquivalenceError('could not parse both answers')
    return bool(mv.verify(pa, pb, timeout_seconds=t, raise_on_error=True))


def _worker_init() -> None:
    try:
        _math_verify()
    except Exception:
        pass


def _ping():
    _math_verify()
    return 'pong'


def _grade_task(args):
    text, reference, inner, *rest = args
    strict = rest[0] if rest else False
    last_box_fallback = rest[1] if len(rest) > 1 else False
    _math_verify()
    from math_verify.errors import TimeoutException
    try:
        grade = grade_text(text, reference, inner, strict=strict)
        if last_box_fallback and grade.get('how') == 'missing_answer_tag':
            fallback_text = last_box_without_final_tag(text)
            if fallback_text is not None:
                grade = {
                    **grade_text(fallback_text, reference, inner, strict=True),
                    'how': 'last_box_fallback',
                }
        return grade
    except BoxExtractionLimitError as error:
        return {'status': 'error', 'how': 'box_extraction_limit', 'error': str(error)}
    except TimeoutException:
        return {'status': 'timeout', 'how': 'parse_timeout'}
    except Exception as error:  # surfaced to the caller as an infrastructure status
        return {'status': 'error', 'error': f'{type(error).__name__}: {error}'[:300]}


def _equiv_task(args):
    a, b, inner = args
    from math_verify.errors import TimeoutException

    try:
        return equivalent(a, b, inner)
    except TimeoutException:
        return 'Math-Verify comparison timed out'
    except Exception as error:
        return f'{type(error).__name__}: {error}'[:300]


class Grader:
    """Process pool with per-item hard timeouts. Use as a context manager."""

    def __init__(self, workers: int | None = None, timeout: float = 30.0, inner_timeout: float = 5.0):
        self.workers = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
        self.timeout, self.inner_timeout = timeout, inner_timeout
        self.pool = None
        self._start()

    def _start(self) -> None:
        _math_verify()
        self.pool = mp.get_context('spawn').Pool(self.workers, initializer=_worker_init)
        try:  # fail fast if workers cannot even start (otherwise every item would just time out)
            if self.pool.apply_async(_ping).get(timeout=120) != 'pong':
                raise RuntimeError('unexpected ping response')
        except Exception as exc:
            self.pool.terminate()
            self.pool.join()
            self.pool = None
            raise RuntimeError(
                f'Grader worker processes failed to start ({type(exc).__name__}: {exc}); '
                'run as `python -m ...` from the repository root'
            ) from exc

    def restart(self) -> None:
        self.pool.terminate()
        self.pool.join()
        self._start()

    def close(self) -> None:
        if self.pool is not None:
            self.pool.terminate()
            self.pool.join()
            self.pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _map(self, func, payloads, on_timeout):
        results = [None] * len(payloads)
        tries = Counter()
        pending = list(range(len(payloads)))
        while pending:
            submitted = [(i, self.pool.apply_async(func, (payloads[i],))) for i in pending]
            pending, hung = [], False
            for i, future in submitted:
                if hung:
                    if future.ready():
                        results[i] = future.get()
                    else:
                        pending.append(i)
                    continue
                try:
                    results[i] = future.get(timeout=self.timeout)
                except mp.TimeoutError:
                    # A worker is stuck in a pathological expression: give this item one retry on
                    # a fresh pool, collect whatever already finished, resubmit the rest.
                    tries[i] += 1
                    if tries[i] >= 2:
                        results[i] = on_timeout
                    else:
                        pending.append(i)
                    hung = True
            if hung:
                self.restart()
        return results

    def grade_many(self, items, strict: bool = False, last_box_fallback: bool = False) -> list:
        """items: iterable of (text, reference) -> list of grade dicts, same order."""
        payloads = [
            (text, ref, self.inner_timeout, strict, last_box_fallback)
            for text, ref in items
        ]
        return self._map(_grade_task, payloads, {'status': 'timeout'})

    def equivalent_many(self, pairs) -> list[bool]:
        payloads = [(a, b, self.inner_timeout) for a, b in pairs]
        results = self._map(_equiv_task, payloads, 'comparison worker timed out')
        for index, result in enumerate(results, start=1):
            if isinstance(result, str):
                raise EquivalenceError(f'answer pair {index}/{len(results)}: {result}')
        return results

    def majority_cluster(self, predictions: list):
        """Index list of the plurality answer cluster (answers merged by Math-Verify equivalence)."""
        groups = {}
        for i, p in enumerate(predictions):
            if p:
                groups.setdefault(normalize_answer(p), []).append(i)
        if not groups:
            return []
        keys = sorted(groups, key=lambda k: -len(groups[k]))
        reps = {k: predictions[groups[k][0]] for k in keys}
        pairs = [(a, b) for x, a in enumerate(keys) for b in keys[x + 1:]]
        same = self.equivalent_many([(reps[a], reps[b]) for a, b in pairs]) if pairs else []
        parent = {k: k for k in keys}

        def find(k):
            while parent[k] != k:
                k = parent[k]
            return k
        for (a, b), eq in zip(pairs, same):
            if eq:
                parent[find(b)] = find(a)
        merged = {}
        for k in keys:
            merged.setdefault(find(k), []).extend(groups[k])
        return max(merged.values(), key=len)


def reference_for_s1(metadata: dict | None, solution: str | None):
    """Reference answer for an s1K-style row: metadata answer, last box in the solution, or a short solution."""
    if isinstance(metadata, dict):
        answer = metadata.get('answer')
        if answer is not None and str(answer).strip():
            return str(answer).strip(), 'metadata_answer'
    boxes = boxed_contents(str(solution or ''))
    if boxes:
        return boxes[-1].strip(), 'solution_last_box'
    text = str(solution or '').strip()
    if text and len(text) <= 80:
        return text, 'short_solution'
    return None, 'unverifiable'

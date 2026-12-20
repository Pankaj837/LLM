#!/usr/bin/env python
"""Answer and code checks shared by ``sft_prepare.py`` (verify a dataset) and ``sft_generate.py`` (score a model).

* :func:`final_number` / :func:`numbers_match`: the last number of a text ("The answer is 408", "Answer: 4.08e2") and a comparison with a
  reference number, exact up to a small relative tolerance.
* :func:`text_matches`: whether a text gives a short reference answer ("iron"), which is more than containing the word.
* :func:`extract_code_block`: the first fenced code block of a text (or the text itself when it has none).
* :func:`run_python_tests`: run a Python snippet followed by its tests in a separate interpreter (``python -I``) with a time limit, in an
  empty temporary directory and with a minimal environment. **It executes the code it is given.** Use it only on a machine you can
  throw away (the GPU VM or a container), never on the laptop with data from an unreviewed source. It is not a security sandbox: it
  does not block network or file access outside the temporary directory.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from typing import Optional, Tuple

NUMBER = re.compile(r"[-+]?(?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_ANSWER_CUE = re.compile(r"(?:answer\s+is|answer\s*:|=)\s*\$?\s*(" + NUMBER.pattern + ")", re.I)
_TEXT_CUE = re.compile(r"answer\s*(?:is\b|:)[\s*:]*", re.I)
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)|\n")
_CLAUSE_END = re.compile(r"[,;:.!?](?=\s|$)|\n|\b(?:but|because|since|so|it is|it's)\b")
# a negation at most three words before the answer ("is not made of iron"), or a rejection right after it ("iron is wrong")
_NEGATED_BEFORE = re.compile(r"(?:\b(?:not|never|neither|nor|cannot|unlike|rather than|instead of)\b|n't\b)\W*(?:\w+\W+){0,3}$")
_REJECTED_AFTER = re.compile(r"\W*(?:is|was|are|were)(?:\s+(?:wrong|incorrect)\b|(?:\s+not|n't)\s+(?:the\s+|a\s+)?(?:correct|right|answer)\b)")
_ALGEBRA = re.compile(r"(?!.*[a-z]{2})[-+*/^=().\d\sa-z]*[a-z][-+*/^=().\d\sa-z]*")          # 6x, 6x^2 + 4x; not H2O, not iron
_FENCE = re.compile(r"```(?:[a-zA-Z0-9_+-]*)\n(.*?)```", re.S)


def parse_number(text: str) -> Optional[float]:
    m = NUMBER.fullmatch(text.strip().rstrip(".").replace(" ", ""))
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def final_number(text: str) -> Optional[float]:
    """The number the text commits to: the last one after "answer is" / "Answer:" / "=", else the last number in the text."""
    cues = list(_ANSWER_CUE.finditer(text))
    raw = cues[-1].group(1) if cues else (NUMBER.findall(text) or [None])[-1]
    if raw is None:
        return None
    try:
        return float(raw.replace(",", "").rstrip("."))
    except ValueError:
        return None


def numbers_match(got: Optional[float], want: float, rel: float = 1e-6, abs_tol: float = 1e-9) -> bool:
    if got is None:
        return False
    return abs(got - want) <= max(abs_tol, rel * abs(want))


def _plain(text: str) -> str:
    """Case, curly apostrophes and runs of spaces do not matter; line breaks are kept."""
    return re.sub(r"[^\S\n]+", " ", str(text).replace("\u2019", "'").casefold()).strip()


def text_matches(response: str, answer: str) -> bool:
    """True when ``response`` gives ``answer``. Containing the word is not enough: "The metal is not iron, it is gold" does not answer "iron".

    * After the last "answer is" / "Answer:", only that sentence counts; without one, the whole response does.
    * Whole words only ("iron" is not in "environment"), and a formula must be complete ("6x" is not the answer in "6x^2 + 4x").
    * An occurrence that is negated ("not iron", "isn't iron", "rather than iron") or rejected ("iron is wrong") does not count.

    These are rules, not understanding: a response that lists several candidates ("iron or gold") still matches each of them, a plural
    does not match its singular, and unusual wording can be misjudged. Read the raw responses before quoting a pass rate.
    """
    want, text = re.sub(r"\s+", " ", _plain(answer)), _plain(response)
    if not want:
        return False
    cues = list(_TEXT_CUE.finditer(text))
    if cues:
        text = text[cues[-1].end():]
        end = _SENTENCE_END.search(text, len(want) if text.startswith(want) else 0)          # "St. Louis" is not cut at its full stop
        text = text[:end.start()] if end else text
    algebra = _ALGEBRA.fullmatch(str(answer).strip()) is not None
    pattern = (r"(?<!\w)" if want[0].isalnum() else "") + re.escape(want).replace(r"\ ", r"\s+") + (r"(?!\w)" if want[-1].isalnum() else "")
    for m in re.finditer(pattern, text):
        before, after = text[:m.start()], text[m.end():]
        if algebra and (re.search(r"[\w)]\s*$" if want[0] in "+-" else r"[-+*/^]\s*$", before)
                        or re.match(r"\s*(?:[+*/^]|-\s*(?:\d|\(|[a-z]\b))", after)):
            continue                                            # only a part of a longer formula
        clause = before[max((c.end() for c in _CLAUSE_END.finditer(before)), default=0):]
        if _NEGATED_BEFORE.search(clause) or _REJECTED_AFTER.match(after):
            continue
        return True
    return False


def answer_matches(response: str, answer, rel: float = 1e-6) -> bool:
    """Numeric reference -> the response's final number must match it; text reference -> :func:`text_matches`."""
    want = answer if isinstance(answer, (int, float)) else parse_number(str(answer))
    if want is not None:
        return numbers_match(final_number(response), float(want), rel)
    return text_matches(response, str(answer))


def extract_code_block(text: str) -> str:
    m = _FENCE.search(text)
    return (m.group(1) if m else text).strip("\n")


def run_python_tests(code: str, tests: str = "", timeout: float = 10.0) -> Tuple[bool, str]:
    """Run ``code`` then ``tests`` (plain ``assert`` statements) in ``python -I``. Returns ``(passed, message)``. EXECUTES THE CODE."""
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "PATH", "TEMP", "TMP") if k in os.environ}
    env["PYTHONIOENCODING"] = "utf-8"
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "snippet.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(code + "\n\n" + tests + "\n")
        try:
            r = subprocess.run([sys.executable, "-I", path], cwd=d, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, f"timeout after {timeout} s"
    if r.returncode == 0:
        return True, "ok"
    return False, (r.stderr.strip().splitlines() or ["non-zero exit"])[-1][:300]

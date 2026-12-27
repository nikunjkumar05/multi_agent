"""Phase 6 benchmark scorers (GSM8K / MBPP / MATH)."""
from __future__ import annotations

import re
import subprocess
import sys
import textwrap
from collections.abc import Callable
from fractions import Fraction
from typing import Any

from .loaders import GSM8KItem, MATHItem, MBPPItem

# ---------------------------------------------------------------------------
# GSM8K
# ---------------------------------------------------------------------------


def normalize_number(raw: str) -> str:
    """Normalize a numeric string for exact comparison (GSM8K)."""
    s = raw.strip()
    s = s.replace(",", "").replace("$", "").replace("%", "")
    s = s.lstrip("+")
    s = re.sub(r"\.0+$", "", s)
    s = s.removesuffix(".")
    return s


def extract_gsm8k_answer(text: str) -> str | None:
    """Pull the final answer after the last ``####`` marker, if any."""
    if "####" in text:
        tail = text.split("####", 1)[-1]
    else:
        # Fallback: last number in the text.
        numbers = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
        if not numbers:
            return None
        return normalize_number(numbers[-1])
    # Keep only the numeric portion of the tail.
    numbers = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", tail)
    if not numbers:
        return None
    return normalize_number(numbers[-1])


def score_gsm8k(prediction: str, item: GSM8KItem) -> bool:
    gold = normalize_number(item.gold_number)
    extracted = extract_gsm8k_answer(prediction)
    return extracted is not None and extracted == gold


# ---------------------------------------------------------------------------
# MBPP
# ---------------------------------------------------------------------------


def _run_code(code: str, timeout: int = 5) -> tuple[bool, str]:
    """Execute ``code`` in a restricted subprocess; returns (ok, error)."""
    # Use a subprocess so malicious/incorrect code cannot corrupt this process.
    wrapped = textwrap.dedent(
        f"""\
        import sys
        try:
            exec(compile({code!r}, '<mbpp>', 'exec'), {{}})
            print('__PASS__')
        except Exception as exc:  # noqa: BLE001
            print('__FAIL__', type(exc).__name__, exc)
        """
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", wrapped],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return False, "timeout"
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout).strip()[:200]
    stdout = proc.stdout.strip()
    if "__PASS__" in stdout:
        return True, ""
    return False, stdout.strip()[:200]


def extract_python_code(prediction: str) -> str:
    """Best-effort extraction of a Python code block from a model answer."""
    # 1. Fenced python block.
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", prediction, re.DOTALL)
    if m:
        return m.group(1).strip()
    # 2. Fenced generic block.
    m = re.search(r"```\s*\n(.*?)```", prediction, re.DOTALL)
    if m:
        return m.group(1).strip()
    # 3. The whole prediction (assume code).
    return prediction.strip()


def run_mbpp_tests(code: str, item: MBPPItem, timeout: int = 5) -> bool:
    """Run an MBPP item's test_list against the produced code."""
    if not item.test_list:
        return False
    setup = item.test_setup_code or ""
    body = "\n".join(item.test_list)
    full = f"{setup}\n{code}\n{body}"
    ok, _ = _run_code(full, timeout=timeout)
    return ok


def score_mbpp(prediction: str, item: MBPPItem) -> bool:
    code = extract_python_code(prediction)
    if not code:
        return False
    return run_mbpp_tests(code, item)


# ---------------------------------------------------------------------------
# MATH
# ---------------------------------------------------------------------------


def extract_boxed(latex: str) -> str | None:
    """Extract the innermost ``\\boxed{...}`` content."""
    matches: list[str] = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", latex)
    if not matches:
        return None
    return matches[-1].strip()


def normalize_math_answer(raw: str) -> str:
    s = raw.strip()
    # Remove LaTeX clutter that doesn't change the value.
    s = re.sub(r"\\left|\\right", "", s)
    s = re.sub(r"\\displaystyle|\\text\{[^}]*\}", "", s)
    s = s.replace("\\,", "").replace("\\ ", "").replace(" ", "")
    s = s.replace("{", "").replace("}", "")
    s = s.replace("\\frac", "frac")
    s = s.replace("\\sqrt", "sqrt")
    s = s.replace("\\pi", "pi")
    return s


def _as_fraction(s: str) -> Fraction | None:
    # Expand simple \frac{a}{b} (before braces are stripped) into a ratio.
    def _sub(match: re.Match[str]) -> str:
        num, den = match.group(1), match.group(2)
        try:
            return f"({Fraction(num)}/{Fraction(den)})"
        except (ValueError, ZeroDivisionError):
            return f"({num}/{den})"

    expanded = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", _sub, s)
    cleaned = normalize_math_answer(expanded).strip("()")
    try:
        return Fraction(cleaned)
    except (ValueError, ZeroDivisionError):
        return None


def math_answers_equal(a: str, b: str) -> bool:
    na, nb = normalize_math_answer(a), normalize_math_answer(b)
    if na == nb:
        return True
    # Fraction comparison works on the RAW forms (it normalizes internally and
    # expands \frac{a}{b}); normalized strings have already lost the braces.
    fa, fb = _as_fraction(a), _as_fraction(b)
    if fa is not None and fb is not None:
        return fa == fb
    # Try float comparison as a last resort.
    try:
        return abs(float(na) - float(nb)) < 1e-9
    except ValueError:
        return False


def score_math(prediction: str, item: MATHItem) -> bool:
    gold = extract_boxed(item.solution)
    if gold is None:
        # No boxed gold; fall back to whole-solution normalization.
        gold = item.solution
    pred = extract_boxed(prediction) or prediction
    return math_answers_equal(pred, gold)


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

SCORERS: dict[str, Callable[[str, Any], bool]] = {
    "gsm8k": score_gsm8k,
    "mbpp": score_mbpp,
    "math": score_math,
}

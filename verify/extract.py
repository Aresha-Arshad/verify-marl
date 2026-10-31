"""Pull the final numeric answer out of a model's math solution.

Used when building the cached table. Every answer is compared as a float.
"""
import re

# A number: thousands-separated (1,234,567.5) or plain (1234.5), optional minus.
NUM_RE = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?|-?\.\d+")
ANSWER_IS_RE = re.compile(r"answer\s+is\s*:?\s*\$?\s*(-?[\d,]*\.?\d+)", re.IGNORECASE)
FRAC_RE = re.compile(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}")


def _last_boxed(text):
    """Return the contents of the last \\boxed{...}, handling nested braces."""
    start = text.rfind("\\boxed{")
    if start == -1:
        return None
    i = start + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return "".join(out)
        out.append(ch)
        i += 1
    return None  # unclosed box (e.g. output cut off at max tokens)


def _to_float(s):
    try:
        return float(s.replace(",", ""))
    except (ValueError, AttributeError):
        return None


def _number_from_latex(s):
    """Turn boxed content like '\\$1,200', '18 \\text{ apples}', '\\frac{3}{4}' into a float."""
    frac = FRAC_RE.search(s)
    if frac:
        num, den = _to_float(frac.group(1)), _to_float(frac.group(2))
        if num is not None and den not in (None, 0):
            return num / den
    s = re.sub(r"\\text\{[^{}]*\}", " ", s)
    s = s.replace("\\$", " ").replace("$", " ").replace("\\%", " ").replace("%", " ")
    nums = NUM_RE.findall(s)
    return _to_float(nums[-1]) if nums else None


def extract_answer(text):
    """Return (value, has_clear_number).

    has_clear_number is True when the model marked its answer explicitly
    (\\boxed{} or "the answer is N"); False when we fell back to the last
    number in the text, or found nothing.
    """
    if not text:
        return None, False
    boxed = _last_boxed(text)
    if boxed is not None:
        value = _number_from_latex(boxed)
        if value is not None:
            return value, True
    matches = ANSWER_IS_RE.findall(text)
    if matches:
        value = _to_float(matches[-1])
        if value is not None:
            return value, True
    nums = NUM_RE.findall(text)
    if nums:
        return _to_float(nums[-1]), False
    return None, False


def parse_gold(gsm8k_answer):
    """GSM8K gold answers end with '#### 72'."""
    return _to_float(gsm8k_answer.split("####")[-1].strip())


def same_number(a, b, rel_tol=1e-4):
    if a is None or b is None:
        return False
    return abs(a - b) <= rel_tol * max(1.0, abs(b))

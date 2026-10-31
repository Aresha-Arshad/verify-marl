import pytest

from verify.extract import extract_answer, parse_gold, same_number


@pytest.mark.parametrize("text, value, clear", [
    ("So she has \\boxed{18} eggs.", 18, True),
    ("Total: \\boxed{\\$1,200}", 1200, True),
    ("\\boxed{18 \\text{ apples}}", 18, True),
    ("\\boxed{\\frac{3}{4}}", 0.75, True),
    ("\\boxed{-5}", -5, True),
    ("\\boxed{3.50}", 3.5, True),
    ("\\boxed{x = 12}", 12, True),
    ("First \\boxed{4}, corrected: \\boxed{7}", 7, True),
    ("The answer is 42.", 42, True),
    ("So the answer is: $1,500", 1500, True),
    ("She pays 3 + 4 = 7 dollars in total.", 7, False),
    ("I am not sure how to solve this.", None, False),
    ("", None, False),
    ("Cut off at max tokens \\boxed{12", 12, False),
])
def test_extract_answer(text, value, clear):
    got, got_clear = extract_answer(text)
    assert got_clear == clear
    if value is None:
        assert got is None
    else:
        assert got == pytest.approx(value)


def test_parse_gold():
    assert parse_gold("She has 16 - 3 - 4 = 9 eggs.\n#### 9") == 9
    assert parse_gold("...\n#### 1,600") == 1600


def test_same_number():
    assert same_number(18.0, 18)
    assert same_number(3.5, 3.50)
    assert not same_number(18, 19)
    assert not same_number(None, 18)

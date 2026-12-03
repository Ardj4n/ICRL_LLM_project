"""Independent ground truth: exact arithmetic, only + - * / and parentheses, each input used once."""
import re
from collections import Counter
from fractions import Fraction

TOKEN = re.compile(r"\s*(\d+|[-+*/()])")


def expression_of(answer):
    """The text after the last **Answer**:, up to the first '='."""
    if "**Answer**:" not in answer:
        return None
    return answer.rsplit("**Answer**:", 1)[1].split("=")[0].strip()


def evaluate(text):
    """(value, numbers used), or ValueError if anything but + - * / ( ) and integers appears."""
    tokens, at = [], 0
    text = text.strip()
    while at < len(text):
        match = TOKEN.match(text, at)
        if not match:
            raise ValueError("other character")
        tokens.append(match[1])
        at = match.end()
    position = 0
    numbers = []

    def peek():
        return tokens[position] if position < len(tokens) else None

    def take():
        nonlocal position
        position += 1
        return tokens[position - 1]

    def atom():
        token = peek()
        if token is None:
            raise ValueError("ends early")
        take()
        if token == "(":
            value = expression()
            if peek() != ")":
                raise ValueError("unbalanced")
            take()
            return value
        if not token.isdigit():
            raise ValueError("unexpected operator")
        numbers.append(int(token))
        return Fraction(int(token))

    def term():
        value = atom()
        while peek() in ("*", "/"):
            if take() == "*":
                value *= atom()
            else:
                divisor = atom()
                if divisor == 0:
                    raise ValueError("division by zero")
                value /= divisor
        return value

    def expression():
        value = term()
        while peek() in ("+", "-"):
            value = value + term() if take() == "+" else value - term()
        return value

    value = expression()
    if position != len(tokens):
        raise ValueError("trailing text")
    return value, numbers


def solved(answer, question):
    text = expression_of(answer)
    if not text:
        return False
    try:
        value, numbers = evaluate(text)
    except (ValueError, RecursionError):
        return False
    return value == 24 and Counter(numbers) == Counter(int(n) for n in question.split())

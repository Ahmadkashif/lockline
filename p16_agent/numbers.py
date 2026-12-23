"""Find every number in a sentence, in digits or in words, with its unit.

Why it exists in a voice agent: a small model can say "eighty five" when the
price is ninety five, or swap the price and the minutes. Code compares what
it is about to say with what it is allowed to say. Times count as numbers.
"""
from __future__ import annotations

import re

ONES = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
                                   "fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * (i + 2) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
SCALES = {"hundred": 100, "thousand": 1000}
FIXED = (                                               # phrases that hold a number without a plain number word
    (r"\b(an|one|1) hour and a half\b", " 90 minutes "), (r"\bhalf (an|of an|a) hour\b|\bhalf hour\b", " 30 minutes "),
    (r"\bthree quarters of an hour\b", " 45 minutes "), (r"\b(a )?quarter (of an|an) hour\b", " 15 minutes "),
    (r"\b(\w+) and a half hours\b", r" \1 hours 30 minutes "), (r"\ban hour\b", " 1 hour "), (r"\ba minute\b", " 1 minute "),
    (r"\b(a )?couple( of)?\b", " 2 "), (r"\b(a )?dozen\b", " 12 "), (r"\bfor free\b|\bfree of charge\b|\bno charge\b", " 0 dollars "),
    (r"\bnoon\b", " 12 oclock "), (r"\bmidnight\b", " 0 oclock "), (r"\bone (moment|second)\b", " "),
)
TOKEN = re.compile(r"\$|\d{1,2}:\d{2}|\d+(?:,\d{3})*(?:\.\d+)?|[a-z']+")
MONEY, MINUTES, CLOCK, PLAIN = "dollars", "minutes", "clock", "plain"
UNIT_WORDS = {"dollar": (MONEY, 1), "dollars": (MONEY, 1), "bucks": (MONEY, 1), "minute": (MINUTES, 1), "minutes": (MINUTES, 1),
              "min": (MINUTES, 1), "mins": (MINUTES, 1), "hour": (MINUTES, 60), "hours": (MINUTES, 60), "oclock": (CLOCK, 1),
              "o'clock": (CLOCK, 1), "am": (CLOCK, 1), "pm": (CLOCK, 1)}
JOINERS = ("to", "or")                                  # "10 to 15 minutes": both are minutes


def _word_number(tokens: list[str], i: int) -> tuple[float, int] | None:
    """Read number words from position i. Returns the value and the next position."""
    total, current, start = 0, None, i
    if tokens[i] == "a" and i + 1 < len(tokens) and tokens[i + 1] in SCALES:
        current, i = 1, i + 1
    while i < len(tokens):
        word = tokens[i]
        if word in ONES or word in TENS:
            value = ONES.get(word, TENS.get(word))
            if current is None:
                current = value
            elif current % 100 == 0 and (current or total):     # "one hundred" + "twenty"
                current += value
            elif current % 10 == 0 and 20 <= current % 100 and value < 10:       # "eighty" + "five"
                current += value
            elif current < 10 and value >= 10:                  # "one forty" is 140
                current = current * 100 + value
            else:
                break
        elif word in SCALES and current is not None:
            current *= SCALES[word]
            if word == "thousand":
                total, current = total + current, 0
        elif not (word == "and" and (current or total) and current % 100 == 0 and i + 1 < len(tokens) and (tokens[i + 1] in ONES or tokens[i + 1] in TENS)):
            break
        i += 1
    return (total + (current or 0), i) if i > start and current is not None else None


# [S10] Every number in the sentence, with its unit.
def numbers_in(text: str) -> list[tuple[str, float]]:
    text = re.sub(r"\b([ap])\.\s?m\b\.?", r"\1m", text.lower()).replace("-", " ").replace("’", "'")
    for pattern, plain in FIXED:
        text = re.sub(pattern, plain, text)
    tokens, found, i = TOKEN.findall(text), [], 0
    while i < len(tokens):
        dollar = tokens[i - 1] == "$" if i else False
        if ":" in tokens[i]:
            found.append([CLOCK, tokens[i], i + 1])
            i += 1
            continue
        if tokens[i][0].isdigit():
            value, after = float(tokens[i].replace(",", "")), i + 1
        elif read := _word_number(tokens, i):
            value, after = read
        else:
            i += 1
            continue
        unit, scale = UNIT_WORDS.get(tokens[after], (PLAIN, 1)) if after < len(tokens) else (PLAIN, 1)
        if dollar:
            unit, scale = MONEY, 1
        lone_one = tokens[i] == "one" and after == i + 1 and unit == PLAIN      # "which one", "one of our team"
        if not lone_one:
            found.append([unit, value * scale, after if unit == PLAIN else after + 1])
        i = after
    for left, right in zip(found, found[1:]):
        gap = tokens[left[2]:left[2] + 1]
        if left[0] == PLAIN and right[0] != PLAIN and gap and gap[0] in JOINERS:
            left[0] = right[0]
    return [(unit, value) for unit, value, _ in found]


def unsupported(text: str, facts: str) -> list[tuple[str, float]]:
    """Numbers in the text that the facts do not contain with the same unit."""
    allowed = numbers_in(facts)
    return [n for n in numbers_in(text) if n not in allowed]

"""Sentence segmentation and quantity parsing shared by the output schema and the verifier.

The record contract says ``company_overview`` is *exactly two sentences*, so the counter has to be right about
the things company descriptions are full of: ``Inc.``, ``U.S.``, initials, version numbers and domain names.
:func:`extract_quantities` lets the verifier check that figures in generated prose ("50 million developers")
actually occur in the evidence.
"""

from __future__ import annotations

import re
from typing import Final

_ABBREVIATIONS: Final[frozenset[str]] = frozenset(
    {
        "inc", "ltd", "llc", "co", "corp", "plc", "gmbh", "pty", "pte", "mr", "mrs", "ms", "dr", "prof",
        "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "u.s", "u.k", "u.s.a", "e.u", "no", "nos", "approx",
        "est", "fig", "dept", "univ", "ph.d", "m.d", "a.m", "p.m", "ave", "blvd", "al", "cf", "ca",
    }
)  # fmt: skip
# Abbreviations that can legitimately end a sentence ("... Acme Inc. It ..."); the rest ("e.g.", "Dr.",
# "vs.") never do.
_TERMINAL_ABBREVIATIONS: Final[frozenset[str]] = frozenset(
    {"inc", "ltd", "llc", "co", "corp", "plc", "gmbh", "pty", "pte", "u.s", "u.k", "u.s.a", "e.u", "etc"}
)
# Words that, after a terminal abbreviation or a single letter ("Series A."), mark a new sentence.
_SENTENCE_STARTERS: Final[frozenset[str]] = frozenset(
    {
        "it", "its", "it's", "the", "this", "that", "these", "those", "they", "their", "there", "we", "our",
        "in", "on", "at", "with", "for", "since", "today", "he", "she", "his", "her", "a", "an", "as", "by",
        "founded", "headquartered", "based", "over", "more", "customers", "teams", "developers", "built",
        "trusted", "backed", "used", "serving", "pricing", "designed", "powered",
    }
)  # fmt: skip
_TERMINATOR_RE: Final[re.Pattern[str]] = re.compile(r"[.!?]+[\"'”’)\]]*(?=\s|$)")


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences without tripping on abbreviations, initials, decimals or domains.

    A terminator only ends a sentence when it is followed by whitespace (so ``vapi.ai``, ``Node.js`` and
    ``3.5`` never split), the word before a lone period is not a known abbreviation or a single-letter
    initial, and the next word does not start with a lower-case letter. A company suffix, a country
    abbreviation or a single letter ("Acme Inc.", "the U.S.", "Series A.") still ends the sentence when the
    next word is a typical sentence opener ("It", "The", "Its" ...).
    """
    normalized = " ".join(text.split())
    sentences: list[str] = []
    start = 0
    for match in _TERMINATOR_RE.finditer(normalized):
        end = match.end()
        is_last = end >= len(normalized)
        if not is_last and match.group(0).startswith(".") and not match.group(0).startswith(".."):
            preceding = normalized[start : match.start()].rsplit(" ", 1)[-1].lstrip("(\"'“‘[").lower()
            initial = len(preceding) == 1 and preceding.isalpha()
            if preceding in _ABBREVIATIONS or initial:
                following_words = normalized[end:].lstrip().split(" ", 2)
                following_word = following_words[0].strip("\"'“‘(").lower()
                terminal = initial or preceding in _TERMINAL_ABBREVIATIONS
                # "J. A Smith": after an initial, a capital "A" before a capitalised word is another initial.
                another_initial = (
                    initial and following_word == "a" and len(following_words) > 1 and following_words[1][:1].isupper()
                )
                if not (terminal and following_word in _SENTENCE_STARTERS) or another_initial:
                    continue
        if not is_last:
            following = normalized[end:].lstrip()
            if following[:1].islower():
                continue
        sentence = normalized[start:end].strip()
        if re.search(r"[A-Za-z0-9]", sentence):
            sentences.append(sentence)
        start = end
    tail = normalized[start:].strip()
    if re.search(r"[A-Za-z0-9]", tail):
        sentences.append(tail)
    return sentences


def count_sentences(text: str) -> int:
    return len(split_sentences(text))


def count_words(text: str) -> int:
    return len(text.split())


_MAGNITUDES: Final[dict[str, float]] = {
    "k": 1e3,
    "thousand": 1e3,
    "m": 1e6,
    "mm": 1e6,
    "mn": 1e6,
    "million": 1e6,
    "b": 1e9,
    "bn": 1e9,
    "billion": 1e9,
    "t": 1e12,
    "trillion": 1e12,
    "x": 1.0,
}
_UNITS: Final[tuple[str, ...]] = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
)  # fmt: skip
_NUMBER_WORDS: Final[dict[str, float]] = {word: float(value) for value, word in enumerate(_UNITS)} | {
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
}  # fmt: skip
_QUANTITY_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![\w.,/-])(?P<number>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:(?P<suffix>k|m|mm|mn|b|bn|t|x)\b|\s?(?P<word>thousand|million|billion|trillion)\b)?"
    r"(?!\w|[.,]\d)",
    re.IGNORECASE,
)
_NUMBER: Final[str] = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_MAGNITUDE: Final[str] = r"(?:k|m|mm|mn|b|bn|t|x)\b|\s?(?:thousand|million|billion|trillion)\b"
# "10-50 employees", "5-10x", "$1M-$5M", "$1-5M". The upper end never has a leading zero and nothing dashed
# may follow it, so phone runs (555-0100, 415-555-0100) and dates (2024-05-01) are not ranges.
_RANGE_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?<![\w.,/+-])(?P<low>{_NUMBER})(?P<low_mag>{_MAGNITUDE})?\s?[-–]\s?\$?(?!0\d)"
    rf"(?P<high>{_NUMBER})(?P<high_mag>{_MAGNITUDE})?(?![\w-]|[.,]\d)",
    re.IGNORECASE,
)
_WORD_QUANTITY_RE: Final[re.Pattern[str]] = re.compile(
    rf"\b(?P<number>{'|'.join(_NUMBER_WORDS)})[\s-]+(?P<word>thousand|million|billion|trillion)\b", re.IGNORECASE
)


def extract_quantities(text: str) -> list[tuple[str, float]]:
    """Every figure in ``text`` as ``(surface form, value)``: ``"50 million"`` -> 5e7, ``"30K"`` -> 3e4.

    Digits glued to letters (``B2B``, ``W20``, ``Web3``, ``3rd``) are not quantities; written-out numbers
    only count together with a magnitude word (``"four million"``), so ordinary prose is not misread. An
    ascending range yields both ends, the lower one taking the upper one's magnitude when it has none
    (``"$1-5M"`` -> 1e6 and 5e6).
    """
    numeric: list[tuple[int, str, float]] = []
    ranges: list[tuple[int, int]] = []
    for match in _RANGE_RE.finditer(text):
        high_magnitude = match.group("high_mag") or ""
        low_magnitude = match.group("low_mag") or high_magnitude
        low = _scaled(match.group("low"), low_magnitude)
        high = _scaled(match.group("high"), high_magnitude)
        if low < high:
            ranges.append(match.span())
            numeric.append((match.start(), f"{match.group('low')}{low_magnitude}".strip(), low))
            numeric.append((match.start("high"), f"{match.group('high')}{high_magnitude}".strip(), high))
    for match in _QUANTITY_RE.finditer(text):
        if not any(start <= match.start() < end for start, end in ranges):
            magnitude = match.group("suffix") or match.group("word") or ""
            numeric.append((match.start(), match.group(0).strip(), _scaled(match.group("number"), magnitude)))
    found = [(surface, value) for _, surface, value in sorted(numeric, key=lambda item: item[0])]
    for match in _WORD_QUANTITY_RE.finditer(text):
        value = _NUMBER_WORDS[match.group("number").lower()]
        found.append((match.group(0), value * _MAGNITUDES[match.group("word").lower()]))
    return found


def _scaled(number: str, magnitude: str) -> float:
    return float(number.replace(",", "")) * _MAGNITUDES.get(magnitude.strip().lower(), 1.0)

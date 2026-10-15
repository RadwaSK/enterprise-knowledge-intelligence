"""Small, deterministic text helpers for claim checking (no model, no I/O)."""

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

_WS_RE = re.compile(r"\s+")
_DASHES = str.maketrans({"–": "-", "—": "-", "‑": "-", "−": "-"})
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*")
_NUMBER_RE = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")

STOPWORDS = frozenset(
    """
    a an the and or of to in on for with by from at as is are was were be been being this that
    these those it its they them their there here which who whom whose what when where why how
    not no nor any all each every some such than then also only own same so too very can could
    should would will shall may might must do does did done has have had having if else about
    into over under above below between within without per via need needs needed require
    requires required please tell give list explain describe state say current currently now
    today whether long much many get got use used using one two
    """.split()  # noqa: SIM905 - a word list reads better as text
)
_SUFFIXES = ("ations", "ation", "ings", "ing", "ied", "ies", "ed", "es", "al", "s", "e", "y")
NEGATIONS = frozenset(
    {"not", "no", "never", "without", "cannot", "none", "neither", "nor", "n't", "non", "unable"}
)
_CURRENCY = r"(?:usd|us\$|\$|eur|gbp)?\s*"
_AMOUNT = rf"{_CURRENCY}(\d{{1,3}}(?:,\d{{3}})+(?:\.\d+)?|\d+(?:\.\d+)?)"


def normalize(text: str) -> str:
    """Case-folded, whitespace-collapsed, dash/quote-normalised text for substring comparison."""
    return _WS_RE.sub(" ", text.translate(_DASHES).translate(_QUOTES)).strip().casefold()


def stem(word: str) -> str:
    """Crude suffix stripper: approve/approved/approves/approval -> 'approv'. Both sides of every
    comparison go through it, so only consistency matters, not linguistic correctness."""
    w = word.casefold().replace("'s", "")
    for suffix in _SUFFIXES:
        if w.endswith(suffix) and len(w) - len(suffix) >= 4:
            return w[: -len(suffix)]
    return w


def content_stems(text: str) -> set[str]:
    return {stem(w) for w in _WORD_RE.findall(text) if w.casefold() not in STOPWORDS and len(w) > 2}


def has_negation(text: str) -> bool:
    words = {w.casefold().strip("'-") for w in _WORD_RE.findall(text.translate(_QUOTES))}
    return bool(words & NEGATIONS) or "n't" in text.casefold().translate(_QUOTES)


def canonical_number(raw: str) -> str | None:
    try:
        value = Decimal(raw.replace(",", ""))
    except InvalidOperation:
        return None
    return format(value.normalize(), "f")


def numbers(text: str) -> set[str]:
    found = {canonical_number(m.group(0)) for m in _NUMBER_RE.finditer(text.translate(_DASHES))}
    return {n for n in found if n is not None}


def is_year(canonical: str) -> bool:
    return canonical.isdigit() and 1900 <= int(canonical) <= 2100


@dataclass(frozen=True)
class Interval:
    low: Decimal | None  # None = unbounded
    high: Decimal | None
    low_inclusive: bool = True
    high_inclusive: bool = True

    def contains(self, value: Decimal) -> bool:
        if self.low is not None and (
            value < self.low or (value == self.low and not self.low_inclusive)
        ):
            return False
        return not (
            self.high is not None
            and (value > self.high or (value == self.high and not self.high_inclusive))
        )


def _dec(raw: str) -> Decimal:
    return Decimal(raw.replace(",", ""))


def _scan_intervals(text: str) -> list[tuple[Interval, str]]:
    t = normalize(text)
    found: list[tuple[Interval, str]] = []

    def add(m: re.Match[str], iv: Interval) -> None:
        found.append((iv, m.group(0).strip()))

    for m in re.finditer(rf"{_AMOUNT}\s*(?:-|to)\s*{_CURRENCY}(\d[\d,]*(?:\.\d+)?)", t):
        add(m, Interval(_dec(m.group(1)), _dec(m.group(2))))
    for m in re.finditer(rf"between\s+{_AMOUNT}\s+and\s+{_CURRENCY}(\d[\d,]*(?:\.\d+)?)", t):
        add(m, Interval(_dec(m.group(1)), _dec(m.group(2))))
    for m in re.finditer(rf"(?:below|under|less than|fewer than)\s+{_AMOUNT}", t):
        add(m, Interval(None, _dec(m.group(1)), high_inclusive=False))
    for m in re.finditer(rf"up to\s+{_AMOUNT}", t):
        add(m, Interval(None, _dec(m.group(1))))
    for m in re.finditer(
        rf"(?:above|over|exceed(?:s|ed|ing)?|more than|greater than)\s+{_AMOUNT}", t
    ):
        add(m, Interval(_dec(m.group(1)), None, low_inclusive=False))
    for m in re.finditer(
        rf"(?:at least\s+{_AMOUNT}|{_AMOUNT}\s*(?:or more|and above|and over|\+))", t
    ):
        add(m, Interval(_dec(m.group(1) or m.group(2)), None))
    for m in re.finditer(rf"{_AMOUNT}\s*or (?:less|below|under)", t):
        add(m, Interval(None, _dec(m.group(1))))
    return found


def intervals(text: str) -> list[Interval]:
    """Numeric ranges and thresholds stated in `text` ("50,000-249,999", "below 50,000", ...)."""
    return [iv for iv, _ in _scan_intervals(text)]


def range_hits(text: str, value: Decimal) -> list[str]:
    """The stated ranges/thresholds in `text` that contain `value` (as written, normalised)."""
    return [snippet for iv, snippet in _scan_intervals(text) if iv.contains(value)]


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


_AMOUNT_WORDS = frozenset(
    [
        "usd",
        "eur",
        "gbp",
        "us",
        "dollar",
        "dollars",
        "euro",
        "euros",
        "more",
        "less",
        "above",
        "below",
        "over",
        "under",
        "between",
        "and",
        "or",
        "to",
        "up",
        "at",
        "least",
        "most",
        "than",
        "from",
        "a",
        "an",
        "the",
    ]
)


def is_bare_amount_label(quote: str) -> bool:
    """True when a quote is only an amount or range label ("USD 1,000,000 or more", "Below USD
    50,000"): numbers, currency and comparison words, nothing that states a fact about them."""
    words = [w.casefold() for w in _WORD_RE.findall(quote)]
    return all(w in _AMOUNT_WORDS for w in words)

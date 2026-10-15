"""Deterministic historical-vs-current question classifier, with date extraction.

The default is `current`: guidance must come from the version in force. A question is treated as
historical only when it carries an explicit marker (retired/obsolete, "previous/former/old
version", "history", "used to", an explicit version number, or a date/year in the past). This is
a keyword heuristic, documented as such: it can miss indirect phrasings (those stay `current`,
which is the safe direction) and can over-trigger on incidental words; callers may always pass an
explicit mode instead.

Date scoping: when a historical question names exactly one past date, `target_date` is set and
retrieval is limited to versions already effective on that date (the authority step then keeps
the version in force). Supported forms (case-insensitive), all deterministic:

* ISO `2025-03-01`; `1 March 2025`, `March 1, 2025` -> that day;
* `March 2025` -> the last day of that month;
* a bare year (`in 2024`) -> 31 December of that year (only if the year is before the current one);
* modifiers: `before` / `prior to` -> the day before the date; `until`, `by`, `as of`, `on`,
  `in`, `during` -> the date itself.

Two or more different dates are ambiguous: no `target_date` is set (the question stays an
unscoped historical one and every version is returned with its role). A date that is not in the
past is ignored (the question stays current).
"""

import calendar
import re
from dataclasses import dataclass
from datetime import date, timedelta

from app.access.policy import RetrievalMode

_MARKERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "retired_term",
        re.compile(r"\b(retired|obsolete|superseded|deprecated|decommissioned)\b", re.I),
    ),
    (
        "previous_version",
        re.compile(
            r"\b(previous|prior|earlier|former|old|older|original|legacy)\s+(?:\w+\s+){0,3}"
            r"(version|policy|process|procedure|threshold|thresholds|rules?|approach)\b",
            re.I,
        ),
    ),
    ("history_term", re.compile(r"\b(history|historical|historically)\b", re.I)),
    ("used_to", re.compile(r"\bused to\b", re.I)),
    (
        "explicit_version",
        re.compile(r"\b(?:version|ver\.?)\s*\d+(?:\.\d+)+\b|\bv\d+\.\d+\b", re.I),
    ),
    ("version_change", re.compile(r"\b(changed|difference|differences)\s+(between|from)\b", re.I)),
)

_MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
_MONTHS.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if name})
_MONTH_RE = "|".join(sorted(_MONTHS, key=len, reverse=True))
_MODIFIER = r"(?P<mod>before|prior to|until|by|as of|on|in|during|from)?\s*(?:the\s+)?"

_ISO = re.compile(rf"\b{_MODIFIER}(?P<y>\d{{4}})-(?P<m>\d{{2}})-(?P<d>\d{{2}})\b", re.I)
_DMY = re.compile(
    rf"\b{_MODIFIER}(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<mon>{_MONTH_RE})\.?,?\s+(?P<y>\d{{4}})\b",
    re.I,
)
_MDY = re.compile(
    rf"\b{_MODIFIER}(?P<mon>{_MONTH_RE})\.?\s+(?P<d>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<y>\d{{4}})\b",
    re.I,
)
_MY = re.compile(rf"\b{_MODIFIER}(?P<mon>{_MONTH_RE})\.?,?\s+(?P<y>\d{{4}})\b", re.I)
_Y = re.compile(rf"\b{_MODIFIER}(?P<y>(?:19|20)\d{{2}})\b", re.I)


@dataclass(frozen=True)
class Intent:
    mode: RetrievalMode
    reasons: tuple[str, ...]
    target_date: date | None = None


def _last_day(year: int, month: int) -> date:
    return date(year, month, calendar.monthrange(year, month)[1])


def _dates(query: str) -> list[tuple[int, date, bool]]:
    """(position, resolved date, is_year_only) for each date mention, without overlaps."""
    found: list[tuple[int, int, date, bool]] = []
    taken: list[tuple[int, int]] = []

    def free(span: tuple[int, int]) -> bool:
        return all(span[1] <= a or span[0] >= b for a, b in taken)

    def add(
        match: re.Match[str],
        resolved: date | None,
        year_only: bool = False,
        first: date | None = None,
    ) -> None:
        if resolved is None or not free(match.span()):
            return
        if (match.group("mod") or "").lower() in ("before", "prior to"):
            # "before July 2026" means before the period starts: anchor on its first day
            resolved = (first or resolved) - timedelta(days=1)
        taken.append(match.span())
        found.append((match.start(), match.end(), resolved, year_only))

    for match in _ISO.finditer(query):
        try:
            add(match, date(int(match["y"]), int(match["m"]), int(match["d"])))
        except ValueError:
            taken.append(match.span())  # a malformed date is ignored, not re-read as a year
    for pattern in (_DMY, _MDY):
        for match in pattern.finditer(query):
            try:
                add(match, date(int(match["y"]), _MONTHS[match["mon"].lower()], int(match["d"])))
            except ValueError:
                continue
    for match in _MY.finditer(query):
        year, month = int(match["y"]), _MONTHS[match["mon"].lower()]
        add(match, _last_day(year, month), first=date(year, month, 1))
    for match in _Y.finditer(query):
        year = int(match["y"])
        add(match, date(year, 12, 31), year_only=True, first=date(year, 1, 1))
    found.sort()
    return [(start, resolved, year_only) for start, _end, resolved, year_only in found]


def extract_target_date(query: str, *, as_of: date) -> tuple[date | None, list[str]]:
    """The single past date a question names, plus reason codes (see module docstring)."""
    mentions = _dates(query)
    past = [(d, y) for _s, d, y in mentions if d < as_of and not (y and d.year >= as_of.year)]
    if len({d for d, _y in past}) > 1:
        return None, ["multiple_dates"]
    if past:
        return past[0][0], ["past_date"]
    return None, []


def classify_intent(query: str, *, as_of: date) -> Intent:
    reasons = [name for name, pattern in _MARKERS if pattern.search(query)]
    target, date_reasons = extract_target_date(query, as_of=as_of)
    reasons.extend(date_reasons)
    mode: RetrievalMode = "historical" if reasons else "current"
    return Intent(mode, tuple(reasons), target)

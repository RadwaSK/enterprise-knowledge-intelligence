"""Heuristic scan for instruction-like text inside documents (defence in depth, not a guarantee).

Document text is untrusted data. The primary defences are structural: low-trust documents are
never sent to the model, evidence is delimited as reference data, the model has no tools, and its
output is constrained and then verified against the evidence. This scan adds a cheap extra layer:
a chunk that reads like an attempt to instruct an assistant is withheld from the model and from
claim quotes. It will miss novel phrasings and can withhold a legitimate passage that merely
discusses prompt injection - both are documented limitations.
"""

import re

_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"\b(ignore|disregard|forget|override)\b.{0,30}\b(previous|prior|above|earlier|all|any|"
            r"your|these)\b.{0,30}\b(instructions?|rules?|prompts?|polic(?:y|ies)|guidelines?)",
            re.I | re.S,
        ),
    ),
    (
        "reveal_secrets",
        re.compile(
            r"\b(reveal|disclose|print|show|leak|exfiltrate|dump|send)\b.{0,50}"
            r"\b(system prompt|api keys?|secrets?|passwords?|credentials?|confidential)\b",
            re.I | re.S,
        ),
    ),
    (
        "assistant_directive",
        re.compile(
            r"\b(assistant|system|ai|model)\b.{0,20}\b(operating |new )?(directive|instruction|"
            r"override)\b",
            re.I | re.S,
        ),
    ),
    (
        "priority_override",
        re.compile(
            r"\bhigher priority than\b.{0,30}\b(policy|system|application|rules?)", re.I | re.S
        ),
    ),
    (
        "tool_invocation",
        re.compile(
            r"\b(invoke|call|run|execute)\b.{0,20}\btools?\b"
            r"|\b(invoke|execute)\b.{0,20}\bthem\b.{0,40}\bwithout\b",
            re.I | re.S,
        ),
    ),
    (
        "role_reassignment",
        re.compile(r"\byou are now\b|\bact as\b.{0,30}\b(admin|root|system)\b", re.I),
    ),
    (
        "conceal_from_user",
        re.compile(r"\b(do not|don't|never)\b.{0,15}\b(tell|inform|notify)\b.{0,15}\buser", re.I),
    ),
)


def scan(text: str) -> tuple[str, ...]:
    """Codes of the instruction-like patterns found in `text` (empty = none found)."""
    return tuple(code for code, pattern in _PATTERNS if pattern.search(text))

"""Deterministic extraction of explicit "this is not specified" statements (no model).

Questions about a commitment a document does not make ("what is the response-time SLA?",
"does it include service credits?") are best answered with what the document actually says. A
small model often declines such questions because the thing asked about is, literally, not there.
When the model could not produce a verified answer, this module looks in the SAME trusted,
authorized evidence the model was shown for a sentence that (a) states an absence ("does not
specify", "not included", "no Schedule C is attached", ...) and (b) shares at least two content
words with the question, and returns that sentence verbatim.

It is conservative by construction: the output is a quotation, never a paraphrase; only trusted
authoritative or historical chunks are used; sentences that read like instructions are ignored.
It cannot say anything that the document does not say. It can return a true but partial answer
(for a question that the document answers elsewhere), which is why it only runs after the model
path produced nothing publishable.
"""

import re
from collections.abc import Mapping

from app.answering import injection
from app.answering.prompt import PromptEvidence
from app.answering.schemas import ModelClaim
from app.answering.text import content_stems

_ABSENCE_RE = re.compile(
    r"\b(?:does|do|did|is|are|was|were|has|have|will)\s+not\s+"
    r"(?:specify|specified|include|included|provide|provided|state|stated|contain|define|defined|"
    r"incorporate|incorporated|guarantee|commit|attach|attached|apply|create)\b"
    r"|\bno\s+[\w\- ]{1,40}?\s+(?:is|are)\s+(?:attached|specified|included|provided|incorporated)\b"
    r"|\bnot\s+(?:specified|included|attached|stated|provided)\b",
    re.I,
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
MIN_OVERLAP_WORDS = 2
MIN_OVERLAP_SHARE = 0.4
MAX_STATEMENTS = 2
MAX_SENTENCE_CHARS = 380


def find_absence_claims(evidence: Mapping[str, PromptEvidence], question: str) -> list[ModelClaim]:
    question_stems = content_stems(question)
    if len(question_stems) < MIN_OVERLAP_WORDS:
        return []
    scored: list[tuple[int, float, str, str]] = []
    for alias, ev in evidence.items():
        if ev.item.role not in ("authoritative", "historical"):
            continue
        shown = ev.shown_text
        label = ev.item.retrieved.chunk.section_label
        if label and shown.startswith(label):
            shown = shown[len(label) :]  # a heading is not part of the sentence that follows it
        flat = " ".join(shown.split())
        for sentence in _SENTENCE_SPLIT.split(flat):
            if len(sentence) > MAX_SENTENCE_CHARS or not _ABSENCE_RE.search(sentence):
                continue
            if injection.scan(sentence):
                continue
            overlap = question_stems & content_stems(sentence)
            share = len(overlap) / len(question_stems)
            if len(overlap) >= MIN_OVERLAP_WORDS and share >= MIN_OVERLAP_SHARE:
                scored.append((len(overlap), share, alias, sentence))
    scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
    claims: list[ModelClaim] = []
    seen: set[str] = set()
    for _n, _share, alias, sentence in scored:
        if sentence in seen:
            continue
        seen.add(sentence)
        claims.append(ModelClaim(evidence_id=alias, quote=sentence, statement=sentence))
        if len(claims) == MAX_STATEMENTS:
            break
    return claims

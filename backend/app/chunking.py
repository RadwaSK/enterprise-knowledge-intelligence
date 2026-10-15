"""Deterministic, structure-aware chunking of normalized document text.

The normalized corpus is flattened PDF/DOCX text, so structure is recovered heuristically:

* numbered headings ("3. Required approval process") start a section;
* runs of >= MIN_RUN consecutive short lines without sentence punctuation (field lists,
  flattened tables such as the approval matrix, bullet lists) form one "structured" chunk that is
  never split mid-table unless it exceeds MAX_STRUCTURED_CHARS;
* everything else is "prose", packed on line boundaries up to MAX_PROSE_CHARS.

Chunks are exact slices of the source text (`content[char_start:char_end]`); nothing is rewritten.
The heuristics can mislabel sections on unfamiliar layouts; they never drop or alter text.
"""

import re
from dataclasses import dataclass
from typing import Literal

MAX_PROSE_CHARS = 1000
MAX_STRUCTURED_CHARS = 2000
MIN_RUN = 4
SHORT_LINE_MAX = 45

ChunkType = Literal["prose", "structured"]

_HEADING_RE = re.compile(r"^(\d{1,2})\.\s+\S")


class ChunkingError(ValueError):
    """Raised when text cannot be chunked (for example, it is empty)."""


@dataclass(frozen=True)
class Chunk:
    ordinal: int
    chunk_type: ChunkType
    section_label: str | None
    char_start: int
    char_end: int
    content: str


@dataclass
class _Line:
    start: int
    end: int
    text: str
    kind: str = "prose"  # blank | heading | short | prose


@dataclass
class _Segment:
    kind: ChunkType
    label: str | None
    lines: list[_Line]


def _split_lines(content: str) -> list[_Line]:
    lines: list[_Line] = []
    pos = 0
    for raw in content.split("\n"):
        lines.append(_Line(pos, pos + len(raw), raw))
        pos += len(raw) + 1
    return lines


def _classify(lines: list[_Line]) -> None:
    expected = 1  # numbered headings must run 1, 2, 3...; nested list items do not match
    for line in lines:
        text = line.text.strip()
        if not text:
            line.kind = "blank"
            continue
        match = _HEADING_RE.match(text)
        if match and int(match.group(1)) == expected and len(text) <= 80 and not text.endswith("."):
            line.kind = "heading"
            expected += 1
        elif len(text) <= SHORT_LINE_MAX and text[-1] not in ".:;":
            line.kind = "short"
        else:
            line.kind = "prose"


def _looks_like_heading(text: str) -> bool:
    text = text.strip()
    return (
        len(text.split()) >= 2
        and text[0].isupper()
        and not any(ch.isdigit() or ch in "|:" for ch in text)
    )


def _split_block(block: list[_Line], section: str | None, out: list[_Segment]) -> None:
    """Split a heading-free block into alternating structured runs and prose."""
    k = 0
    pending: list[_Line] = []
    while k < len(block):
        if block[k].kind == "short":
            run_end = k
            while run_end < len(block) and block[run_end].kind == "short":
                run_end += 1
            if run_end - k >= MIN_RUN:
                if pending:
                    out.append(_Segment("prose", section, pending))
                    pending = []
                out.append(_Segment("structured", section, block[k:run_end]))
                k = run_end
                continue
        pending.append(block[k])
        k += 1
    if pending:
        out.append(_Segment("prose", section, pending))


def _segments(lines: list[_Line]) -> list[_Segment]:
    segments: list[_Segment] = []
    section: str | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.kind == "blank":
            i += 1
        elif line.kind == "heading":
            section = line.text.strip()
            segments.append(_Segment("prose", section, [line]))
            i += 1
        else:
            j = i
            while j < len(lines) and lines[j].kind != "heading":
                j += 1
            _split_block([ln for ln in lines[i:j] if ln.kind != "blank"], section, segments)
            i = j
    return _attach_headings(segments)


def _attach_headings(segments: list[_Segment]) -> list[_Segment]:
    """Merge a numbered-heading line into the segment that follows it, and move a short
    unnumbered heading-like last line of a structured run onto the prose that follows it."""
    merged: list[_Segment] = []
    for seg in segments:
        prev = merged[-1] if merged else None
        if prev and len(prev.lines) == 1 and prev.lines[0].kind == "heading":
            prev.lines.extend(seg.lines)
            prev.kind = seg.kind
            continue
        merged.append(seg)
    for cur, nxt in zip(merged, merged[1:], strict=False):
        if (
            cur.kind == "structured"
            and nxt.kind == "prose"
            and nxt.lines[0].kind != "heading"
            and len(cur.lines) > MIN_RUN
            and _looks_like_heading(cur.lines[-1].text)
        ):
            heading = cur.lines.pop()
            nxt.lines.insert(0, heading)
            nxt.label = heading.text.strip()
    return merged


def _pack(seg: _Segment) -> list[list[_Line]]:
    limit = MAX_STRUCTURED_CHARS if seg.kind == "structured" else MAX_PROSE_CHARS
    groups: list[list[_Line]] = []
    current: list[_Line] = []
    for line in seg.lines:
        if current and line.end - current[0].start > limit:
            groups.append(current)
            current = []
        current.append(line)
    if current:
        groups.append(current)
    return groups


def validate_chunks(content: str, chunks: list[Chunk]) -> None:
    """Raise ChunkingError unless every chunk is the exact, ordered slice it claims to be."""
    previous_end = 0
    for expected_ordinal, chunk in enumerate(chunks):
        if (
            chunk.ordinal != expected_ordinal
            or not 0 <= chunk.char_start < chunk.char_end <= len(content)
            or chunk.char_start < previous_end
            or content[chunk.char_start : chunk.char_end] != chunk.content
        ):
            raise ChunkingError(f"chunk {expected_ordinal} does not match the normalized text")
        previous_end = chunk.char_end


def chunk_content(content: str) -> list[Chunk]:
    if not content.strip():
        raise ChunkingError("cannot chunk empty content")
    lines = _split_lines(content)
    _classify(lines)
    chunks: list[Chunk] = []
    for seg in _segments(lines):
        for group in _pack(seg):
            start, end = group[0].start, group[-1].end
            chunks.append(Chunk(len(chunks), seg.kind, seg.label, start, end, content[start:end]))
    return chunks

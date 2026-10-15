"""Bounded session context for follow-up questions (pure).

The only thing taken from the conversation is the text of the user's own most recent earlier
question, and only when the new message is too short to stand alone. Assistant text, previous
evidence, citations and permissions are never carried forward; the pipeline re-authorizes and
re-retrieves from current documents for every message.
"""

from collections.abc import Sequence

from app.api.schemas import Turn

SHORT_MESSAGE_WORDS = 6


def earlier_question(message: str, history: Sequence[Turn]) -> str | None:
    """The user's previous question if `message` looks like a follow-up, else None."""
    if len(message.split()) > SHORT_MESSAGE_WORDS:
        return None
    for turn in reversed(history):
        if turn.role == "user" and turn.content.strip():
            return turn.content.strip()
    return None

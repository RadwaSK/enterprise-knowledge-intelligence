"""Server-side identity resolution from the supplied identities file.

Callers hand over only a user id. Groups always come from the trusted directory, never from the
request, and an unknown or malformed id is denied. The demo identities are not authentication:
anything that can name a user id can act as that user (Phase 4 will say so in the UI).
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from app.datapack import Identity, load_identities

_USER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class AccessDeniedError(Exception):
    """Base class for denials; messages never reveal whether restricted content exists."""


class UnknownIdentityError(AccessDeniedError):
    """The user id is malformed or not present in the identity directory."""


@dataclass(frozen=True)
class AccessScope:
    """A resolved, trusted caller: who they are and which groups they hold."""

    user_id: str
    groups: frozenset[str]


class IdentityDirectory:
    def __init__(self, identities: Iterable[Identity]) -> None:
        scopes: dict[str, AccessScope] = {}
        for identity in identities:
            if identity.user_id in scopes:
                raise ValueError(f"duplicate user_id in identities: {identity.user_id}")
            groups = frozenset(g.strip() for g in identity.groups if g.strip())
            scopes[identity.user_id] = AccessScope(identity.user_id, groups)
        self._scopes = scopes

    @classmethod
    def from_data_dir(cls, data_dir: Path) -> "IdentityDirectory":
        return cls(load_identities(data_dir).users)

    def user_ids(self) -> list[str]:
        return sorted(self._scopes)

    def resolve(self, user_id: object) -> AccessScope:
        """Return the scope for a known user id; raise UnknownIdentityError otherwise."""
        if not isinstance(user_id, str) or not _USER_ID_RE.match(user_id):
            raise UnknownIdentityError("unknown identity")
        scope = self._scopes.get(user_id)
        if scope is None:
            raise UnknownIdentityError("unknown identity")
        return scope

"""Replace viewer identities in decoded TikTok LIVE events with salted hashes.

Any dict that looks like a TikTok ``User`` message (it carries a nickname, display id or
sec_uid) is collapsed to ``{"anon_id": <hash>}``, so nicknames, handles, avatars and bios
never reach disk. The hash is stable for a given salt, which keeps per-viewer counts possible.
Bare user-id fields (``targetUserId``, ``operator.id``, ...) are hashed with the same key, the
streamer's own id included: channel identity lives in the private CHxx mapping, not in the data.
Phone numbers that viewers type into comments (common when ordering) are masked as well.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from typing import Any

_USER_MARKERS = {"nickname", "displayid", "secuid", "uniqueid"}
_ID_KEYS = ("id", "idStr", "id_str", "userId", "user_id", "displayId", "display_id", "uniqueId")
_ID_SCORE_VERSIONS = {"commentator_id"}
# Keys whose dict value is a person even when it carries only an id (e.g. RoomPin "operator").
_PERSON_KEYS = {"user", "operator", "anchor", "owner", "touser", "fromuser", "sender", "receiver"}
# Bare id fields that name a person: userId, targetUserId, violationUserId, anchorId, ownerUserId, ...
_PERSON_ID_KEY = re.compile(r"(user|uid|operator|owner|anchor|sender|receiver).*id(str)?$", re.IGNORECASE)
_NUMERIC_ID = re.compile(r"^\d{6,20}$")
_TEXT_KEYS = {"content", "text", "defaultpattern"}
# Vietnamese phone numbers: 0xxxxxxxxx or +84xxxxxxxxx, digits optionally split by spaces, dots or dashes.
_PHONE = re.compile(r"(?<!\d)(?:\+?84|0)(?:[\s.\-]?\d){8,10}(?!\d)")


def mask_phones(text: str) -> str:
    return _PHONE.sub("<PHONE>", text)


def _norm(key: str) -> str:
    return key.replace("_", "").lower()


class Anonymizer:
    def __init__(self, salt: str):
        if not salt:
            raise ValueError("an anonymization salt is required (LIVECLAIM_ANON_SALT)")
        self._key = salt.encode()

    def hash_id(self, value: Any) -> str:
        return hmac.new(self._key, str(value).encode(), hashlib.sha256).hexdigest()[:16]

    def _user_ref(self, user: dict[str, Any]) -> dict[str, str]:
        ident = next((user[k] for k in _ID_KEYS if user.get(k) not in (None, "", "0", 0)), None)
        if ident is None:
            ident = user.get("nickname", "")
        return {"anon_id": self.hash_id(ident)}

    def scrub(self, obj: Any) -> Any:
        if isinstance(obj, dict):
            if _USER_MARKERS & {_norm(k) for k in obj}:
                return self._user_ref(obj)
            # Comment ranking scores embed the commenter's user id as a "score"; it duplicates the
            # comment's user (already an anon_id), so it is dropped rather than hashed (idempotent).
            if obj.get("version") in _ID_SCORE_VERSIONS and "score" in obj:
                return {**obj, "score": None}
            return {k: self._scrub_field(k, v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.scrub(v) for v in obj]
        return obj

    def _scrub_field(self, key: str, value: Any) -> Any:
        norm = _norm(key)
        if isinstance(value, str) and norm in _TEXT_KEYS:
            return mask_phones(value)
        if isinstance(value, dict) and norm in _PERSON_KEYS and "anon_id" not in value:
            return self._user_ref(value) if value else value
        if isinstance(value, (str, int)) and _PERSON_ID_KEY.search(key) and _NUMERIC_ID.match(str(value)):
            return self.hash_id(value)
        return self.scrub(value)

"""Verdicts and alert rules of Q3 (docs/03-ai.md, "Quy tắc cảnh báo").

T2 decides the risk level and the rule engine explains it. Measured on the gold spans of the held-out
channels (07/11/2026): T2 alone reaches macro-F1 0.80 and VI_PHAM precision 0.84, recall 0.78; the rules
alone 0.52, with 0.64 and 0.52; letting a rule raise the level adds 0.03 recall and costs 0.19 precision.
So rules contribute candidate legal bases for the moderator, and T4 will refine the rest.

Pure Python with a JSON-sized state, so it runs inside applyInPandasWithState.
"""

from __future__ import annotations

import hashlib

from liveclaim.rules.engine import RULES, match

VI_PHAM, CAN_CAN_CU = "VI_PHAM", "CAN_CAN_CU"
HIGH, MEDIUM = "HIGH", "MEDIUM"
REPEAT_MS = 300_000  # a seller repeats a line, in other words too: one HIGH per product and rule set in this time
MEDIUM_WINDOW_MS = 600_000
MEDIUM_COUNT = 3
NO_PRODUCT = (None, "NONE")
BASIS = {rule.id: rule.basis for rule in RULES}


def judge(claim: dict) -> dict:
    """The claim with its candidate rules and their legal bases; the risk stays T2's."""
    rules = sorted({hit.rule for hit in match(claim["text"])})
    return {**claim, "rules": rules, "basis": [BASIS[r] for r in rules]}


def alert_id(*parts: str) -> str:
    return hashlib.sha1(":".join(parts).encode()).hexdigest()[:16]


class AlertRules:
    """Alert state of one session, in session time; `state()` round-trips through JSON."""

    def __init__(self, state: dict | None = None):
        state = state or {}
        self.recent: list[list] = state.get("recent", [])  # [end_ms, product, claim_id] of CAN_CAN_CU claims
        self.high: dict[str, int] = state.get("high", {})  # dedupe key -> end_ms of its last alert
        self.medium: dict[str, int] = state.get("medium", {})  # product -> end_ms of its last alert

    def state(self) -> dict:
        return {"recent": self.recent, "high": self.high, "medium": self.medium}

    def on_claim(self, v: dict) -> list[dict]:
        if v["risk"] == VI_PHAM:
            return self._high(v)
        if v["risk"] == CAN_CAN_CU and v["product"] not in NO_PRODUCT:
            return self._medium(v)
        return []

    def _high(self, v: dict) -> list[dict]:
        key = f"{v['product']}|{','.join(v['rules'])}"
        if v["end_ms"] - self.high.get(key, -REPEAT_MS - 1) <= REPEAT_MS:
            return []
        self.high[key] = v["end_ms"]
        return [self._alert(HIGH, alert_id(HIGH, v["claim_id"]), v, [v["claim_id"]], [v["text"]], v["rules"], v["basis"])]

    def _medium(self, v: dict) -> list[dict]:
        floor = v["end_ms"] - MEDIUM_WINDOW_MS
        self.recent = [r for r in self.recent if r[0] >= floor]
        self.recent.append([v["end_ms"], v["product"], v["claim_id"], v["text"], v["rules"]])
        same = [r for r in self.recent if r[1] == v["product"]]
        if len(same) < MEDIUM_COUNT or v["end_ms"] - self.medium.get(v["product"], -MEDIUM_WINDOW_MS - 1) <= MEDIUM_WINDOW_MS:
            return []
        self.medium[v["product"]] = v["end_ms"]
        rules = sorted({rule for r in same for rule in r[4]})
        return [self._alert(MEDIUM, alert_id(MEDIUM, *[r[2] for r in same[:MEDIUM_COUNT]]), v, [r[2] for r in same],
                            [r[3] for r in same], rules, [BASIS[r] for r in rules])]

    @staticmethod
    def _alert(kind: str, aid: str, v: dict, claim_ids: list, texts: list, rules: list, basis: list) -> dict:
        return {"v": 1, "alert_id": aid, "kind": kind, "session_id": v["session_id"], "product": v["product"],
                "risk": v["risk"], "aspect": v.get("aspect"), "claim_ids": claim_ids, "texts": texts, "rules": rules, "basis": basis,
                "utterance_id": v["utterance_id"], "start_ms": v["start_ms"], "end_ms": v["end_ms"],
                "emitted_ms": v["emitted_ms"]}

"""A moderator's request for the LLM's sentence on one alert (lc.draft_request, read by the assessor when
DRAFT_MODE=on_demand). Shared by the dashboard's button and the benchmark's simulated moderator."""

from __future__ import annotations

# The alert as the assessor needs it after a restart, with the aspect of its last claim (alerts keep no aspect).
ALERT_JSON = """json_build_object('alert_id', a.alert_id, 'session_id', a.session_id, 'texts', a.texts, 'risk', a.risk,
    'product', a.product, 'emitted_ms', a.emitted_ms,
    'aspect', (SELECT c.aspect FROM claims c WHERE c.claim_id = a.claim_ids[array_length(a.claim_ids, 1)]))"""
# Shown as being written from now on; the assessor's answer replaces the row.
MARK_REQUESTED = ("UPDATE assessments SET source = 'pending', requested_ms = %s "
                  "WHERE alert_id = %s AND source = 'on_request'")


def draft_request(alert: dict, now_ms: int) -> dict:
    return {"v": 1, "alert_id": alert["alert_id"], "session_id": alert["session_id"], "requested_ms": now_ms,
            "alert": alert}

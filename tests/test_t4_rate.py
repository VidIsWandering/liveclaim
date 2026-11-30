import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import t4_rate


def test_last_rating_wins_and_status_counts_only_complete(tmp_path, monkeypatch, capsys):
    drafts = tmp_path / "drafts.jsonl"
    rows = [{"claim": {"text": t, "risk": "CAN_CAN_CU"}, "risk": "CAN_CAN_CU", "cited": [], "reason": "r"}
            for t in ("a", "b")]
    drafts.write_text("".join(json.dumps(r) + "\n" for r in rows))
    a, b = (t4_rate.item_id(r) for r in rows)
    ratings = tmp_path / "ratings.jsonl"
    ratings.write_text("".join(json.dumps(r) + "\n" for r in (
        {"id": a, "law": 2, "evidence": 2}, {"id": a, "law": 5, "evidence": 4}, {"id": b, "law": 3, "evidence": None})))
    monkeypatch.setattr(t4_rate, "DRAFTS", drafts)
    monkeypatch.setattr(t4_rate, "RATINGS", ratings)
    assert t4_rate.ratings()[a]["law"] == 5
    t4_rate.status()
    out = capsys.readouterr().out
    assert out.startswith("1/2 rated") and "both >= 4: 1/1" in out

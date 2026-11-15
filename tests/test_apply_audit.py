import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from apply_audit import apply


def batch(tmp_path, catalog_add, audit, spans=()):
    labels = {"annotator": "Claude Sonnet", "findings": [], "windows": {"2": {
        "spans": list(spans), "skips": {}, "segments": [], "catalog_add": catalog_add}}}
    (tmp_path / "claude_labels.json").write_text(json.dumps(labels), encoding="utf-8")
    lines = [{"auditor": "Claude Opus", "windows": [2]}, *audit]
    (tmp_path / "audit_opus.jsonl").write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")
    return tmp_path


X01 = {"code": "X01", "domain": "skincare", "name": "hộp xanh", "why": "câu 42", "by": "Claude Sonnet"}


def test_a_catalog_drop_removes_the_proposers_entry_and_keeps_it_for_review(tmp_path):
    labels, errors = apply(batch(tmp_path, [X01], [{"window": 2, "kind": "catalog", "code": "X01", "drop": True,
                                                   "why": "khung hình: là P02"}]))
    lab = labels["windows"]["2"]
    assert errors == [] and lab["catalog_add"] == []
    assert lab["catalog_dropped"][0]["why"] == "khung hình: là P02" and "hộp xanh" in lab["catalog_dropped"][0]["before"]


def test_dropping_an_unknown_catalog_entry_is_an_error(tmp_path):
    _, errors = apply(batch(tmp_path, [], [{"window": 2, "kind": "catalog", "code": "X01", "drop": True, "why": "-"}]))
    assert errors == ["W2: no catalog entry X01 to drop"]


def span(rule, nth=1):
    s = {"u": 7, "text": "lúc nào cũng căng bóng", "aspect": "CONG_DUNG", "risk": "CAN_CAN_CU", "rules": [rule],
         "product": "P01", "flags": [], "why": "-", "refs": []}
    return s | ({"nth": nth} if nth > 1 else {})


def test_a_fix_with_nth_changes_that_occurrence_only(tmp_path):
    fixes = [{"window": 2, "u": 7, "kind": "fix", "old": "lúc nào cũng căng bóng", **({"nth": n} if n > 1 else {}),
              "spans": [{k: v for k, v in span("R03", n).items() if k != "u"}]} for n in (1, 2)]
    labels, errors = apply(batch(tmp_path, [], fixes, [span("R12"), span("R12", 2)]))
    got = [(s.get("nth", 1), s["rules"]) for s in labels["windows"]["2"]["spans"]]
    assert errors == [] and got == [(1, ["R03"]), (2, ["R03"])]


def test_a_resolve_after_a_fix_adds_how_the_doubt_was_settled(tmp_path):
    unsure = span("R12") | {"flags": ["UNSURE"]}
    fix = {"window": 2, "u": 7, "kind": "fix", "old": "lúc nào cũng căng bóng",
           "spans": [{k: v for k, v in unsure.items() if k != "u"} | {"why": "giữ UNSURE chờ chốt"}]}
    resolve = {"window": 2, "u": 7, "kind": "resolve", "why": "chủ dự án chốt Q3"}
    labels, errors = apply(batch(tmp_path, [], [fix, resolve], [span("R12")]))
    s = labels["windows"]["2"]["spans"][0]
    assert errors == [] and s["flags"] == []
    assert s["audit"]["kind"] == "fix" and s["why"] == "giữ UNSURE chờ chốt | Chốt sau: chủ dự án chốt Q3"

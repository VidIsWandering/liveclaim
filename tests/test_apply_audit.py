import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from apply_audit import apply


def batch(tmp_path, catalog_add, audit):
    labels = {"annotator": "Claude Sonnet", "findings": [], "windows": {"2": {
        "spans": [], "skips": {}, "segments": [], "catalog_add": catalog_add}}}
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

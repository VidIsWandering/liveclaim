"""Apply an auditor's corrections to the labels proposed for a batch, for the review page.

    uv run python scripts/apply_audit.py data/labeling/main/b00 [--audit audit_opus.jsonl]

Reads <batch>/claude_labels.json (the proposer's labels, built by merge_proposals.py) and the audit
(<batch>/audit_opus.jsonl), and writes <batch>/audited_labels.json: the same labels with every
correction applied and marked with what it replaced and why, so the reviewer sees each change.
Spans and skips the audit does not mention are agreed. Agreed on 19/10/2026: Claude Opus audits
every proposed train window; the user reviews the corrections, the VI_PHAM spans and a fixed
random sample of the agreed spans (labeling_review.py --review audit).

Audit lines (spans in the proposer's format; "nth" picks a later occurrence of the same text):

    {"auditor": "Claude Opus 5.5, 2026-10-19, guideline v3", "windows": [1]}   (one per audit run)
    {"window": 2, "u": 41, "kind": "fix", "old": "<span text>", "spans": [...]}   (at least one span: removing is a drop;
        "nth" on the line picks a later occurrence of "old")
    {"window": 2, "u": 1, "kind": "drop", "old": "<span text>", "skip": "MO_TA", "why": "..."}
        (not a claim; "skip" only when no span is left in the utterance; "nth" picks a later occurrence)
    {"window": 1, "u": 3, "kind": "add", "spans": [...], "replaces_skip": "THAO_TAC"}
    {"window": 2, "u": 25, "kind": "product", "old_product": "P03", "new_product": "P01", "why": "..."}
    {"window": 2, "kind": "segments", "from": [[a, b, code], ...], "to": [[a, b, code], ...], "why": "..."}
    {"window": 2, "u": 20, "kind": "resolve", "why": "..."}   (the doubt behind UNSURE is settled)
    {"window": 2, "u": 110, "kind": "skip", "old": "NGOAI_PHAM_VI", "skip": "MO_TA", "why": "..."}   (another skip code)
    {"window": 2, "kind": "catalog", "code": "X01", "domain": "skincare", "name": "...", "why": "..."}
        (HD1.1: a product the seller introduces that is not in the catalog; X01, X02… per window,
        replaces the proposer's entry with the same code)
    {"window": 2, "kind": "catalog", "code": "X01", "drop": true, "why": "..."}
        (removes the proposer's entry: the product is a catalog entry after all; spans and segments must not use it)
    {"window": 2, "u": 19, "kind": "optional", "why": "..."}  (noted, not applied)
    {"finding": 7, "verdict": "decide", "rec": "..."}         (answer to the proposer's question Q7, --show lists them)
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from labeling_review import catalog_line, skip_ranges, unlabeled_repeats, validate


def summary(s: dict) -> str:
    rules = "+".join(s["rules"]) or "-"
    return f'{s["risk"]} {s["aspect"]} {rules} {s["product"]} «{s["text"]}»'


def show(batch: Path, window: str) -> str:
    """One window as the auditor reads it: catalog and pins, then each utterance with its proposal."""
    labels = json.loads((batch / "claude_labels.json").read_text(encoding="utf-8"))
    lab = labels["windows"][window]
    risk = {"VI_PHAM": "VP", "CAN_CAN_CU": "CC", "KHONG_RUI_RO": "KR"}
    by_u, out = {}, []
    for s in lab["spans"]:
        by_u.setdefault(s["u"], []).append(s)
    skips = skip_ranges(lab["skips"])
    for line in (batch / f"w{window}.txt").read_text(encoding="utf-8").splitlines():
        out.append(line)
        if line.startswith("Thẻ sản phẩm được ghim"):
            out += [f"Thêm vào danh mục (người đề xuất): {catalog_line(c)}" for c in lab.get("catalog_add", [])]
        m = re.match(r"^(\d+) \| \d\d:\d\d \| ", line)
        if not m:
            continue
        u = int(m.group(1))
        for s in by_u.get(u, []):
            flags = f' {{{",".join(s["flags"])}}}' if s["flags"] else ""
            nth = f' nth={s["nth"]}' if s.get("nth", 1) > 1 else ""
            out.append(f'   > {s["aspect"]} {risk[s["risk"]]} {"+".join(s["rules"])} {s["product"]}{flags}{nth}: «{s["text"]}»')
        if u in skips:
            note = lab.get("skip_notes", {}).get(str(u))
            out.append(f"   > skip {skips[u]}" + (f": {note}" if note else ""))
    out.append("Đoạn sản phẩm: " + "; ".join(f"{a}–{b} {c}" for a, b, c, *_ in lab["segments"]))
    out += [f'Câu hỏi {f["id"]}: {f["text"]}' for f in labels["findings"] if f["text"].startswith(f"W{window}:")]
    w = next(x for x in json.loads((batch / "windows.json").read_text(encoding="utf-8")) if str(x["window"]) == window)
    out += [f'Lặp nguyên văn chưa gán: câu {u} «{s["text"]}» (câu {s["u"]}: {summary(s)})'
            for u, s in unlabeled_repeats(w, lab)]
    return "\n".join(out)


def apply(batch: Path, audit_name: str = "audit_opus.jsonl") -> tuple[dict, list[str]]:
    labels = json.loads((batch / "claude_labels.json").read_text(encoding="utf-8"))
    lines = [json.loads(x) for x in (batch / audit_name).read_text(encoding="utf-8").splitlines() if x.strip()]
    heads = [x for x in lines if "auditor" in x]
    auditor = "; ".join(dict.fromkeys(x["auditor"] for x in heads)) or "auditor"
    audited = {str(w) for x in heads for w in x.get("windows", [])}
    errors = [f"W{k}: proposed but not audited" for k in sorted(set(labels["windows"]) - audited)]
    for a in lines:
        if "window" not in a:
            continue
        lab = labels["windows"][str(a["window"])]
        kind, u = a["kind"], a.get("u")
        where = f'W{a["window"]} câu {u}'
        if kind == "fix":
            # Older audits put "nth" only in the new spans, so without a line-level "nth" the first match wins.
            i = next((i for i, s in enumerate(lab["spans"]) if s["u"] == u and s["text"] == a["old"]
                      and ("nth" not in a or s.get("nth", 1) == a["nth"])), None)
            if i is None:
                errors.append(f"{where}: no proposed span «{a['old']}»")
                continue
            if not a["spans"]:
                errors.append(f"{where}: a fix without spans would delete «{a['old']}» unseen; use a drop line")
                continue
            before = summary(lab["spans"][i])
            new = [dict(s, u=u, refs=s.get("refs", []), audit={"kind": "fix", "before": before, "why": s.get("why", "")})
                   for s in a["spans"]]
            lab["spans"][i:i + 1] = new
        elif kind == "drop":
            i = next((i for i, s in enumerate(lab["spans"])
                      if s["u"] == u and s["text"] == a["old"] and s.get("nth", 1) == a.get("nth", 1)), None)
            if i is None:
                errors.append(f"{where}: no proposed span «{a['old']}»")
                continue
            before = summary(lab["spans"].pop(i))
            left = any(s["u"] == u for s in lab["spans"])
            if left == bool(a.get("skip")):
                errors.append(f"{where}: " + ("spans are left, so no skip code" if left else "no span is left: give a skip code"))
            elif not left:
                lab["skips"] = {str(i): c for i, c in skip_ranges(lab["skips"]).items()} | {str(u): a["skip"]}
            lab.setdefault("dropped", []).append({"u": u, "before": before, "skip": a.get("skip"), "why": a["why"]})
        elif kind == "catalog" and a.get("drop"):
            old = next((c for c in lab.get("catalog_add", []) if c["code"] == a["code"]), None)
            if old is None:
                errors.append(f'W{a["window"]}: no catalog entry {a["code"]} to drop')
                continue
            lab["catalog_add"].remove(old)
            lab.setdefault("catalog_dropped", []).append({"before": catalog_line(old), "why": a["why"]})
        elif kind == "catalog":
            entry = {k: a[k] for k in ("code", "domain", "name", "why")} | {"by": "Claude Opus"}
            lab["catalog_add"] = [c for c in lab.get("catalog_add", []) if c["code"] != a["code"]] + [entry]
        elif kind == "add":
            new = [dict(s, u=u, refs=s.get("refs", []), audit={"kind": "add", "why": s.get("why", "")}) for s in a["spans"]]
            at = max((i + 1 for i, s in enumerate(lab["spans"]) if s["u"] <= u), default=0)
            lab["spans"][at:at] = new
            if a.get("replaces_skip"):
                skips = {str(i): c for i, c in skip_ranges(lab["skips"]).items()}
                if skips.pop(str(u), None) != a["replaces_skip"]:
                    errors.append(f"{where}: was not skipped as {a['replaces_skip']}")
                lab["skips"] = skips
                lab.get("skip_notes", {}).pop(str(u), None)
        elif kind == "product":
            hit = [s for s in lab["spans"] if s["u"] == u and s["product"] == a["old_product"]]
            if not hit:
                errors.append(f"{where}: no span with product {a['old_product']}")
            for s in hit:
                s["product"] = a["new_product"]
                if s.get("audit", {}).get("kind") not in ("fix", "add"):  # a corrected span is reviewed with its new product
                    s["audit"] = {"kind": "product", "before": a["old_product"], "why": a["why"]}
        elif kind == "segments":
            frm = [list(x[:3]) for x in a["from"]]
            seg = [list(x[:3]) for x in lab["segments"]]
            i = next((i for i in range(len(seg)) if seg[i:i + len(frm)] == frm), None)
            if i is None:
                errors.append(f"W{a['window']}: segments {frm} not found")
                continue
            lab["segments"][i:i + len(frm)] = [[*x, f"Claude Opus: {a['why']}"] for x in a["to"]]
        elif kind == "resolve":
            hit = [s for s in lab["spans"] if s["u"] == u and "UNSURE" in s["flags"]]
            if not hit:
                errors.append(f"{where}: no UNSURE span to resolve")
            for s in hit:
                s["flags"] = [f for f in s["flags"] if f != "UNSURE"]
                if "audit" in s:  # an earlier fix said the doubt was open; show how it was settled
                    s["audit"]["why"] = f"{s['audit']['why']} | Chốt sau: {a['why']}"
                else:
                    s["audit"] = {"kind": "resolve", "why": a["why"]}
        elif kind == "skip":
            skips = {str(i): c for i, c in skip_ranges(lab["skips"]).items()}
            if skips.get(str(u)) != a["old"]:
                errors.append(f"{where}: was not skipped as {a['old']}")
                continue
            lab["skips"] = skips | {str(u): a["skip"]}
            lab.setdefault("skip_notes", {})[str(u)] = a["why"]
        elif kind != "optional":
            errors.append(f"{where}: unknown audit kind {kind}")
    answers = {f"Q{x['finding']}": x for x in lines if "finding" in x}
    for f in labels["findings"]:
        if f["id"] in answers:
            f["answer"] = answers[f["id"]]["rec"]
            f["verdict"] = answers[f["id"]]["verdict"]
    labels["annotator"] = f'{labels["annotator"]}; audited by {auditor}'
    labels["optional"] = [x for x in lines if x.get("kind") == "optional"]
    return labels, errors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("batch", type=Path)
    ap.add_argument("--audit", default="audit_opus.jsonl")
    ap.add_argument("--show", metavar="WINDOW", help="print one window compactly for the auditor and exit")
    args = ap.parse_args()
    if args.show:
        print(show(args.batch, args.show))
        return
    labels, errors = apply(args.batch, args.audit)
    windows = json.loads((args.batch / "windows.json").read_text(encoding="utf-8"))
    windows = [w for w in windows if str(w["window"]) in labels["windows"]]
    errors += validate(windows, labels)
    (args.batch / "audited_labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=1), encoding="utf-8")
    changed = sum(1 for w in labels["windows"].values() for s in w["spans"] if s.get("audit", {}).get("kind") in ("fix", "add", "product"))
    dropped = sum(len(w.get("dropped", [])) for w in labels["windows"].values())
    added = sum(1 for w in labels["windows"].values() for c in w.get("catalog_add", []) if c["by"] == "Claude Opus")
    print(f"{args.batch / 'audited_labels.json'}: {changed} spans changed or added, {dropped} dropped, "
          f"{added} catalog entries added by the audit")
    for e in errors:
        print("problem:", e)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()

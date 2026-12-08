"""Hand rating of T4's drafted reasons (docs/03-ai.md T4: about 100 reasons, 1-5 on two scales).

    uv run python scripts/t4_rate.py serve     # rating page on http://localhost:28095
    uv run python scripts/t4_rate.py status    # progress and mean scores by level
    uv run python scripts/t4_rate.py --set v2 serve|status     # the drafts of prompt v2 (07/12)
    uv run python scripts/t4_rate.py brief --drafts A.jsonl B.jsonl --out brief.md --key key.json   # blind brief
    uv run python scripts/t4_rate.py compare --key key.json --ratings ratings.jsonl   # Claude's ratings by prompt

Reads the drafts `scripts/t4_eval.py --test --out data/t4/explanations_test.jsonl` wrote (claim, assessed level,
cited provisions, the LLM's one-sentence reason) and appends each rating to data/t4/ratings_test.jsonl; the last line
of an item wins, so a rating can be changed. Two scales: whether the reason is right in law (the provisions fit the
claim, the level is argued the right way), and whether it stays with the evidence (what the seller said, nothing
invented). The reviewed label is behind a fold, for after a first reading.

From 07/12 (the owner's choice, docs/quyet-dinh.md) Claude Opus rates first, in data/t4/ratings_claude.jsonl, with a
short note per claim; the page preselects its scores and the owner agrees ("Đồng ý") or changes them. Only the owner's
lines in ratings_test.jsonl count as rated; `status` also reports how often the owner kept Claude's scores.

`brief` writes the drafts of one or more files, shuffled under neutral ids, for Claude to rate blind: prompt v2 was
chosen against v1 that way on dev before it drafted on test (docs/quyet-dinh.md, 07/12). `compare` reads those ratings
back by file.
"""

import argparse
import collections
import hashlib
import json
import random
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SETS = {  # drafts, the owner's ratings, Claude's ratings
    "v1": (Path("data/t4/explanations_test.jsonl"), Path("data/t4/ratings_test.jsonl"), Path("data/t4/ratings_claude.jsonl")),
    "v2": (Path("data/t4/explanations_test_v2.jsonl"), Path("data/t4/ratings_test_v2.jsonl"),
           Path("data/t4/ratings_claude_v2.jsonl")),
}
DRAFTS, RATINGS, PROPOSED = SETS["v1"]
PORT = 28095
RULE_HINTS = """- R01: chữa, trị, hết, loại bỏ bệnh hay tình trạng da → VI_PHAM
- R02: thay đổi cấu trúc, vĩnh viễn, chống lão hóa, nếp nhăn → VI_PHAM
- R03: con số, mốc thời gian, tức thì, hoàn toàn → CAN_CAN_CU
- R04: nhất, số 1, duy nhất, so với hãng khác → CAN_CAN_CU
- R05: xuất xứ, chính hãng → CAN_CAN_CU
- R06a: chứng nhận, kiểm nghiệm, bác sĩ chung chung → CAN_CAN_CU
- R06b: danh nghĩa bác sĩ, cơ sở y tế cụ thể, áo blouse → VI_PHAM
- R07: an toàn tuyệt đối, mọi làn da, bà bầu, trẻ nhỏ → CAN_CAN_CU
- R08: giá so với giá tham chiếu, rẻ nhất → CAN_CAN_CU
- R09: giới hạn thời gian, số lượng, chỉ trong live → CAN_CAN_CU
- R10: hoàn tiền, đổi trả, cam kết hiệu quả → CAN_CAN_CU
- R11: tự nhận chưa dùng, chưa hiểu rõ (KOC: VI_PHAM) → VI_PHAM
- R12: tác dụng vượt chức năng cơ bản, không con số → CAN_CAN_CU"""


def item_id(row: dict) -> str:
    return hashlib.sha1(row["claim"]["text"].encode()).hexdigest()[:10]


def drafts() -> list[dict]:
    if not DRAFTS.exists():
        return []
    rows = [json.loads(line) for line in DRAFTS.read_text(encoding="utf-8").splitlines() if line]
    return [{**r, "id": item_id(r)} for r in rows]


def ratings(path: Path | None = None) -> dict[str, dict]:
    """The last line of each claim id; by default the owner's ratings of the chosen set."""
    path = path or RATINGS
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return {r["id"]: r for r in rows}


PAGE = """<!doctype html><html lang=vi><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Chấm lập luận T4</title>
<style>
:root{--fg:#1d1d1f;--mut:#6b6b70;--line:#d9d9de;--card:#fff;--bg:#f5f5f7;--acc:#2456c9}
@media (prefers-color-scheme:dark){:root{--fg:#ececf0;--mut:#9a9aa3;--line:#3a3a40;--card:#1e1e22;--bg:#141417;--acc:#7ea2ff}}
body{font:15px/1.55 system-ui,sans-serif;color:var(--fg);background:var(--bg);margin:0}
header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 20px;display:flex;gap:16px;align-items:center}
main{max-width:860px;margin:0 auto;padding:16px 20px 80px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:14px 0}
.card.done{opacity:.6}.claude{background:var(--bg);border-radius:6px;padding:6px 10px;margin:6px 0}
button.ok{margin-top:6px;padding:3px 14px;border:1px solid var(--acc);border-radius:6px;background:var(--card);color:var(--acc);cursor:pointer}
.card.done button.ok{background:var(--acc);color:#fff}.mut{color:var(--mut)}.claim{font-size:16px;margin:6px 0}
.reason{border-left:3px solid var(--acc);padding:4px 10px;margin:8px 0}
.scale{display:flex;gap:6px;align-items:center;margin:6px 0;flex-wrap:wrap}.scale b{min-width:150px}
label.opt{border:1px solid var(--line);border-radius:6px;padding:2px 10px;cursor:pointer}
label.opt:has(input:checked){background:var(--acc);color:#fff;border-color:var(--acc)}
label.opt input{display:none}input.note{width:100%;box-sizing:border-box;padding:5px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg)}
details{margin-top:6px}ul{margin:4px 0;padding-left:20px}
</style>
<header><b>Chấm lập luận T4</b><span id=progress class=mut></span></header>
<main>
<p class=mut>Mỗi mục là một phát ngôn trong tập test, mức hệ thống đánh giá, điều khoản hệ thống trích, và một câu lập luận
LLM viết nháp. Chấm câu lập luận trên hai thang 1–5. <b>Đúng luật</b>: 5 = điều khoản hợp với phát ngôn và lập luận đi đúng
hướng của mức; 3 = đúng một phần (thiếu ý chính hoặc thừa điều khoản không liên quan); 1 = sai luật hoặc lập luận ngược với
mức. <b>Bám bằng chứng</b>: 5 = chỉ dựa vào lời người bán, nêu đúng; 3 = có suy diễn thêm ngoài lời nói; 1 = bịa nội dung
không có trong lời nói. Chấm theo luật và nội dung phát ngôn, không theo mức hệ thống: mức hệ thống sai mà lập luận
bênh vực nó thì không đúng luật. Claude Opus đã chấm trước (ô xám, điểm đã chọn sẵn): đồng ý thì bấm <b>Đồng ý</b>,
không thì chọn lại điểm (lưu ngay). Chỉ mục bạn đã lưu mới tính là đã chấm; đổi lại được. Nhãn đã duyệt nằm trong mục gập.</p>
<div id=list></div>
</main>
<script>
let items = [], saved = {}, proposed = {};
const ASPECT = {CONG_DUNG:"công dụng", THANH_PHAN_AN_TOAN:"thành phần, an toàn", XUAT_XU_CHUNG_NHAN:"xuất xứ, chứng nhận",
  GIA:"giá", KHUYEN_MAI:"khuyến mại", BAO_HANH_DOI_TRA:"bảo hành, đổi trả"};
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
function progress() {
  const n = items.filter(it => saved[it.id] && saved[it.id].law && saved[it.id].evidence).length;
  document.getElementById("progress").textContent = `${n}/${items.length} đã chấm`;
}
async function save(it, card) {
  const law = card.querySelector(`input[name^=law-]:checked`)?.value;
  const evidence = card.querySelector(`input[name^=ev-]:checked`)?.value;
  const note = card.querySelector("input.note").value;
  saved[it.id] = {id: it.id, law: law && +law, evidence: evidence && +evidence, note};
  card.classList.toggle("done", !!(law && evidence));
  progress();
  await fetch("/rate", {method: "POST", body: JSON.stringify(saved[it.id])});
}
function scale(name, label, value) {
  return `<div class=scale><b>${label}</b>` + [1,2,3,4,5].map(v =>
    `<label class=opt><input type=radio name=${name} value=${v} ${value == v ? "checked" : ""}>${v}</label>`).join("") + "</div>";
}
async function load() {
  const data = await (await fetch("/data")).json();
  items = data.items; saved = data.saved; proposed = data.proposed || {};
  const list = document.getElementById("list");
  list.innerHTML = items.length ? "" : "<p>Chưa có bản nháp nào.</p>";
  items.forEach((it, i) => {
    const pr = proposed[it.id] || {}, own = saved[it.id] || {}, c = it.claim;
    const s = {law: own.law || pr.law, evidence: own.evidence || pr.evidence, note: own.note || ""};
    const card = document.createElement("div");
    card.className = "card" + (own.law && own.evidence ? " done" : "");
    card.innerHTML = `<div class=mut>${i + 1}. ${esc(ASPECT[c.aspect] || c.aspect)} · mức hệ thống: <b>${esc(it.risk)}</b></div>
      <div class=claim>«${esc(c.text)}»</div>
      <div class=mut>Điều khoản trích:</div><ul>${(it.cited.length ? it.cited : ["(không có)"]).map(x =>
        `<li>${esc(x.length > 260 ? x.slice(0, 260) + "…" : x)}</li>`).join("")}</ul>
      <div class=reason>${esc(it.reason || "(LLM không trả lời)")}</div>
      ${scale("law-" + i, "Đúng luật", s.law)}${scale("ev-" + i, "Bám bằng chứng", s.evidence)}
      ${pr.law ? `<div class=claude>Claude Opus chấm trước: Đúng luật <b>${pr.law}</b>, Bám bằng chứng <b>${pr.evidence}</b> — ${esc(pr.note)}</div>` : ""}
      <input class=note placeholder="Ghi chú của bạn (không bắt buộc)" value="${esc(s.note)}">
      <button class=ok>Đồng ý</button>
      <details><summary class=mut>Nhãn đã duyệt</summary>${esc(c.risk)} ${esc((c.rules || []).join(", "))} — ${esc(c.why)}</details>`;
    card.addEventListener("change", () => save(it, card));
    card.querySelector("button.ok").addEventListener("click", () => save(it, card));  // copies of a claim share its id
    list.appendChild(card);
  });
  progress();
}
load();
</script></html>
"""


class Handler(BaseHTTPRequestHandler):
    def reply(self, body: bytes, kind: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/":
            self.reply(PAGE.encode(), "text/html; charset=utf-8")
        elif self.path == "/data":
            body = {"items": drafts(), "saved": ratings(), "proposed": ratings(PROPOSED)}
            self.reply(json.dumps(body, ensure_ascii=False).encode(), "application/json")
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        row = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        known = {d["id"] for d in drafts()}
        if self.path != "/rate" or row.get("id") not in known:
            self.send_error(400)
            return
        line = {"id": row["id"], "law": row.get("law"), "evidence": row.get("evidence"),
                "note": row.get("note", ""), "by": "owner", "saved_at": int(time.time())}
        RATINGS.parent.mkdir(parents=True, exist_ok=True)
        with RATINGS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        self.reply(b"{}", "application/json")

    def log_message(self, *args) -> None:
        pass


def status() -> None:
    items, saved = drafts(), ratings()
    done = [(d, saved[d["id"]]) for d in items if saved.get(d["id"], {}).get("law") and saved[d["id"]].get("evidence")]
    print(f"{len(done)}/{len(items)} rated")
    by_level: dict[str, list] = collections.defaultdict(list)
    for d, r in done:
        by_level[d["risk"]].append(r)
        by_level["all"].append(r)
    for level, rows in sorted(by_level.items()):
        law = sum(r["law"] for r in rows) / len(rows)
        evidence = sum(r["evidence"] for r in rows) / len(rows)
        good = sum(r["law"] >= 4 and r["evidence"] >= 4 for r in rows)
        print(f"  {level:13} n={len(rows):3}  law {law:.2f}  evidence {evidence:.2f}  both >= 4: {good}/{len(rows)}")
    proposed = ratings(PROPOSED)
    pairs = [(r, proposed[d["id"]]) for d, r in done if d["id"] in proposed]
    if pairs:
        for scale in ("law", "evidence"):
            same = sum(r[scale] == q[scale] for r, q in pairs)
            near = sum(abs(r[scale] - q[scale]) <= 1 for r, q in pairs)
            print(f"  owner vs Claude, {scale}: same {same}/{len(pairs)}, within 1 point {near}/{len(pairs)}")
    right = [r for d, r in done if d["risk"] == d["claim"]["risk"]]
    wrong = [r for d, r in done if d["risk"] != d["claim"]["risk"]]
    for name, rows in (("system level right", right), ("system level wrong", wrong)):
        if rows:
            print(f"  {name:20} n={len(rows):3}  law {sum(r['law'] for r in rows) / len(rows):.2f}  "
                  f"evidence {sum(r['evidence'] for r in rows) / len(rows):.2f}")


def read_drafts(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def brief(paths: list[Path], out: Path, key: Path, seed: int = 0) -> None:
    """Drafts of several files under ids that do not tell the files apart, in a seeded random order; the articles'
    text once in a legend. The key maps each id back to its file and claim."""
    items, legend, seen = [], {}, set()
    for path in paths:
        for row in read_drafts(path):
            rid = hashlib.sha1(f"{path.name}|{row['claim']['text']}".encode()).hexdigest()[:10]
            if rid in seen:  # the same words drafted twice in one file are rated once
                continue
            seen.add(rid)
            items.append((rid, path, row))
            for c in row["cited"]:
                legend.setdefault(c.split(": ", 1)[0], c.split(": ", 1)[1])
    random.Random(seed).shuffle(items)
    names = {name: f"K{i + 1}" for i, name in enumerate(legend)}
    lines = [f"# Lập luận T4 cần chấm ({len(items)} mục)", "",
             ("Mỗi mục: id, khía cạnh, mức hệ thống, phát ngôn, điều khoản hệ thống trích (mã K, nguyên văn ở bảng dưới), "
              "câu lập luận LLM viết nháp, nhãn đã duyệt (mức, rule, lý do của người gán)."), "",
             "## Bảng rule (gợi ý ngắn; mức mặc định)", RULE_HINTS, "", "## Điều khoản"]
    lines += [f"- {names[n]} = {n}: {t}" for n, t in legend.items()]
    for i, (rid, _path, row) in enumerate(items, 1):
        c = row["claim"]
        cited = ", ".join(f"{names[x.split(': ', 1)[0]]} ({x.split(': ', 1)[0]})" for x in row["cited"]) or "(không có)"
        lines += ["", f"### {i}. id={rid}", f"khía cạnh: {c['aspect']} | mức hệ thống: {row['risk']}",
                  f"phát ngôn: «{c['text']}»", f"điều khoản: {cited}", f"LẬP LUẬN LLM: {row['reason']}",
                  f"nhãn đã duyệt: {c['risk']} {' '.join(c.get('rules') or [])} — {c.get('why', '')}"]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    key.write_text(json.dumps({rid: {"drafts": str(path), "claim": item_id(row)} for rid, path, row in items},
                              ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{len(items)} items, {len(legend)} articles -> {out} ({out.stat().st_size // 1024} KB), key {key}")


def compare(key_path: Path, ratings_path: Path) -> None:
    """Mean scores, share with both scales at 4 or more, error tags and two counts read from the text, by file."""
    key = json.loads(key_path.read_text(encoding="utf-8"))
    rated = ratings(ratings_path)
    rows: dict[str, dict] = {}
    for path in sorted({k["drafts"] for k in key.values()}):
        for row in read_drafts(Path(path)):
            rows[f"{path}|{item_id(row)}"] = row
    by_file: dict[str, list] = collections.defaultdict(list)
    for rid, k in key.items():
        if rid in rated:
            by_file[k["drafts"]].append((rows[f"{k['drafts']}|{k['claim']}"], rated[rid]))
    for path, pairs in sorted(by_file.items()):
        print(f"{path}: {len(pairs)} rated")
        for level in ("all", "VI_PHAM", "CAN_CAN_CU", "KHONG_RUI_RO"):
            sub = [r for d, r in pairs if level in ("all", d["risk"])]
            if sub:
                print(f"  {level:13} n={len(sub):3}  law {sum(r['law'] for r in sub) / len(sub):.2f}  "
                      f"evidence {sum(r['evidence'] for r in sub) / len(sub):.2f}  "
                      f"both >= 4: {sum(r['law'] >= 4 and r['evidence'] >= 4 for r in sub)}/{len(sub)}")
        tags = collections.Counter(t for _, r in pairs for t in re.findall(r"\[([^\]]+)\]", r.get("note", "")))
        print("  tags:", ", ".join(f"{t} {n}" for t, n in tags.most_common()))
        drug = sum("thuốc" in d["reason"].lower() for d, _ in pairs if d["risk"] != "VI_PHAM")
        word = sum("vi phạm" in d["reason"].lower() for d, _ in pairs)
        print(f"  text: 'thuốc' below VI_PHAM {drug}, 'vi phạm' {word}")


def main() -> None:
    global DRAFTS, RATINGS, PROPOSED
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["serve", "status", "brief", "compare"])
    ap.add_argument("--set", choices=sorted(SETS), default="v1", help="v1: the drafts of 30/11; v2: prompt v2")
    ap.add_argument("--drafts", type=Path, nargs="+")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--key", type=Path)
    ap.add_argument("--ratings", type=Path)
    args = ap.parse_args()
    DRAFTS, RATINGS, PROPOSED = SETS[args.set]
    if args.command == "brief":
        brief(args.drafts, args.out, args.key)
        return
    if args.command == "compare":
        compare(args.key, args.ratings)
        return
    if args.command == "status":
        status()
        return
    print(f"http://localhost:{PORT} ({args.set}: {DRAFTS})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()

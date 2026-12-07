"""Hand rating of T4's drafted reasons (docs/03-ai.md T4: about 100 reasons, 1-5 on two scales).

    uv run python scripts/t4_rate.py serve     # rating page on http://localhost:28095
    uv run python scripts/t4_rate.py status    # progress and mean scores by level

Reads the drafts `scripts/t4_eval.py --test --out data/t4/explanations_test.jsonl` wrote (claim, assessed level,
cited provisions, the LLM's one-sentence reason) and appends each rating to data/t4/ratings_test.jsonl; the last line
of an item wins, so a rating can be changed. Two scales: whether the reason is right in law (the provisions fit the
claim, the level is argued the right way), and whether it stays with the evidence (what the seller said, nothing
invented). The reviewed label is behind a fold, for after a first reading.

From 07/12 (the owner's choice, docs/quyet-dinh.md) Claude Opus rates first, in data/t4/ratings_claude.jsonl, with a
short note per claim; the page preselects its scores and the owner agrees ("Đồng ý") or changes them. Only the owner's
lines in ratings_test.jsonl count as rated; `status` also reports how often the owner kept Claude's scores.
"""

import argparse
import collections
import hashlib
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DRAFTS = Path("data/t4/explanations_test.jsonl")
RATINGS = Path("data/t4/ratings_test.jsonl")
PROPOSED = Path("data/t4/ratings_claude.jsonl")
PORT = 28095


def item_id(row: dict) -> str:
    return hashlib.sha1(row["claim"]["text"].encode()).hexdigest()[:10]


def drafts() -> list[dict]:
    if not DRAFTS.exists():
        return []
    rows = [json.loads(line) for line in DRAFTS.read_text(encoding="utf-8").splitlines() if line]
    return [{**r, "id": item_id(r)} for r in rows]


def ratings(path: Path = RATINGS) -> dict[str, dict]:
    """The last line of each claim id."""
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["serve", "status"])
    if ap.parse_args().command == "status":
        status()
        return
    print(f"http://localhost:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()

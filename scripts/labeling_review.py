"""Build a local HTML page to review labels proposed for a set of labeling windows.

    uv run python scripts/labeling_review.py data/labeling/pilot

Reads <dir>/windows.json (window text, as pushed to Label Studio) and <dir>/claude_labels.json
(spans with aspect, risk, rules, product, flags, reason and references; skip codes for the other
utterances; product segments), and writes <dir>/review.html: every utterance with its spans
highlighted, the reason for each decision, review controls (kept in the browser), and an appendix
quoting the guideline sections, the rule table and the legal provisions the rules rest on, read
from docs/ and legal/text/. The page quotes collected speech, so it stays under data/ (not committed).
"""

import argparse
import html
import json
import re
from pathlib import Path

GUIDELINE = Path("docs/annotation-guideline.md")
DATA_DOC = Path("docs/02-du-lieu.md")
LEGAL = Path("legal/text")
GUIDE_SECTIONS = {"HD1.2": "### 1.2", "HD2.1": "### 2.1", "HD2.2": "### 2.2", "HD2.3": "### 2.3",
                  "HD2.4": "### 2.4", "HD2.5": "### 2.5", "HD2.6": "### 2.6"}
# Legal provisions behind the rules (docs/02-du-lieu.md §5.4), quoted from the corpus.
LAWS = {
    "ND342-D4": ("nd-342-2025-ndcp", "#### Điều 4.", "NĐ 342/2025/NĐ-CP, Điều 4"),
    "PL03-MP": ("tt-06-2011-byt", "## Phụ lục số 03-MP", "Thông tư 06/2011/TT-BYT, Phụ lục 03-MP"),
    "LQC-D8": ("vbhn-88-2025-vpqh", "#### Điều 8.", "Luật Quảng cáo (hợp nhất 88/VBHN-VPQH), Điều 8"),
    "LQC-D19": ("vbhn-88-2025-vpqh", "#### Điều 19.", "Luật Quảng cáo (hợp nhất 88/VBHN-VPQH), Điều 19"),
    "LQC-D15a": ("vbhn-88-2025-vpqh", "#### Điều 15a.", "Luật Quảng cáo (hợp nhất 88/VBHN-VPQH), Điều 15a"),
    "LTMDT-D24": ("luat-122-2025-qh15", "#### Điều 24.", "Luật Thương mại điện tử 122/2025/QH15, Điều 24"),
    "ND87-D50": ("nd-87-2026-ndcp", "#### Điều 50.", "NĐ 87/2026/NĐ-CP, Điều 50"),
    "ND87-D51": ("nd-87-2026-ndcp", "#### Điều 51.", "NĐ 87/2026/NĐ-CP, Điều 51"),
    "ND87-D70": ("nd-87-2026-ndcp", "#### Điều 70.", "NĐ 87/2026/NĐ-CP, Điều 70"),
    "VBHN55-D10": ("vbhn-55-2026-bct", "#### Điều 10.", "55/VBHN-BCT (khuyến mại), Điều 10"),
    "VBHN55-D16": ("vbhn-55-2026-bct", "#### Điều 16.", "55/VBHN-BCT (khuyến mại), Điều 16"),
}
RULE_LAWS = {  # which quoted provisions each rule cites, per the rule table
    "R01": ["ND342-D4", "ND87-D70", "PL03-MP"], "R02": ["PL03-MP", "ND342-D4"],
    "R03": ["LQC-D19", "ND342-D4", "LTMDT-D24"], "R04": ["LQC-D8", "ND87-D50"], "R05": ["LQC-D8", "LTMDT-D24"],
    "R06a": ["LQC-D8", "LQC-D19", "LTMDT-D24"], "R06b": ["ND342-D4", "ND87-D70"], "R07": ["LQC-D19", "LTMDT-D24"],
    "R08": ["LQC-D8", "LTMDT-D24", "VBHN55-D10"], "R09": ["LTMDT-D24", "VBHN55-D16"], "R10": ["LTMDT-D24", "LQC-D8"],
    "R11": ["LQC-D15a", "ND87-D51"], "R12": ["ND342-D4"],
}
RISK_CLASS = {"VI_PHAM": "vp", "CAN_CAN_CU": "cc", "KHONG_RUI_RO": "kr"}


def section(text: str, heading: str) -> str:
    """The block from `heading` to the next heading of the same or a higher level."""
    lines = text.splitlines()
    start = next(i for i, x in enumerate(lines) if x.startswith(heading))
    level = len(lines[start]) - len(lines[start].lstrip("#"))
    end = next((j for j in range(start + 1, len(lines))
                if lines[j].startswith("#") and len(lines[j]) - len(lines[j].lstrip("#")) <= level), len(lines))
    return "\n".join(lines[start:end]).strip()


def md(text: str) -> str:
    """Just enough Markdown for the quoted docs: headings, tables, bullets, bold, code, footnote refs."""
    def inline(s: str) -> str:
        s = html.escape(s)
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        s = re.sub(r"`(.+?)`", r"<code>\1</code>", s)
        return re.sub(r"\[\^(\w+)\]", r"<sup>\1</sup>", s)
    out, table = [], []

    def flush():
        if table:
            rows = [r for r in table if not re.fullmatch(r"\|[\s\-|:]+\|", r)]
            cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
            head = "".join(f"<th>{inline(c)}</th>" for c in cells[0])
            body = "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in cells[1:])
            out.append(f"<div class=tw><table><tr>{head}</tr>{body}</table></div>")
            table.clear()
    for line in text.splitlines():
        if line.startswith("|"):
            table.append(line)
            continue
        flush()
        if m := re.match(r"(#+)\s+(.*)", line):
            out.append(f"<h5>{inline(m.group(2))}</h5>")
        elif line.lstrip().startswith(("- ", "• ")):
            out.append(f"<div class=li>• {inline(line.lstrip()[2:])}</div>")
        elif line.strip():
            out.append(f"<p>{inline(line)}</p>")
    flush()
    return "\n".join(out)


def highlight(text: str, spans: list[dict]) -> str:
    pos, parts = 0, []
    for s in sorted(spans, key=lambda s: text.index(s["text"])):
        a = text.index(s["text"])
        parts.append(html.escape(text[pos:a]))
        parts.append(f'<mark class="{RISK_CLASS[s["risk"]]}" title="{s["id"]}">{html.escape(s["text"])}'
                     f'<sub>{s["id"]}</sub></mark>')
        pos = a + len(s["text"])
    parts.append(html.escape(text[pos:]))
    return "".join(parts)


def ref_links(refs: list[str]) -> str:
    links = []
    for r in refs:
        anchor = "HD2.4" if r.startswith("HD2.4") else r
        links.append(f'<a href="#{anchor}">{html.escape(r)}</a>')
    return " ".join(links)


def build(d: Path) -> str:
    windows = json.loads((d / "windows.json").read_text(encoding="utf-8"))
    labels = json.loads((d / "claude_labels.json").read_text(encoding="utf-8"))
    codes = labels["skip_codes"]
    totals = {"spans": 0, "VI_PHAM": 0, "CAN_CAN_CU": 0, "KHONG_RUI_RO": 0, "UNSURE": 0}
    body = []
    for w in windows:
        k = str(w["window"])
        lab = labels["windows"][k]
        utts = w["utterances"]
        by_u: dict[int, list] = {}
        for n, s in enumerate(lab["spans"], 1):
            s["id"] = f"W{k}-{n:02d}"
            by_u.setdefault(s["u"], []).append(s)
            totals["spans"] += 1
            totals[s["risk"]] += 1
            totals["UNSURE"] += "UNSURE" in s["flags"]
        skip_of = {}
        for rng, code in lab["skips"].items():
            a, _, b = rng.partition("-")
            for i in range(int(a), int(b or a) + 1):
                skip_of[i] = code
        seg_rows = "".join(f"<tr><td>{a}–{b}</td><td><b>{c}</b></td><td>{html.escape(why)}</td></tr>"
                           for a, b, c, why in lab["segments"])
        rows = []
        for i, u in enumerate(utts):
            spans = by_u.get(i, [])
            if spans:
                dec = "".join(
                    f'<div class="dec" data-id="{s["id"]}"><div class=dh><b>{s["id"]}</b> '
                    f'<span class="pill {RISK_CLASS[s["risk"]]}">{s["risk"]}</span> {s["aspect"]}'
                    f'{" · " + ", ".join(s["rules"]) if s["rules"] else ""} · {s["product"]}'
                    f'{"".join(f" <span class=flag>{f}</span>" for f in s["flags"])}</div>'
                    f'<div class=why>{html.escape(s["why"])}</div><div class=refs>Căn cứ: {ref_links(s["refs"])}</div>'
                    '<div class=rv><label><input type=radio name="r-' + s["id"] + '" value="ok"> Đồng ý</label>'
                    '<label><input type=radio name="r-' + s["id"] + '" value="fix"> Cần sửa</label>'
                    '<label><input type=radio name="r-' + s["id"] + '" value="unsure"> Phân vân</label>'
                    f'<input class=note placeholder="Ghi chú (nên sửa thành gì, vì sao)" data-note="{s["id"]}"></div></div>'
                    for s in spans)
                rows.append(f"<tr class=has><td class=n>{i}</td><td class=t>{u['time']}</td>"
                            f"<td class=x>{highlight(u['text'], spans)}</td><td>{dec}</td></tr>")
            else:
                code = skip_of.get(i, "?")
                note = lab.get("skip_notes", {}).get(str(i), "")
                rows.append(f"<tr class=skip><td class=n>{i}</td><td class=t>{u['time']}</td><td class=x>{html.escape(u['text'])}</td>"
                            f'<td><span class=code title="{html.escape(codes.get(code, ["?"])[0])}">{code}</span>'
                            f'{" " + html.escape(note) if note else ""}</td></tr>')
        body.append(f"""<section id="w{k}"><h2>Đoạn {k}: {html.escape(w['title'])}</h2>
<details><summary>Danh mục sản phẩm của phiên</summary><pre class=cat>{html.escape(w['catalog_text'])}</pre></details>
<h3>Lớp B: đoạn sản phẩm</h3><div class=tw><table class=seg><tr><th>Thời gian</th><th>Mã</th><th>Lý do</th></tr>{seg_rows}</table></div>
<h3>Lớp A: phát ngôn ({len(lab['spans'])} span)</h3>
<label class=tog><input type=checkbox class=hideskip> Ẩn các câu không gán nhãn</label>
<div class=tw><table class=utt><tr><th>#</th><th>Giờ</th><th>Câu nói (PhoWhisper)</th><th>Quyết định và lý do</th></tr>{''.join(rows)}</table></div></section>""")

    guide = GUIDELINE.read_text(encoding="utf-8")
    appendix = ['<section id="appA"><h2>Phụ lục A: guideline v1 (trích nguyên văn)</h2>']
    for key, head in GUIDE_SECTIONS.items():
        appendix.append(f'<details id="{key}"><summary>{key}: {html.escape(section(guide, head).splitlines()[0].lstrip("# "))}</summary>'
                        f'<div class=q>{md(section(guide, head))}</div></details>')
    rule_table = section(DATA_DOC.read_text(encoding="utf-8"), "### 5.4")
    appendix.append(f'</section><section id="appB"><h2>Phụ lục B: bảng quy tắc rủi ro (docs/02-du-lieu.md §5.4)</h2><div class=q>{md(rule_table)}</div>')
    appendix.append("<p>Văn bản luật mà từng rule viện dẫn:</p><ul>" + "".join(
        f'<li id="{r}"><b>{r}</b>: ' + ", ".join(f'<a href="#{law}">{LAWS[law][2]}</a>' for law in laws) + "</li>"
        for r, laws in RULE_LAWS.items()) + "</ul></section>")
    appendix.append('<section id="appC"><h2>Phụ lục C: văn bản luật (trích nguyên văn từ kho luật của dự án)</h2>'
                    "<p>Nguồn: <code>legal/text/</code>, trích từ bản gốc trên Công báo; hiệu lực kiểm tra ngày 11/10/2026 "
                    "(<code>docs/08-kho-luat.md</code>).</p>")
    for key, (doc, head, title) in LAWS.items():
        text = section((LEGAL / f"{doc}.md").read_text(encoding="utf-8"), head)
        appendix.append(f'<details id="{key}"><summary>{html.escape(title)}</summary><div class=q>{md(text)}</div></details>')
    appendix.append("</section>")

    findings = labels.get("findings", [])
    find_html = "".join(f"<li><b>{html.escape(f['id'])}</b>: {html.escape(f['text'])}</li>" for f in findings)
    legend = "".join(f"<tr><td><span class=code>{c}</span></td><td>{html.escape(v[0])}</td><td>{ref_links([v[1]])}</td></tr>"
                     for c, v in codes.items())
    return TEMPLATE.format(
        annotator=html.escape(labels["annotator"]), spans=totals["spans"], vp=totals["VI_PHAM"], cc=totals["CAN_CAN_CU"],
        kr=totals["KHONG_RUI_RO"], unsure=totals["UNSURE"], utts=sum(len(w["utterances"]) for w in windows),
        findings=find_html, legend=legend, body="\n".join(body), appendix="\n".join(appendix))


TEMPLATE = """<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Duyệt nhãn vòng thử</title><style>
:root{{--bg:#fbfbf8;--fg:#1f2328;--mut:#5d636b;--line:#d8dadd;--card:#ffffff;--vp:#f8d0cc;--cc:#fbe7b5;--kr:#d7ecd9;--acc:#2b5fb3}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#16181b;--fg:#e6e6e3;--mut:#a1a7ad;--line:#33373d;--card:#1e2125;--vp:#6b2d27;--cc:#5f4a14;--kr:#24472b;--acc:#8cb4ff}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;padding:0 16px 80px}}
main{{max-width:1180px;margin:auto}} h1{{font-size:24px;margin:24px 0 4px}} h2{{font-size:19px;margin:36px 0 8px;border-top:1px solid var(--line);padding-top:18px}}
h3{{font-size:16px;margin:18px 0 6px}} h5{{font-size:14px;margin:12px 0 4px}} a{{color:var(--acc)}} .mut{{color:var(--mut)}}
.tw{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;background:var(--card)}} th,td{{border:1px solid var(--line);padding:6px 8px;vertical-align:top;text-align:left}}
th{{font-size:13px;color:var(--mut)}} td.n,td.t{{white-space:nowrap;color:var(--mut);font-size:13px}} td.x{{width:44%}}
mark{{color:inherit;border-radius:3px;padding:0 2px}} mark.vp,.pill.vp{{background:var(--vp)}} mark.cc,.pill.cc{{background:var(--cc)}} mark.kr,.pill.kr{{background:var(--kr)}}
mark sub{{font-size:10px;color:var(--mut);margin-left:2px}} .pill{{border-radius:9px;padding:0 6px;font-size:12px}}
.dec{{border-bottom:1px dashed var(--line);padding:4px 0 8px;margin-bottom:6px}} .dec:last-child{{border:0}} .why{{margin:3px 0}}
.refs{{font-size:12.5px;color:var(--mut)}} .flag{{font-size:11px;border:1px solid var(--line);border-radius:6px;padding:0 4px}}
.code{{font-family:ui-monospace,monospace;font-size:12px;background:var(--line);border-radius:4px;padding:0 4px}} tr.skip td.x{{color:var(--mut)}}
.rv{{display:flex;flex-wrap:wrap;gap:10px;align-items:center;font-size:13px;margin-top:4px}} .rv .note{{flex:1;min-width:180px;padding:3px 6px;background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:4px}}
.dec.ok{{opacity:.6}} .dec.fix{{outline:2px solid #d9534f;outline-offset:2px}} .dec.unsure{{outline:2px solid #e0a800;outline-offset:2px}}
details{{background:var(--card);border:1px solid var(--line);border-radius:6px;margin:6px 0;padding:6px 10px}} summary{{cursor:pointer;font-weight:600}}
.q p{{margin:4px 0}} .q .li{{margin:2px 0 2px 8px}} pre.cat{{white-space:pre-wrap;font-size:13px}} .tog{{font-size:13px;color:var(--mut)}}
.bar{{position:sticky;top:0;background:var(--bg);padding:8px 0;border-bottom:1px solid var(--line);display:flex;gap:12px;flex-wrap:wrap;align-items:center;z-index:2}}
button{{font:inherit;padding:4px 10px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg);cursor:pointer}}
textarea{{width:100%;min-height:120px;background:var(--card);color:var(--fg);border:1px solid var(--line)}}
</style></head><body><main>
<h1>Duyệt nhãn vòng thử ViLiveClaim</h1>
<p class=mut>Người gán: {annotator}. {utts} câu nói, {spans} span: VI_PHAM {vp}, CAN_CAN_CU {cc}, KHONG_RUI_RO {kr}; {unsure} span gắn UNSURE.</p>
<div class=bar><a href="#guide">Cách duyệt</a><a href="#w1">Đoạn 1</a><a href="#w2">Đoạn 2</a><a href="#w3">Đoạn 3</a><a href="#appA">Guideline</a><a href="#appB">Bảng rule</a><a href="#appC">Văn bản luật</a>
<span id=progress class=mut></span><button id=copy>Sao chép phản hồi</button></div>
<section id=guide><h2>Cách duyệt</h2>
<p>Mỗi span có mã (ví dụ W1-05), màu theo mức rủi ro: <mark class=vp>VI_PHAM</mark> <mark class=cc>CAN_CAN_CU</mark> <mark class=kr>KHONG_RUI_RO</mark>. Cột phải ghi khía cạnh, rule, sản phẩm, cờ, lý do và căn cứ (bấm để xem nguyên văn ở phụ lục). Câu không gán nhãn có mã lý do (rê chuột để xem giải thích).</p>
<p>Chọn <b>Đồng ý</b>, <b>Cần sửa</b> hay <b>Phân vân</b> cho từng span, ghi chú khi cần. Trình duyệt tự lưu lựa chọn trên máy này. Xong, bấm <b>Sao chép phản hồi</b> và dán vào chat: tôi sẽ sửa theo đó rồi đưa nhãn vào Label Studio. Nếu thấy câu nào lẽ ra phải gán mà tôi bỏ qua, ghi số đoạn và số câu vào chat.</p>
<h3>Những điểm guideline chưa rõ, tôi đã gặp khi gán</h3><ul>{findings}</ul>
<details><summary>Mã lý do cho câu không gán nhãn</summary><div class=tw><table><tr><th>Mã</th><th>Nghĩa</th><th>Căn cứ</th></tr>{legend}</table></div></details>
</section>
{body}
{appendix}
<section><h2>Phản hồi</h2><textarea id=out readonly placeholder="Bấm 'Sao chép phản hồi' để tạo nội dung"></textarea></section>
</main><script>
const KEY = "liveclaim-pilot-review-v1";
let state = {{}};
try {{ state = JSON.parse(localStorage.getItem(KEY) || "{{}}"); }} catch (e) {{ state = {{}}; }}
function save() {{ try {{ localStorage.setItem(KEY, JSON.stringify(state)); }} catch (e) {{}} paint(); }}
function paint() {{
  let done = 0, total = 0;
  document.querySelectorAll(".dec").forEach(d => {{
    const id = d.dataset.id, s = state[id] || {{}};
    total++; if (s.v) done++;
    d.classList.remove("ok", "fix", "unsure"); if (s.v) d.classList.add(s.v);
    d.querySelectorAll("input[type=radio]").forEach(r => r.checked = (r.value === s.v));
    const n = d.querySelector(".note"); if (document.activeElement !== n) n.value = s.note || "";
  }});
  document.getElementById("progress").textContent = `Đã duyệt ${{done}}/${{total}} span`;
}}
document.addEventListener("change", e => {{
  const d = e.target.closest(".dec");
  if (e.target.type === "radio" && d) {{ (state[d.dataset.id] ||= {{}}).v = e.target.value; save(); }}
  if (e.target.classList.contains("hideskip")) e.target.closest("section").querySelectorAll("tr.skip").forEach(r => r.style.display = e.target.checked ? "none" : "");
}});
document.addEventListener("input", e => {{
  if (e.target.classList.contains("note")) {{ (state[e.target.dataset.note] ||= {{}}).note = e.target.value; save(); }}
}});
document.getElementById("copy").onclick = async () => {{
  const lines = [];
  let ok = 0;
  document.querySelectorAll(".dec").forEach(d => {{
    const s = state[d.dataset.id] || {{}};
    if (s.v === "ok") ok++;
    else lines.push(`${{d.dataset.id}}: ${{s.v === "fix" ? "CẦN SỬA" : s.v === "unsure" ? "PHÂN VÂN" : "chưa chọn"}}${{s.note ? " — " + s.note : ""}}`);
  }});
  const total = document.querySelectorAll(".dec").length;
  const text = `Phản hồi vòng thử: đồng ý ${{ok}}/${{total}} span.\\n` + (lines.join("\\n") || "Không có span cần sửa.");
  document.getElementById("out").value = text;
  try {{ await navigator.clipboard.writeText(text); document.getElementById("copy").textContent = "Đã sao chép"; }}
  catch (e) {{ document.getElementById("out").select(); }}
}};
paint();
</script></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dir", type=Path)
    args = ap.parse_args()
    out = args.dir / "review.html"
    out.write_text(build(args.dir), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

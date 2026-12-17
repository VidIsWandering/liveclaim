"""Build a local HTML page to review labels proposed for a set of labeling windows.

    uv run python scripts/labeling_review.py data/labeling/pilot
    uv run python scripts/labeling_review.py data/labeling/main/b00 [--review all|selective|audit]
    uv run python scripts/labeling_review.py data/labeling/main/d01 --review delta --out review_delta.html

Reads <dir>/windows.json (window text, as pushed to Label Studio) and <dir>/claude_labels.json
(spans with aspect, risk, rules, product, flags, reason and references; skip codes for the other
utterances; product segments), and writes <dir>/review.html: every utterance with its spans
highlighted, the reason for each decision, review controls (kept in the browser), and an appendix
quoting the guideline sections, the rule table and the legal provisions the rules rest on, read
from docs/ and legal/text/. The page quotes collected speech, so it stays under data/ (not committed).
Once scripts/apply_audit.py has written <dir>/audited_labels.json, every mode shows those labels with the
audit notes. `delta` is for a batch whose Sonnet proposal the owner already reviewed in full: only what the
audit changed (fix, add, product, drop) is required.

The labels are checked first (coverage, exact span text, known codes, segments covering the window);
problems are printed and listed at the top of the page. In selective review (the default for a batch
of train windows, agreed on 19/10/2026) the spans to review are those flagged UNSURE, the VI_PHAM
spans, the spans where the rule engine disagrees, skipped utterances where the rule engine finds a
cue, and a fixed 20% sample of the other spans that measures how often the rest is wrong.
"""

import argparse
import html
import json
import re
import zlib
from pathlib import Path

from liveclaim.rules.engine import match

# The full Vietnamese guideline and the data notes holding its rule table ship with the dataset, under data/.
GUIDELINE = Path("data/guideline/annotation-guideline.md")
DATA_DOC = Path("data/guideline/data-notes.md")
LEGAL = Path("legal/text")
GUIDE_SECTIONS = {"HD1.2": "### 1.2", "HD2.1": "### 2.1", "HD2.2": "### 2.2", "HD2.3": "### 2.3",
                  "HD2.4": "### 2.4", "HD2.5": "### 2.5", "HD2.6": "### 2.6"}
# Legal provisions behind the rules (docs/dataset.md), quoted from the corpus.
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
    "R11": ["LQC-D15a", "ND87-D51"], "R12": ["ND342-D4", "ND87-D70"],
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


def locate(text: str, span: dict) -> int:
    """Start of the span in the utterance; "nth" (1-based) picks a later occurrence of the same words."""
    a = -1
    for _ in range(span.get("nth", 1)):
        a = text.find(span["text"], a + 1)
        if a < 0:
            raise ValueError(f"«{span['text']}» does not occur {span.get('nth', 1)} times")
    return a


def highlight(text: str, spans: list[dict]) -> str:
    pos, parts = 0, []
    for s in sorted(spans, key=lambda s: locate(text, s)):
        a = locate(text, s)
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


ASPECTS = {"CONG_DUNG", "THANH_PHAN_AN_TOAN", "XUAT_XU_CHUNG_NHAN", "GIA", "KHUYEN_MAI", "BAO_HANH_DOI_TRA"}
RULES = {"R01", "R02", "R03", "R04", "R05", "R06a", "R06b", "R07", "R08", "R09", "R10", "R11", "R12"}
FLAGS = {"ASR_ERROR", "ASR_UNREADABLE", "UNSURE"}
DOMAINS = {"skincare", "bodycare", "ngoai_pham_vi"}  # catalog groups (HD1.1)


def catalog_line(c: dict) -> str:
    """A catalog entry added while labeling (HD1.1), as the auditor and the reviewer read it."""
    return f'{c["code"]} [{c["domain"]}] {c["name"]}: {c["why"]}'


def review_block(sid: str, head: str, body: str = "", choices: tuple = ("Đồng ý", "Cần sửa", "Phân vân"),
                 placeholder: str = "Ghi chú (nên sửa thành gì, vì sao)") -> str:
    """One required review item that is not a span: a check, a dropped span or a catalog entry."""
    radios = "".join(f'<label><input type=radio name="r-{sid}" value="{v}"> {c}</label>'
                     for v, c in zip(("ok", "fix", "unsure"), choices))
    return (f'<div class="dec" data-id="{sid}" data-need="1"><div class=dh><b>{sid}</b> {head}</div>{body}'
            f'<div class=rv>{radios}<input class=note placeholder="{placeholder}" data-note="{sid}"></div></div>')
LEVEL_ORDER = {"KHONG_RUI_RO": 0, "CAN_CAN_CU": 1, "VI_PHAM": 2}
SAMPLE_EVERY = 5  # 20% sample in selective review


def mmss_ms(t: str) -> int:
    m, s_ = t.split(":")
    return (int(m) * 60 + int(s_)) * 1000


def skip_ranges(skips: dict) -> dict[int, str]:
    out = {}
    for rng, code in skips.items():
        a, _, b = str(rng).partition("-")
        for i in range(int(a), int(b or a) + 1):
            out[i] = code
    return out


def unlabeled_repeats(w: dict, lab: dict, min_words: int = 2) -> list[tuple[int, dict]]:
    """Words labeled as a span somewhere in the window that occur again, untouched by any span.

    Sellers repeat their pitch lines word for word and a proposer tends to label only some of the
    repeats (b02, b05, b09), while HD2.1 wants a span for each. Returns (utterance, labeled span)
    pairs; occurrences in OUT_OF_DOMAIN segments are left out.
    """
    utts, skipped = w["utterances"], skip_ranges(lab.get("skips", {}))
    taken: dict[int, list[tuple[int, int]]] = {}
    for s in lab.get("spans", []):
        try:
            a = locate(utts[s["u"]]["text"], s)
        except (ValueError, IndexError, KeyError, TypeError):
            continue
        taken.setdefault(s["u"], []).append((a, a + len(s["text"])))
    examples: dict[str, dict] = {}
    for s in sorted(lab.get("spans", []), key=lambda s: -len(s.get("text", ""))):
        if len(s.get("text", "").split()) >= min_words:
            examples.setdefault(s["text"], s)
    out = []
    for u, utt in enumerate(utts):
        if skipped.get(u) == "NGOAI_PHAM_VI":
            continue
        text, used = utt["text"], list(taken.get(u, []))
        for t, s in examples.items():
            a = text.find(t)
            while a >= 0:
                b = a + len(t)
                whole = (a == 0 or not text[a - 1].isalnum()) and (b == len(text) or not text[b].isalnum())
                if whole and not any(x < b and a < y for x, y in used):
                    out.append((u, s))
                    used.append((a, b))
                a = text.find(t, a + 1)
    return out


def validate(windows: list[dict], labels: dict) -> list[str]:
    """Problems that would make the labels wrong or the page misleading."""
    problems, codes = [], labels.get("skip_codes", {})
    for w in windows:
        k = str(w["window"])
        lab = labels.get("windows", {}).get(k)
        if lab is None:
            problems.append(f"W{k}: no labels")
            continue
        added = [c.get("code") for c in lab.get("catalog_add", [])]
        utts, products = w["utterances"], set(re.findall(r"^(P\d+)", w["catalog_text"], re.MULTILINE)) | set(added)
        if [c for c in added if not re.fullmatch(r"X\d\d", str(c))] or len(set(added)) < len(added):
            problems.append(f"W{k}: added catalog codes must be X01, X02… without repeats: {added}")
        for c in lab.get("catalog_add", []):
            if c.get("domain") not in DOMAINS or not c.get("name") or not c.get("why"):
                problems.append(f"W{k}: catalog entry {c.get('code')} needs a domain in {sorted(DOMAINS)}, a name and a why")
        with_span = set()
        for n, sp in enumerate(lab.get("spans", []), 1):
            where = f"W{k}-{n:02d} (câu {sp.get('u')})"
            u = sp.get("u")
            if not isinstance(u, int) or not 0 <= u < len(utts):
                problems.append(f"{where}: utterance index out of range")
                continue
            with_span.add(u)
            if not sp.get("text") or utts[u]["text"].count(sp["text"]) < sp.get("nth", 1):
                problems.append(f"{where}: span text is not in the utterance")
            if sp.get("aspect") not in ASPECTS:
                problems.append(f"{where}: unknown aspect {sp.get('aspect')}")
            if sp.get("risk") not in LEVEL_ORDER:
                problems.append(f"{where}: unknown risk {sp.get('risk')}")
            rules = set(sp.get("rules", []))
            if rules - RULES or (sp.get("risk") == "KHONG_RUI_RO") != (not rules):
                problems.append(f"{where}: rules {sorted(rules)} do not fit risk {sp.get('risk')}")
            if sp.get("product") not in products | {"MULTI", "UNKNOWN"}:
                problems.append(f"{where}: unknown product {sp.get('product')}")
            if set(sp.get("flags", [])) - FLAGS:
                problems.append(f"{where}: unknown flag {sorted(set(sp['flags']) - FLAGS)}")
        skipped = skip_ranges(lab.get("skips", {}))
        both = sorted(with_span & set(skipped))
        missing = sorted(set(range(len(utts))) - with_span - set(skipped))
        if both:
            problems.append(f"W{k}: utterances both labeled and skipped: {both}")
        if missing:
            problems.append(f"W{k}: utterances with neither a span nor a skip code: {missing}")
        if unknown := sorted({c for c in skipped.values() if c not in codes}):
            problems.append(f"W{k}: unknown skip codes {unknown}")
        seg = lab.get("segments", [])
        try:
            bounds = [(mmss_ms(a), mmss_ms(b)) for a, b, *_ in seg]
            ok = bool(bounds) and bounds[0][0] == 0 and bounds[-1][1] == 600_000 and all(
                bounds[i][1] == bounds[i + 1][0] for i in range(len(bounds) - 1))
        except (ValueError, TypeError):
            ok = False
        if not ok:
            problems.append(f"W{k}: segments do not cover 00:00–10:00 without gaps")
        if bad := sorted({c for _, _, c, *_ in seg if c not in products | {"NONE", "OUT_OF_DOMAIN"}}):
            problems.append(f"W{k}: unknown segment codes {bad}")
    return problems


def engine_view(text: str) -> tuple[str | None, list[str]]:
    hits = match(text)
    if not hits:
        return None, []
    top = max(hits, key=lambda h: LEVEL_ORDER[h.level])
    return top.level, sorted({h.rule for h in hits})


AUDIT_NEED = {"fix": "Claude Opus sửa", "add": "Claude Opus thêm", "product": "Claude Opus đổi sản phẩm"}
BULK_MIN = 5  # this many spans of a window moved from one product to the same other one: reviewed as one item


def bulk_moves(spans: list[dict]) -> dict[tuple[str, str], list[dict]]:
    """Product changes the audit made to many spans at once (a whole segment on the wrong catalog entry)."""
    moves: dict[tuple[str, str], list[dict]] = {}
    for s in spans:
        if s.get("audit", {}).get("kind") == "product":
            moves.setdefault((s["audit"]["before"], s["product"]), []).append(s)
    return {k: v for k, v in moves.items() if len(v) >= BULK_MIN}


def review_reason(sp: dict, batch: str, review: str = "selective", bulk: frozenset = frozenset()) -> str | None:
    """Why a span is in the selective or audit review, or None.

    Audit review (agreed 19/10/2026): Claude Opus has checked every span, so the reviewer sees its
    corrections, the VI_PHAM spans and the 20% sample; the rule engine is not a reason any more.
    A product change in `bulk` (see bulk_moves) is reviewed once for the whole move."""
    kind = sp.get("audit", {}).get("kind")
    if review in ("audit", "delta") and kind in AUDIT_NEED and not (kind == "product" and (sp["audit"]["before"], sp["product"]) in bulk):
        return AUDIT_NEED[kind]
    if review == "delta":  # the owner agreed to everything else in the Sonnet proposal
        return None
    if "UNSURE" in sp["flags"]:
        return "UNSURE"
    if sp["risk"] == "VI_PHAM":
        return "VI_PHAM"
    level, rules = engine_view(sp["text"]) if review == "selective" else (None, [])
    if level and (LEVEL_ORDER[level] != LEVEL_ORDER[sp["risk"]] or not set(rules) & set(sp["rules"])):
        return f"rule engine: {level} ({', '.join(rules)})"
    if zlib.crc32(f"{batch}/{sp['id']}".encode()) % SAMPLE_EVERY == 0:
        return "mẫu ngẫu nhiên 20%"
    return None


def audit_note(sp: dict) -> str:
    a = sp.get("audit")
    if not a:
        return ""
    before = {"fix": f"Sonnet đề xuất: {a.get('before', '')}", "product": f"Sonnet đề xuất mã {a.get('before', '')}",
              "add": "Sonnet không gán span này"}.get(a["kind"], "")
    why = a["why"] if a["kind"] in ("product", "resolve") else ""  # a corrected or added span shows its own reason above
    return (f'<div class=aud><b>Claude Opus</b>: {html.escape(before)}{". " if before and why else ""}'
            f'{html.escape(why)}</div>')


def appendix_html() -> str:
    """Guideline sections, the rule table and the legal provisions the rules rest on, quoted from docs/ and legal/text/."""
    guide = GUIDELINE.read_text(encoding="utf-8")
    appendix = ['<section id="appA"><h2>Phụ lục A: guideline (trích nguyên văn bản hiện hành)</h2>']
    for key, head in GUIDE_SECTIONS.items():
        appendix.append(f'<details id="{key}"><summary>{key}: {html.escape(section(guide, head).splitlines()[0].lstrip("# "))}</summary>'
                        f'<div class=q>{md(section(guide, head))}</div></details>')
    rule_table = section(DATA_DOC.read_text(encoding="utf-8"), "### 5.4")
    appendix.append(f'</section><section id="appB"><h2>Phụ lục B: bảng quy tắc rủi ro (docs/dataset.md)</h2><div class=q>{md(rule_table)}</div>')
    appendix.append("<p>Văn bản luật mà từng rule viện dẫn:</p><ul>" + "".join(
        f'<li id="{r}"><b>{r}</b>: ' + ", ".join(f'<a href="#{law}">{LAWS[law][2]}</a>' for law in laws) + "</li>"
        for r, laws in RULE_LAWS.items()) + "</ul></section>")
    appendix.append('<section id="appC"><h2>Phụ lục C: văn bản luật (trích nguyên văn từ kho luật của dự án)</h2>'
                    "<p>Nguồn: <code>legal/text/</code>, trích từ bản gốc trên Công báo; hiệu lực kiểm tra ngày 11/10/2026 "
                    "(<code>docs/dataset.md</code>).</p>")
    for key, (doc, head, title) in LAWS.items():
        text = section((LEGAL / f"{doc}.md").read_text(encoding="utf-8"), head)
        appendix.append(f'<details id="{key}"><summary>{html.escape(title)}</summary><div class=q>{md(text)}</div></details>')
    appendix.append("</section>")
    return "\n".join(appendix)


def build(d: Path, review: str = "all") -> tuple[str, list[str]]:
    windows = json.loads((d / "windows.json").read_text(encoding="utf-8"))
    audited = (d / "audited_labels.json").exists()  # "all" too: a full review must see the audited labels
    labels = json.loads((d / ("audited_labels.json" if audited else "claude_labels.json")).read_text(encoding="utf-8"))
    codes = labels["skip_codes"]
    windows = [w for w in windows if (lab := labels["windows"].get(str(w["window"]))) and (lab["spans"] or lab["skips"])]  # not proposed yet: left out
    problems = validate(windows, labels)
    need_total = 0
    totals = {"spans": 0, "VI_PHAM": 0, "CAN_CAN_CU": 0, "KHONG_RUI_RO": 0, "UNSURE": 0}
    body = []
    for w in windows:
        k = str(w["window"])
        lab = labels["windows"][k]
        utts = w["utterances"]
        by_u: dict[int, list] = {}
        moves = bulk_moves(lab["spans"]) if review in ("audit", "delta") else {}
        for n, s in enumerate(lab["spans"], 1):
            s["id"] = f"W{k}-{n:02d}"
            if not (isinstance(s.get("u"), int) and 0 <= s["u"] < len(utts) and s.get("text") and utts[s["u"]]["text"].count(s["text"]) >= s.get("nth", 1)):
                continue  # listed in problems; left off the page so the rest still renders
            s["need"] = review_reason(s, d.name, review, frozenset(moves)) if review in ("selective", "audit", "delta") else "all"
            s["badge"] = f' <span class=need>Cần duyệt: {html.escape(s["need"])}</span>' if s["need"] not in (None, "all") else ""
            need_total += bool(s["need"])
            by_u.setdefault(s["u"], []).append(s)
            totals["spans"] += 1
            totals[s["risk"]] += 1
            totals["UNSURE"] += "UNSURE" in s["flags"]
        drops: dict[int, str] = {}
        for i, x in enumerate(lab.get("dropped", [])):  # always required: the span is gone from the page otherwise
            need_total += 1
            skip = f' Câu chuyển thành <span class=code>{x["skip"]}</span>.' if x.get("skip") else ""
            drops[x["u"]] = drops.get(x["u"], "") + review_block(
                f"W{k}-d{i + 1:02d}", "<span class=need>Cần duyệt: Claude Opus bỏ span</span>",
                f'<div class=aud><b>Claude Opus</b>: Sonnet đề xuất: {html.escape(x["before"])}. {html.escape(x["why"])}{skip}</div>',
                ("Đồng ý bỏ", "Giữ span", "Phân vân"), "Nếu giữ: span, khía cạnh, mức")
        added = "".join(review_block(
            f"W{k}-{c['code']}", f"<span class=need>Cần duyệt: {html.escape(c['by'])} thêm vào danh mục</span>",
            f"<div class=why>{html.escape(catalog_line(c))}</div>") for c in lab.get("catalog_add", []))
        added += "".join(review_block(
            f"W{k}-xd{i + 1:02d}", "<span class=need>Cần duyệt: Claude Opus bỏ mục danh mục</span>",
            f'<div class=aud><b>Claude Opus</b>: Sonnet thêm: {html.escape(x["before"])}. {html.escape(x["why"])}</div>',
            ("Đồng ý bỏ", "Giữ mục", "Phân vân")) for i, x in enumerate(lab.get("catalog_dropped", [])))
        need_total += len(lab.get("catalog_add", [])) + len(lab.get("catalog_dropped", []))
        added = f"<h3>Sản phẩm thêm vào danh mục (HD1.1)</h3>{added}" if added else ""
        bulk = ""
        for (old, new), group in moves.items():
            need_total += 1
            bulk += review_block(
                f"W{k}-m{old}-{new}", f"<span class=need>Cần duyệt: Claude Opus đổi {old} → {new} cho {len(group)} span</span>",
                f"<div class=aud><b>Claude Opus</b>: {html.escape(group[0]['audit']['why'])}</div>"
                f"<div class=why>Câu: {', '.join(str(s['u']) for s in group)}. Từng span vẫn ghi mã cũ ở dòng Claude Opus; "
                "chỉ cần đánh dấu span nào không thuộc " + html.escape(new) + ".</div>")
        added += f"<h3>Đổi sản phẩm hàng loạt</h3>{bulk}" if bulk else ""
        skip_of = skip_ranges(lab["skips"])
        seg_rows = "".join(f"<tr><td>{a}–{b}</td><td><b>{c}</b></td><td>{html.escape(why)}</td></tr>"
                           for a, b, c, why in lab["segments"])
        rows = []
        for i, u in enumerate(utts):
            spans = by_u.get(i, [])
            if spans:
                dec = "".join(
                    f'<div class="dec" data-id="{s["id"]}" data-need="{1 if s["need"] else 0}"><div class=dh><b>{s["id"]}</b> '
                    f'<span class="pill {RISK_CLASS[s["risk"]]}">{s["risk"]}</span> {s["aspect"]}'
                    f'{" · " + ", ".join(s["rules"]) if s["rules"] else ""} · {s["product"]}'
                    f'{"".join(f" <span class=flag>{f}</span>" for f in s["flags"])}'
                    f'{s["badge"]}</div>'
                    f'<div class=why>{html.escape(s["why"])}</div>{audit_note(s)}<div class=refs>Căn cứ: {ref_links(s["refs"])}</div>'
                    '<div class=rv><label><input type=radio name="r-' + s["id"] + '" value="ok"> Đồng ý</label>'
                    '<label><input type=radio name="r-' + s["id"] + '" value="fix"> Cần sửa</label>'
                    '<label><input type=radio name="r-' + s["id"] + '" value="unsure"> Phân vân</label>'
                    f'<input class=note placeholder="Ghi chú (nên sửa thành gì, vì sao)" data-note="{s["id"]}"></div></div>'
                    for s in spans) + drops.get(i, "")
                rows.append(f"<tr class=has><td class=n>{i}</td><td class=t>{u['time']}</td>"
                            f"<td class=x>{highlight(u['text'], spans)}</td><td>{dec}</td></tr>")
            else:
                code = skip_of.get(i, "?")
                note = lab.get("skip_notes", {}).get(str(i), "")
                level, rules = engine_view(u["text"]) if review in ("selective", "audit") and code not in ("AO_GIAC", "KHONG_RO") else (None, [])
                check = ""
                if level:  # a skipped utterance with a rule cue: the reviewer confirms the skip
                    sid = f"W{k}-c{i:03d}"
                    need_total += 1
                    check = review_block(sid, f'<span class=need>Cần duyệt: câu bị bỏ qua, rule engine thấy {level} ({", ".join(rules)})</span>',
                                         choices=("Đúng là bỏ qua", "Phải gán nhãn", "Phân vân"),
                                         placeholder="Nếu phải gán: span, khía cạnh, mức")
                check += drops.get(i, "")
                rows.append(f"<tr class=skip{' has' if check else ''}><td class=n>{i}</td><td class=t>{u['time']}</td><td class=x>{html.escape(u['text'])}</td>"
                            f'<td><span class=code title="{html.escape(codes.get(code, ["?"])[0])}">{code}</span>'
                            f'{" " + html.escape(note) if note else ""}{check}</td></tr>')
        body.append(f"""<section id="w{k}"><h2>Đoạn {k}: {html.escape(w['title'])}</h2>
<details><summary>Danh mục sản phẩm của phiên</summary><pre class=cat>{html.escape(w['catalog_text'])}</pre></details>{added}
<h3>Lớp B: đoạn sản phẩm</h3><div class=tw><table class=seg><tr><th>Thời gian</th><th>Mã</th><th>Lý do</th></tr>{seg_rows}</table></div>
<h3>Lớp A: phát ngôn ({len(lab['spans'])} span)</h3>
<label class=tog><input type=checkbox class=hideskip> Ẩn các câu không gán nhãn</label> <label class=tog><input type=checkbox class=onlyneed> Chỉ hiện phần cần duyệt</label>
<div class=tw><table class=utt><tr><th>#</th><th>Giờ</th><th>Câu nói (PhoWhisper)</th><th>Quyết định và lý do</th></tr>{''.join(rows)}</table></div></section>""")

    appendix = appendix_html()

    findings = labels.get("findings", [])
    find_html = "".join(f"<li><b>{html.escape(f['id'])}</b>: {html.escape(f['text'])}"
                        + (f"<div class=aud><b>Đã chốt</b>: {html.escape(f['answer'])}</div>" if f.get("answer") else "")
                        + "</li>" for f in findings)
    legend = "".join(f"<tr><td><span class=code>{c}</span></td><td>{html.escape(v[0])}</td><td>{ref_links([v[1]])}</td></tr>"
                     for c, v in codes.items())
    pilot = d.name == "pilot"
    title = "Duyệt nhãn vòng thử" if pilot else f"Duyệt phần Opus sửa, đợt {d.name}" if review == "delta" else f"Duyệt nhãn đợt {d.name}"
    nav = "".join(f'<a href="#w{w["window"]}">Đoạn {w["window"]}</a>' for w in windows)
    mode = {"selective": "Duyệt có chọn lọc: chỉ bắt buộc các mục có nhãn <span class=need>Cần duyệt</span> "
                         f"({need_total} mục); các span khác có thể bỏ qua, nhưng ghi lại nếu thấy sai.",
            "audit": "Claude Opus đã duyệt từng span trước. Chỉ bắt buộc các mục có nhãn <span class=need>Cần duyệt</span> "
                     f"({need_total} mục): chỗ Claude sửa hay thêm (có ghi nhãn Sonnet đề xuất trước đó), span VI_PHAM, "
                     "câu bị bỏ qua mà rule engine thấy dấu hiệu, và mẫu ngẫu nhiên 20% các span Claude đồng ý, dùng để đo "
                     "tỷ lệ sai còn sót. Các span khác có thể bỏ qua, nhưng ghi lại nếu thấy sai.",
            "delta": "Lần trước bạn đã duyệt toàn bộ bản đề xuất của Claude Sonnet. Trang này là nhãn cuối, sau khi Claude Opus "
                     "kiểm tra và áp guideline v15. Chỉ bắt buộc các mục có nhãn <span class=need>Cần duyệt</span> "
                     f"({need_total} mục): chỗ Opus sửa, thêm, đổi sản phẩm hay bỏ so với bản bạn đã duyệt. Dòng Claude Opus "
                     "ghi bản Sonnet trước đó. Ở mỗi mục, hai bản khác nhau: chọn <b>Đồng ý</b> nếu bản đang hiện (của Opus) đúng, "
                     "<b>Cần sửa</b> nếu bản Sonnet hay một cách khác đúng, và ghi rõ vào ô ghi chú. Các span khác giữ như bạn đã duyệt.",
            }.get(review, "Duyệt toàn bộ: mọi span đều cần chọn.")
    prob = ("<div class=prob><b>Kiểm tra tự động thấy vấn đề, tôi sẽ sửa trước khi dùng nhãn:</b><ul>"
            + "".join(f"<li>{html.escape(x)}</li>" for x in problems) + "</ul></div>") if problems else ""
    page = TEMPLATE.format(
        title=title, nav=nav, key="liveclaim-pilot-review-v1" if pilot else f"liveclaim-review-{d.name}" + ("-delta" if review == "delta" else ""), mode=mode, problems=prob,
        annotator=html.escape(labels["annotator"]), spans=totals["spans"], vp=totals["VI_PHAM"], cc=totals["CAN_CAN_CU"],
        kr=totals["KHONG_RUI_RO"], unsure=totals["UNSURE"], utts=sum(len(w["utterances"]) for w in windows),
        findings=find_html, legend=legend, body="\n".join(body), appendix=appendix)
    return page, problems


TEMPLATE = """<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>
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
.refs{{font-size:12.5px;color:var(--mut)}} .aud{{font-size:13px;margin:3px 0;padding:2px 6px;border-left:3px solid var(--acc)}} .flag{{font-size:11px;border:1px solid var(--line);border-radius:6px;padding:0 4px}}
.code{{font-family:ui-monospace,monospace;font-size:12px;background:var(--line);border-radius:4px;padding:0 4px}} tr.skip td.x{{color:var(--mut)}}
.rv{{display:flex;flex-wrap:wrap;gap:10px;align-items:center;font-size:13px;margin-top:4px}} .rv .note{{flex:1;min-width:180px;padding:3px 6px;background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:4px}}
.dec.ok{{opacity:.6}} .dec.fix{{outline:2px solid #d9534f;outline-offset:2px}} .dec.unsure{{outline:2px solid #e0a800;outline-offset:2px}}
details{{background:var(--card);border:1px solid var(--line);border-radius:6px;margin:6px 0;padding:6px 10px}} summary{{cursor:pointer;font-weight:600}}
.q p{{margin:4px 0}} .q .li{{margin:2px 0 2px 8px}} pre.cat{{white-space:pre-wrap;font-size:13px}} .tog{{font-size:13px;color:var(--mut)}}
.bar{{position:sticky;top:0;background:var(--bg);padding:8px 0;border-bottom:1px solid var(--line);display:flex;gap:12px;flex-wrap:wrap;align-items:center;z-index:2}}
button{{font:inherit;padding:4px 10px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg);cursor:pointer}}
textarea{{width:100%;min-height:120px;background:var(--card);color:var(--fg);border:1px solid var(--line)}}
.need{{font-size:11.5px;font-weight:600;color:var(--acc);border:1px solid var(--acc);border-radius:6px;padding:0 5px}}
.prob{{border:2px solid #d9534f;border-radius:6px;padding:8px 12px;margin:12px 0;background:var(--card)}}
</style></head><body><main>
<h1>{title} ViLiveClaim</h1>
<p class=mut>Người gán: {annotator}. {utts} câu nói, {spans} span: VI_PHAM {vp}, CAN_CAN_CU {cc}, KHONG_RUI_RO {kr}; {unsure} span gắn UNSURE.</p>
<div class=bar><a href="#guide">Cách duyệt</a>{nav}<a href="#appA">Guideline</a><a href="#appB">Bảng rule</a><a href="#appC">Văn bản luật</a>
<span id=progress class=mut></span><button id=copy>Sao chép phản hồi</button></div>
{problems}<section id=guide><h2>Cách duyệt</h2>
<p><b>{mode}</b></p>
<p>Mỗi span có mã (ví dụ W1-05), màu theo mức rủi ro: <mark class=vp>VI_PHAM</mark> <mark class=cc>CAN_CAN_CU</mark> <mark class=kr>KHONG_RUI_RO</mark>. Cột phải ghi khía cạnh, rule, sản phẩm, cờ, lý do và căn cứ (bấm để xem nguyên văn ở phụ lục). Câu không gán nhãn có mã lý do (rê chuột để xem giải thích).</p>
<p>Chọn <b>Đồng ý</b>, <b>Cần sửa</b> hay <b>Phân vân</b> cho từng span, ghi chú khi cần. Trình duyệt tự lưu lựa chọn trên máy này. Xong, bấm <b>Sao chép phản hồi</b> và dán vào chat: tôi sẽ sửa nhãn theo đó. Nếu thấy câu nào lẽ ra phải gán mà tôi bỏ qua, ghi số đoạn và số câu vào chat.</p>
<h3>Những điểm guideline chưa rõ, tôi đã gặp khi gán</h3><ul>{findings}</ul>
<details><summary>Mã lý do cho câu không gán nhãn</summary><div class=tw><table><tr><th>Mã</th><th>Nghĩa</th><th>Căn cứ</th></tr>{legend}</table></div></details>
</section>
{body}
{appendix}
<section><h2>Phản hồi</h2><textarea id=out readonly placeholder="Bấm 'Sao chép phản hồi' để tạo nội dung"></textarea></section>
</main><script>
const KEY = "{key}";
let state = {{}};
try {{ state = JSON.parse(localStorage.getItem(KEY) || "{{}}"); }} catch (e) {{ state = {{}}; }}
function save() {{ try {{ localStorage.setItem(KEY, JSON.stringify(state)); }} catch (e) {{}} paint(); }}
function paint() {{
  let done = 0, total = 0;
  document.querySelectorAll(".dec").forEach(d => {{
    const id = d.dataset.id, s = state[id] || {{}};
    if (d.dataset.need === "1") {{ total++; if (s.v) done++; }}
    d.classList.remove("ok", "fix", "unsure"); if (s.v) d.classList.add(s.v);
    d.querySelectorAll("input[type=radio]").forEach(r => r.checked = (r.value === s.v));
    const n = d.querySelector(".note"); if (document.activeElement !== n) n.value = s.note || "";
  }});
  document.getElementById("progress").textContent = `Đã duyệt ${{done}}/${{total}} mục cần duyệt`;
}}
document.addEventListener("change", e => {{
  const d = e.target.closest(".dec");
  if (e.target.type === "radio" && d) {{ (state[d.dataset.id] ||= {{}}).v = e.target.value; save(); }}
  if (e.target.classList.contains("hideskip")) e.target.closest("section").querySelectorAll("tr.skip:not(.has)").forEach(r => r.hidden = e.target.checked);
  if (e.target.classList.contains("onlyneed")) e.target.closest("section").querySelectorAll("table.utt tr").forEach(r => {{
    if (r.querySelector("th")) return;
    r.hidden = e.target.checked && !r.querySelector('.dec[data-need="1"]');
  }});
}});
document.addEventListener("input", e => {{
  if (e.target.classList.contains("note")) {{ (state[e.target.dataset.note] ||= {{}}).note = e.target.value; save(); }}
}});
document.getElementById("copy").onclick = async () => {{
  const lines = [];
  let ok = 0;
  let need = 0;
  document.querySelectorAll(".dec").forEach(d => {{
    const s = state[d.dataset.id] || {{}}, required = d.dataset.need === "1";
    need += required;
    if (s.v === "ok") ok += required;
    else if (required || s.v || s.note) lines.push(`${{d.dataset.id}}: ${{s.v === "fix" ? "CẦN SỬA" : s.v === "unsure" ? "PHÂN VÂN" : "chưa chọn"}}${{s.note ? " — " + s.note : ""}}`);
  }});
  const text = `Phản hồi {title}: đồng ý ${{ok}}/${{need}} mục cần duyệt.\\n` + (lines.join("\\n") || "Không có mục cần sửa.");
  document.getElementById("out").value = text;
  try {{ await navigator.clipboard.writeText(text); document.getElementById("copy").textContent = "Đã sao chép"; }}
  catch (e) {{ document.getElementById("out").select(); }}
}};
paint();
</script></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dir", type=Path)
    ap.add_argument("--review", choices=["all", "selective", "audit", "delta"],
                    help="default: audit when <dir>/audited_labels.json exists (scripts/apply_audit.py), "
                         "else selective when every window of the batch is a train window, else all")
    ap.add_argument("--out", default="review.html", help="file name inside <dir>")
    args = ap.parse_args()
    windows = json.loads((args.dir / "windows.json").read_text(encoding="utf-8"))
    review = args.review or ("audit" if (args.dir / "audited_labels.json").exists()
                             else "selective" if all(w.get("split") == "train" for w in windows) else "all")
    page, problems = build(args.dir, review)
    out = args.dir / args.out
    out.write_text(page, encoding="utf-8")
    for x in problems:
        print("problem:", x)
    print(f"wrote {out} ({review} review, {len(problems)} problems)")


if __name__ == "__main__":
    main()

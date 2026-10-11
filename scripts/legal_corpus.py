"""Build the project's legal corpus: official texts listed in legal/sources.json -> structured Markdown.

Raw files (official PDF/DOCX from the Official Gazette congbao.chinhphu.vn, or a government portal
when the Gazette has no copy) are kept in data/legal/raw/ and checked against the sha256 recorded in
the registry. The extracted text goes to legal/text/<id>.md with one heading per Chương/Mục/Điều,
so labels, rules and prompts can quote the exact wording (CLAUDE.md: every provision used must be
checked against the original text in this corpus).

    uv run --no-project --with pdfminer.six python scripts/legal_corpus.py fetch [--record]
    uv run --no-project --with pdfminer.six python scripts/legal_corpus.py extract [id ...]
"""

import argparse
import hashlib
import itertools
import json
import re
import sys
import time
import unicodedata
import urllib.request
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree

REGISTRY = Path("legal/sources.json")
RAW_DIR = Path("data/legal/raw")
TEXT_DIR = Path("legal/text")
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0 Safari/537.36"

# Running headers and page numbers of Gazette prints ("CÔNG BÁO/Số 407/Ngày 18-07-2026", "32").
GAZETTE_HEADER = re.compile(r"^\s*(\d+\s+)?CÔNG BÁO\s*/\s*Số\b.*$", re.IGNORECASE)
PAGE_NUMBER = re.compile(r"^\s*\d{1,4}\s*$")
CHAPTER = re.compile(r"^(?:Chương|CHƯƠNG)\s+([IVXLC]+|\d+)\b\.?\s*(.*)$")
SECTION = re.compile(r"^(?:Mục|MỤC)\s+(\d+)\b\.?\s*(.*)$")
PART = re.compile(r"^(?:Phần|PHẦN)\s+(thứ\s+\S+|THỨ\s+\S+|[IVXLC]+|\d+)\b\.?\s*(.*)$")
ARTICLE = re.compile(r"^Điều\s+(\d+[a-zđ]?)\.\s*(.*)$")
ANNEX = re.compile(r"^(?:Phụ lục|PHỤ LỤC)\b")
# Old Gazette fonts draw ư/ơ as separate glyphs, so the text layer reads "đ ược", "l ượng", "H ƯỚNG".
SPLIT_HORN = re.compile(r"(?<!\w)([b-df-hj-np-tv-zđB-DF-HJ-NP-TV-ZĐ]) (?=[ươƯƠ])")
QUOTE_OPEN = re.compile(r"^[“\"]")
QUOTE_CLOSE = re.compile(r"[”\"]\s*[.;,]?\s*$")
SMALL = 1.2  # points below the body font size that mark footnotes and superscripts
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


@dataclass
class Para:
    text: str
    bold: bool = False
    refs: list[str] = field(default_factory=list)  # footnotes cited in this paragraph
    from_layout: bool = True  # rebuilt from a PDF page, where only bold lines can be headings


@dataclass
class Line:
    x0: float
    x1: float
    y0: float
    text: str
    size: float
    bold: bool
    refs: list[str]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_registry() -> list[dict]:
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def fetch(record: bool) -> None:
    """Download missing raw files and check every file against its recorded sha256."""
    docs = load_registry()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    problems = 0
    for doc in docs:
        for f in doc["files"]:
            path = RAW_DIR / f["path"]
            if not path.exists():
                req = urllib.request.Request(f["url"], headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=120) as resp:
                    path.write_bytes(resp.read())
                print(f"downloaded {f['path']}")
                time.sleep(1)
            digest = sha256(path)
            if not f.get("sha256"):
                print(f"{f['path']}: no sha256 recorded ({digest})")
                if record:
                    f["sha256"] = digest
            elif f["sha256"] != digest:
                print(f"{f['path']}: sha256 MISMATCH (recorded {f['sha256'][:12]}, file {digest[:12]})")
                problems += 1
    if record:
        REGISTRY.write_text(json.dumps(docs, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{sum(len(d['files']) for d in docs)} files checked, {problems} mismatched")
    sys.exit(1 if problems else 0)


def _docx_part(z: zipfile.ZipFile, name: str) -> bytes | None:
    """A part of a .docx package (some signing tools store part names with backslashes)."""
    for member in z.namelist():
        if member.replace("\\", "/") == name:
            return z.read(member)
    return None


def _docx_text(p: ElementTree.Element) -> tuple[str, bool, list[str]]:
    """Text of one Word paragraph, whether most of it is bold, and the footnotes it cites."""
    parts, refs, bold_chars = [], [], 0
    for run in p.iter(f"{W}r"):
        b = run.find(f"{W}rPr/{W}b")
        is_bold = b is not None and b.get(f"{W}val") not in ("0", "false")
        for node in run:
            if node.tag == f"{W}t" and node.text:
                parts.append(node.text)
                bold_chars += len(node.text) if is_bold else 0
            elif node.tag in (f"{W}tab", f"{W}br"):
                parts.append(" ")
            elif node.tag == f"{W}footnoteReference":
                refs.append(node.get(f"{W}id"))
                parts.append(f"[^{refs[-1]}]")
    raw = unicodedata.normalize("NFC", "".join(parts))
    return " ".join(raw.split()), bold_chars > 0.6 * len(raw.replace(" ", "")), refs


def docx_paragraphs(path: Path) -> tuple[list[Para], dict[str, str]]:
    """Paragraphs of a .docx in document order (table cells included), and its footnotes by number
    (amendment notes in consolidated texts)."""
    with zipfile.ZipFile(path) as z:
        root = ElementTree.fromstring(_docx_part(z, "word/document.xml"))
        notes_xml = _docx_part(z, "word/footnotes.xml")
    notes = {}
    for fn in ElementTree.fromstring(notes_xml).iter(f"{W}footnote") if notes_xml else []:
        text = " ".join(_docx_text(p)[0] for p in fn.iter(f"{W}p")).strip()
        if int(fn.get(f"{W}id", "0")) > 0 and text:  # ids 0 and -1 are separators
            notes[fn.get(f"{W}id")] = text
    paragraphs: list[Para] = []
    for p in root.iter(f"{W}p"):
        text, bold, refs = _docx_text(p)
        if not text:
            continue
        prev = paragraphs[-1] if paragraphs else None
        if prev is not None and text[0].islower() and not re.search(r"[.:;!?…”\")]$", prev.text):
            prev.text += " " + text  # a sentence broken across two paragraphs in the source file
            prev.refs += refs
        else:
            paragraphs.append(Para(text, bold, refs, from_layout=False))
    return paragraphs, notes


def _pdf_lines(path: Path) -> tuple[list[list[Line]], float]:
    """Text lines per page (top to bottom) with font size, boldness and superscript footnote markers,
    without Gazette running headers and page numbers. Also returns the body font size."""
    from pdfminer.high_level import extract_pages
    from pdfminer.layout import LTChar, LTTextBox, LTTextLine

    pages = [[line for box in layout if isinstance(box, LTTextBox) for line in box if isinstance(line, LTTextLine)]
             for layout in extract_pages(str(path))]
    sizes = Counter(round(c.size, 1) for page in pages for line in page for c in line if isinstance(c, LTChar))
    body = sizes.most_common(1)[0][0]
    result = []
    for page in pages:
        lines = []
        for line in page:
            chars = [c for c in line if isinstance(c, LTChar)]
            if not chars:
                continue
            regular = any(c.size >= body - SMALL for c in chars)
            parts, refs, sup = [], [], ""
            for obj in line:
                if regular and isinstance(obj, LTChar) and obj.size < body - SMALL and obj.get_text().isdigit():
                    sup += obj.get_text()  # superscript footnote number inside body text
                    continue
                if sup:
                    parts.append(f"[^{sup}]")
                    refs.append(sup)
                    sup = ""
                parts.append(obj.get_text())
            if sup:
                parts.append(f"[^{sup}]")
                refs.append(sup)
            text = SPLIT_HORN.sub(r"\1", " ".join(unicodedata.normalize("NFC", "".join(parts)).split()))
            if not text or GAZETTE_HEADER.match(text) or PAGE_NUMBER.match(text):
                continue
            size = Counter(round(c.size, 1) for c in chars).most_common(1)[0][0]
            bold = sum("Bold" in c.fontname for c in chars) > 0.6 * len(chars)
            lines.append(Line(line.x0, line.x1, line.y0, text, size, bold, refs))
        lines.sort(key=lambda ln: (-round(ln.y0), ln.x0))
        result.append(lines)
    return result, body


def _page_edges(lines: list[Line], fallback: tuple[float, float]) -> tuple[float, float]:
    """Left margin (smallest x where at least two lines start) and right edge (where most justified
    lines end) of a page; the previous page's values when this page has too few lines to tell."""
    starts = Counter(round(ln.x0) for ln in lines)
    ends = Counter(round(ln.x1) for ln in lines)
    left = min((x for x, n in starts.items() if n >= 2), default=fallback[0])
    right = ends.most_common(1)[0][0] if ends and ends.most_common(1)[0][1] >= 3 else fallback[1]
    return left, right


def pdf_paragraphs(path: Path) -> tuple[list[Para], dict[str, str]]:
    """Paragraphs rebuilt from the page layout. A new paragraph starts at an indented or centred
    line, after a line that ends a sentence short of the right edge, at a switch between bold and
    regular type, and at every Chương/Mục/Điều line; otherwise a line continues the paragraph,
    across page breaks too. Small print below the body text holds footnotes (amendment notes in
    consolidated texts); they are returned by number."""
    pages, body = _pdf_lines(path)
    paragraphs: list[Para] = []
    notes: dict[str, str] = {}
    last_note = None
    edges = (0.0, 0.0)
    prev_line = None
    for page in pages:
        body_lines = [ln for ln in page if abs(ln.size - body) <= SMALL]
        edges = left, right = _page_edges(body_lines, edges)
        lowest_body = min((ln.y0 for ln in body_lines), default=0)
        note_left = min((ln.x0 for ln in page if ln.size < body - SMALL and ln.y0 < lowest_body), default=0)
        for ln in page:
            if ln.size < body - SMALL:
                if ln.y0 >= lowest_body:
                    continue  # stray superscript fragment between body lines
                m = re.match(r"^(\d+)\s+(.*)$", ln.text)
                if m and (last_note is None or int(m.group(1)) == int(last_note) + 1 or ln.x0 > note_left + 6):
                    last_note = m.group(1)  # footnotes are numbered in sequence and start indented
                    notes[last_note] = m.group(2)
                elif last_note is not None:
                    notes[last_note] += " " + ln.text
                continue
            prev = paragraphs[-1] if paragraphs else None
            ended = (prev_line is not None and prev_line.x1 < right - 15
                     and re.search(r"[.:;!?…”\"]$", prev_line.text) is not None)
            if (prev is None or ln.bold != prev.bold or ARTICLE.match(ln.text) or CHAPTER.match(ln.text)
                    or SECTION.match(ln.text) or (not ln.bold and (ln.x0 > left + 6 or ended))
                    or (ln.bold and ln.x0 > left + 6 and ended)):
                paragraphs.append(Para(ln.text, ln.bold))
            else:
                prev.text += " " + ln.text
            paragraphs[-1].refs += ln.refs
            prev_line = ln
    return paragraphs, notes


def merge_heading_titles(paragraphs: list[Para]) -> list[Para]:
    """Join "Chương II" / "Mục 1" with the upper-case title lines printed under it."""
    out: list[Para] = []
    for para in paragraphs:
        prev = out[-1] if out else None
        heading = prev is not None and (CHAPTER.match(prev.text) or SECTION.match(prev.text) or PART.match(prev.text))
        if (heading and len(prev.text) < 300 and para.text.upper() == para.text
                and not any(p.match(para.text) for p in (ARTICLE, CHAPTER, SECTION, PART, ANNEX))):
            prev.text += " " + para.text
            prev.refs += para.refs
        else:
            out.append(para)
    return out


def to_markdown(doc: dict, paragraphs: list[Para], notes: dict[str, str]) -> tuple[str, list[str]]:
    """Markdown with headings for Phần/Chương/Mục/Điều/Phụ lục; footnotes follow the paragraph citing
    them. In an amending document, text quoted from the amended one never becomes a heading.
    Returns the text and the article numbers found, in order."""
    meta = {k: doc.get(k) for k in ("id", "number", "kind", "title", "issuer", "issued", "effective", "status")}
    lines = ["---"] + [f"{k}: {v}" for k, v in meta.items() if v] + [
        f"source: {', '.join(doc['text_from'])}", "---", "", f"# {doc['kind']} {doc['number']} — {doc['title']}", ""]
    has_bold = any(p.bold for p in paragraphs)
    amending = bool(doc.get("amends"))
    articles: list[str] = []
    quoted = False
    for para in merge_heading_titles(paragraphs):
        text, heading = para.text, None
        opens = amending and bool(QUOTE_OPEN.match(text))
        if not quoted and not opens and (para.bold or not has_bold or not para.from_layout):
            if m := ARTICLE.match(text):
                heading = f"#### Điều {m.group(1)}. {m.group(2)}".rstrip()
                articles.append(m.group(1))
            elif (m := CHAPTER.match(text)) and m.group(2).upper() == m.group(2):
                heading = f"## Chương {m.group(1)}. {m.group(2)}".rstrip(". ")
            elif (m := SECTION.match(text)) and m.group(2).upper() == m.group(2):
                heading = f"### Mục {m.group(1)}. {m.group(2)}".rstrip(". ")
            elif (m := PART.match(text)) and m.group(2).upper() == m.group(2):
                heading = f"## Phần {m.group(1)}. {m.group(2)}".rstrip(". ")
            elif ANNEX.match(text) and len(text) < 300:
                heading = f"## {text}"
        lines += [heading or text, ""]
        cited = [f"[^{r}]: {notes[r]}" for r in dict.fromkeys(para.refs) if r in notes]
        lines += cited + ([""] if cited else [])
        if amending:
            quoted = (quoted or opens) and not QUOTE_CLOSE.search(text)
    return "\n".join(lines), articles


def article_gaps(articles: list[str]) -> list[str]:
    """Numbering problems among top-level articles: gaps, repeats, restarts."""
    issues = []
    for prev, cur in itertools.pairwise(articles):
        p, c = int(re.match(r"\d+", prev).group()), int(re.match(r"\d+", cur).group())
        inserted = c == p and cur != prev and not cur.isdigit()  # Điều 15 -> Điều 15a
        if c != p + 1 and not inserted:
            issues.append(f"{prev}->{cur}")
    return issues


def extract(ids: list[str]) -> None:
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    for doc in load_registry():
        if ids and doc["id"] not in ids:
            continue
        paragraphs: list[Para] = []
        notes: dict[str, str] = {}
        for name in doc["text_from"]:
            path = RAW_DIR / name
            paras, file_notes = docx_paragraphs(path) if path.suffix == ".docx" else pdf_paragraphs(path)
            paragraphs += paras
            notes.update(file_notes)
        text, articles = to_markdown(doc, paragraphs, notes)
        (TEXT_DIR / f"{doc['id']}.md").write_text(text + "\n", encoding="utf-8")
        long_headings = sum(1 for line in text.splitlines() if line.startswith("#### Điều") and len(line) > 200)
        gaps = article_gaps(articles)
        print(f"{doc['id']}: {len(paragraphs)} paragraphs, {len(notes)} footnotes, {len(articles)} articles"
              f" ({articles[0] if articles else '-'}..{articles[-1] if articles else '-'})"
              f"{'; numbering: ' + ', '.join(gaps) if gaps else ''}"
              f"{f'; long headings: {long_headings}' if long_headings else ''}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download missing raw files and verify sha256")
    f.add_argument("--record", action="store_true", help="write the sha256 of files that have none")
    e = sub.add_parser("extract", help="write legal/text/<id>.md")
    e.add_argument("ids", nargs="*")
    args = parser.parse_args()
    if args.cmd == "fetch":
        fetch(args.record)
    else:
        extract(args.ids)


if __name__ == "__main__":
    main()

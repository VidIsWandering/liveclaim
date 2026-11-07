"""Chunks of the legal corpus for T4 (docs/03-ai.md): one per Khoản, or per Điểm when a clause has points.

Every chunk keeps the verbatim text and an id such as `nd-342-2025-ndcp:D4:K2`, the only thing T4 may cite.
Only documents in `legal/sources.json` that are in force enter the index, except two kinds of exclusion and
one exception. Excluded: amending acts already merged into a consolidated text (Luật 75/2025 in VBHN 88) and
TT 34/2025, which does not touch advertising. Exception: TT 06/2011 is marked `check` (docs/08-kho-luat.md §6,
item 1); Điều 2 and Phụ lục 03-MP enter with that status on the chunk, because rules R01 and R02 rest on the
appendix, while its Chương VI on advertising stays out until its force is verified.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

LEGAL = Path("legal")
LEFT_OUT = {"luat-75-2025-qh15", "tt-34-2025-byt"}
PENALTY_ONLY = {"nd-90-2026-ndcp", "vbhn-03-2025-bct"}  # sanctions outside the rule table; half of all chunks
TT06 = "tt-06-2011-byt"
TT06_ARTICLES = {"2"}
ARTICLE = re.compile(r"^#{1,6}\s*Điều\s+(\d+[a-z]?)\.?\s*(.*)$")
HEADING = re.compile(r"^#{1,6}\s")
CLAUSE = re.compile(r"^(\d+)\.\s+(.*)$")
POINT = re.compile(r"^([a-zđ])\)\s+(.*)$")
FOOTNOTE = re.compile(r"\[\^\d+\]:?")
APPENDIX = re.compile(r"^#{1,6}\s.*(?<!\d)0?3-MP", re.IGNORECASE)
MAX_CHARS = 1500  # forms in the annexes of some decrees run on after the last article
# The bases of docs/02-du-lieu.md §5.4 as chunk ids, verified against the originals in docs/08-kho-luat.md §5.
RULE_CHUNKS = {
    "R01": ["nd-342-2025-ndcp:D4:K2", "nd-87-2026-ndcp:D70:K4:b", "tt-06-2011-byt:PL03"],
    "R02": ["tt-06-2011-byt:PL03", "nd-342-2025-ndcp:D4:K2"],
    "R03": ["vbhn-88-2025-vpqh:D19:K1", "nd-342-2025-ndcp:D4:K2", "luat-122-2025-qh15:D24:K4"],
    "R04": ["vbhn-88-2025-vpqh:D8:K11", "nd-87-2026-ndcp:D50:K2:a"],
    "R05": ["vbhn-88-2025-vpqh:D8:K9", "luat-122-2025-qh15:D24:K4"],
    "R06a": ["vbhn-88-2025-vpqh:D8:K9", "vbhn-88-2025-vpqh:D19:K1", "luat-122-2025-qh15:D24:K4"],
    "R06b": ["nd-342-2025-ndcp:D4:K4", "nd-87-2026-ndcp:D70:K3:c"],
    "R07": ["vbhn-88-2025-vpqh:D19:K1", "luat-122-2025-qh15:D24:K4"],
    "R08": ["vbhn-88-2025-vpqh:D8:K9", "vbhn-88-2025-vpqh:D8:K11", "luat-122-2025-qh15:D24:K4", "vbhn-55-2026-bct:D10"],
    "R09": ["luat-122-2025-qh15:D24:K4", "vbhn-55-2026-bct:D16"],
    "R10": ["luat-122-2025-qh15:D24:K4", "vbhn-88-2025-vpqh:D8:K9"],
    "R11": ["vbhn-88-2025-vpqh:D15a:K3:a", "nd-87-2026-ndcp:D51:K3", "nd-55-2024-ndcp:D2:K1"],
    "R12": ["nd-342-2025-ndcp:D4:K2"],
}


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str
    number: str  # the document's number, as a moderator reads it
    title: str
    article: str | None
    clause: str | None
    point: str | None
    status: str
    text: str  # verbatim

    @property
    def citation(self) -> str:
        parts = [f"Điều {self.article}"] if self.article else ["Phụ lục 03-MP"]
        parts += [f"khoản {self.clause}"] if self.clause else []
        parts += [f"điểm {self.point}"] if self.point else []
        return f"{self.number} {' '.join(parts)}"


def parse_body(text: str) -> tuple[dict, list[str]]:
    """Front matter values and the lines of the body, footnotes removed."""
    _, front, body = text.split("---\n", 2)
    meta = dict(line.split(": ", 1) for line in front.splitlines() if ": " in line)
    lines = []
    for line in body.splitlines():
        if line.startswith("[^"):
            continue
        stripped = FOOTNOTE.sub("", line).strip()
        if stripped and not set(stripped) <= {"_", "-"}:
            lines.append(stripped)
    return meta, lines


def article_chunks(doc: str, meta: dict, status: str, number: str, title: str, lines: list[str]) -> list[Chunk]:
    """Chunks of one article; `lines` follow its heading."""
    def chunk(text: str, clause: str | None = None, point: str | None = None) -> Chunk:
        cid = f"{doc}:D{number}" + (f":K{clause}" if clause else "") + (f":{point}" if point else "")
        return Chunk(cid, doc, meta["number"], title, number, clause, point, status, text[:MAX_CHARS])

    clauses: list[tuple[str | None, list[str]]] = [(None, [])]
    for line in lines:
        m = CLAUSE.match(line)
        if m:
            clauses.append((m.group(1), [line]))
        else:
            clauses[-1][1].append(line)
    out: list[Chunk] = []
    lead = " ".join(clauses[0][1])
    if len(clauses) == 1:
        return [chunk(lead)] if lead else []
    for clause, body in clauses[1:]:
        head, points = [], []
        for line in body:
            m = POINT.match(line)
            if m:
                points.append((m.group(1), [line]))
            elif points:
                points[-1][1].append(line)
            else:
                head.append(line)
        if points:
            out += [chunk(" ".join([*head, *p]), clause, name) for name, p in points]
        else:
            out.append(chunk(" ".join(head), clause))
    return out


def appendix_chunks(meta: dict, status: str, lines: list[str], size: int = 900) -> list[Chunk]:
    """Phụ lục 03-MP has no clauses: paragraphs grouped up to `size` characters."""
    out, buffer, n = [], [], 1
    for line in [*lines, None]:
        if line is None or sum(map(len, buffer)) + len(line) > size:
            if buffer:
                out.append(Chunk(f"{TT06}:PL03:{n}", TT06, meta["number"], "Hướng dẫn ASEAN về công bố tính năng mỹ phẩm",
                                 None, None, None, status, " ".join(buffer)))
                n += 1
            buffer = []
        if line:
            buffer.append(line)
    return out


def document_chunks(doc: str, status: str, text: str) -> list[Chunk]:
    meta, lines = parse_body(text)
    out: list[Chunk] = []
    current: tuple[str, str] | None = None
    body: list[str] = []
    appendix: list[str] | None = None

    def flush() -> None:
        if current and (doc != TT06 or current[0] in TT06_ARTICLES):
            out.extend(article_chunks(doc, meta, status, current[0], current[1], body))

    for line in lines:
        m = ARTICLE.match(line)
        if appendix is not None:
            if HEADING.match(line):
                out.extend(appendix_chunks(meta, status, appendix))
                appendix = None
            else:
                appendix.append(line)
                continue
        if m:
            flush()
            current, body = (m.group(1), m.group(2).strip()), []
        elif doc == TT06 and APPENDIX.match(line):
            flush()
            current, body, appendix = None, [], []
        elif HEADING.match(line):
            flush()
            current, body = None, []
        else:
            body.append(line)
    flush()
    if appendix:
        out.extend(appendix_chunks(meta, status, appendix))
    return out


def load_chunks(root: Path = LEGAL, penalties: bool = False) -> list[Chunk]:
    sources = json.loads((root / "sources.json").read_text(encoding="utf-8"))
    seen: dict[str, Chunk] = {}
    for source in sources:
        doc, status = source["id"], source["status"]
        if doc in LEFT_OUT or (status != "in_force" and doc != TT06) or (doc in PENALTY_ONLY and not penalties):
            continue
        for chunk in document_chunks(doc, status, (root / "text" / f"{doc}.md").read_text(encoding="utf-8")):
            seen.setdefault(chunk.id, chunk)  # numbering restarts in annex forms: the article comes first
    return list(seen.values())


def as_dicts(chunks: list[Chunk]) -> list[dict]:
    return [{**asdict(c), "citation": c.citation} for c in chunks]

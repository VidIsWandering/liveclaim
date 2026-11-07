from liveclaim.legal import RULE_CHUNKS, document_chunks, load_chunks
from liveclaim.rules.engine import RULES

DOC = """---
number: 1/2026/NĐ-CP
---

# Nghị định

#### Điều 1. Phạm vi

Nghị định này quy định.

#### Điều 2. Cấm[^3]

[^3]: chú thích bị bỏ.

1. Không được làm A.

2. Không được làm các việc sau:

a) Việc một;

b) Việc hai.

## Phụ lục
"""


def test_a_clause_with_points_becomes_one_chunk_per_point():
    chunks = {c.id: c for c in document_chunks("d", "in_force", DOC)}
    assert list(chunks) == ["d:D1", "d:D2:K1", "d:D2:K2:a", "d:D2:K2:b"]
    assert chunks["d:D2:K2:b"].text == "2. Không được làm các việc sau: b) Việc hai."
    assert chunks["d:D2:K2:b"].citation == "1/2026/NĐ-CP Điều 2 khoản 2 điểm b"


def test_footnotes_are_removed():
    assert "chú thích" not in " ".join(c.text for c in document_chunks("d", "in_force", DOC))


def test_ids_are_unique_and_the_unverified_chapter_stays_out():
    chunks = load_chunks()
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))
    assert not [i for i in ids if i.startswith("tt-06-2011-byt:D") and not i.startswith("tt-06-2011-byt:D2:")]
    assert {c.status for c in chunks if ":PL03" in c.id} == {"check"}


def test_every_rule_points_at_chunks_that_exist():
    ids = [c.id for c in load_chunks()]
    assert set(RULE_CHUNKS) == {r.id for r in RULES}
    for rule, targets in RULE_CHUNKS.items():
        for target in targets:
            assert any(i == target or i.startswith(target + ":") for i in ids), (rule, target)

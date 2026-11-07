import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from layer_d import (
    frame_path,
    nearest_frame,
    pick_windows,
    saved_edits,
    segment_of,
    tag_errors,
    unsure_entities,
)


def windows():
    out = []
    for group in ("koc", "official", "seller"):
        for i in range(4):
            out.append({"split": "train", "group": group, "channel": f"T{group}{i}", "window_id": f"t{group}{i}"})
        for i in range(2):
            for k in range(2):
                out.append({"split": "test", "group": group, "channel": f"S{group}{i}", "window_id": f"s{group}{i}{k}"})
    return out


def test_twelve_windows_from_twelve_channels_train_first():
    picked = pick_windows(windows(), random.Random(1))
    assert len({w["channel"] for w in picked}) == 12
    assert [w["split"] for w in picked] == ["train"] * 6 + ["test"] * 6


def test_segment_stays_inside_the_window():
    w = {"split": "test", "channel": "C", "group": "koc", "window_id": "w", "session_id": "s", "session_start_ms": 1000}
    utts = [{"utterance_id": f"u{i}", "session_ms": i * 1000} for i in range(700)]
    seg = segment_of(w, utts, random.Random(2), 600_000)
    assert 1000 <= seg["start_ms"] and seg["end_ms"] <= 601_000 and seg["end_ms"] - seg["start_ms"] == 300_000
    assert len(seg["utterances"]) == 300


def test_last_saved_line_wins(tmp_path):
    f = tmp_path / "c.jsonl"
    rows = [{"utterance_id": "u", "text": "a", "done": False}, {"utterance_id": "u", "text": "b", "done": True}]
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert saved_edits(f)["u"]["text"] == "b"
    assert saved_edits(tmp_path / "none.jsonl") == {}


def test_entity_tags_must_pair():
    assert not tag_errors("kem <e>Caryophy</e> nha <e>BHA</e>")
    assert tag_errors("kem <e>Caryophy nha")
    assert tag_errors("</e>kem<e>")
    assert tag_errors("<e><e>a</e></e>")
    assert tag_errors("<e> </e>")


def test_unsure_names_are_listed_and_unheard_ones_are_not():
    text = "kem <e>ni a xi na mít?</e> với <e>[?]</e> và <e>BHA</e> nha [?]"
    assert unsure_entities(text) == ["ni a xi na mít?"]
    assert not tag_errors(text)


def test_nearest_frame_picks_the_closest_time():
    frames = [{"file": "keyframes/a.jpg"}, {"file": "keyframes/b.jpg"}]
    assert nearest_frame(frames, [0, 5000], 3000) == "b.jpg"
    assert nearest_frame(frames, [0, 5000], 9000) == "b.jpg"
    assert nearest_frame([], [], 10) is None


def test_frame_path_accepts_only_session_and_jpeg_names():
    good = frame_path("/frame/CH103_20261018T040821Z/00_00001.jpg")
    assert good.parts[-3:] == ("CH103_20261018T040821Z", "keyframes", "00_00001.jpg")
    for url in ("/frame/../x.jpg", "/frame/CH1_a/../../etc/passwd", "/frame/CH1_a/x.png"):
        assert frame_path(url).name == "no-such-file"

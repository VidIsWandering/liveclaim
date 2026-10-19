from pathlib import Path

from liveclaim.dataset.sessions import Session, usable


def s(sid: str, minutes: float, share: float | None, group: str = "koc") -> Session:
    return Session(sid, sid.split("_")[0], group, minutes, share, Path(sid))


def test_short_and_off_domain_sessions_are_dropped():
    kept = {x.id for x in usable([
        s("CH01_a", 60, 1.0),
        s("CH01_b", 12, 1.0),  # under 20 minutes
        s("CH02_a", 60, 0.3),  # off domain itself
        s("CH02_b", 60, 0.9),
    ])}
    assert kept == {"CH01_a", "CH02_b"}  # CH02_b stays: its own screening is in domain


def test_undetermined_sessions_follow_their_channel():
    sessions = [
        s("CH03_a", 60, 0.0),  # the channel is judged off domain after one session
        s("CH03_b", 60, None),
        s("CH04_a", 60, None),  # nothing known about the channel: kept
        s("CH33_a", 60, None),  # judged by hand (SCREENED_OUT)
        s("CH92_20261017T135702Z", 60, None),  # verified by hand (VERIFIED_IN_DOMAIN)
        s("CH92_b", 60, 0.0),
    ]
    assert {x.id for x in usable(sessions)} == {"CH04_a", "CH92_20261017T135702Z"}

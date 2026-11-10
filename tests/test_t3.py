import numpy as np

from liveclaim.t3 import (
    ASK_EVERY_MS,
    NONE,
    Params,
    PinHistory,
    ProductTracker,
    ask_vlm,
    catalog_terms,
    fixed_lag,
    lexical_scores,
    transition,
)

NAMES = ["Kem dưỡng Caryophy 50ml", "Serum Klairs Vitamin C"]


def test_generic_words_do_not_count_and_names_do():
    terms = catalog_terms(NAMES)
    score = lexical_scores(["kem", "dưỡng", "này", "caryophy"], terms)
    assert score[0] > 0 and score[1] == 0


def test_pinned_card_decides_when_speech_says_nothing():
    tracker = ProductTracker(["P01", "P02"], NAMES, Params(pin=3.0))
    assert tracker.step("mọi người ơi", "P02")[0] == "P02"


def test_a_named_product_beats_the_pin_and_the_belief_is_sticky():
    tracker = ProductTracker(["P01", "P02"], NAMES, Params(stay=0.95, pin=1.0, lex=2.0))
    assert tracker.step("em caryophy này nha caryophy", "P02")[0] == "P01"
    assert tracker.step("thoa đều lên da nha", None)[0] == "P01"


def test_none_wins_with_no_evidence_when_it_has_a_bonus():
    tracker = ProductTracker(["P01"], NAMES[:1], Params(none=1.0))
    assert tracker.step("chào cả nhà", None)[0] == NONE


def test_state_round_trips():
    a = ProductTracker(["P01", "P02"], NAMES)
    a.step("caryophy", None)
    b = ProductTracker(["P01", "P02"], NAMES, belief=a.belief.tolist())
    assert a.step("klairs", None) == b.step("klairs", None)


def test_lag_uses_later_evidence():
    trans = transition(2, 0.95)
    log_es = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 4.0], [0.0, 4.0]])
    assert fixed_lag(log_es, trans, 0)[0] == 0
    assert fixed_lag(log_es, trans, None)[0] == 1


def test_pin_is_looked_up_at_speech_time_not_arrival():
    pins = PinHistory()
    pins.add(1000, "P01")
    pins.add(9000, "P02")  # already here when the transcript of an utterance ended at 5000 arrives
    pins.add(4000, None)
    assert pins.at(500) is None
    assert pins.at(2000) == "P01"
    assert pins.at(5000) is None
    assert pins.at(9000) == "P02"


def test_pin_history_is_bounded_and_round_trips():
    pins = PinHistory()
    for i in range(PinHistory.KEEP + 50):
        pins.add(i, "P01")
    assert len(pins.changes) == PinHistory.KEEP
    assert PinHistory(pins.changes).at(10_000) == "P01"


def test_a_vlm_answer_moves_an_unsure_tracker_and_it_sticks():
    tracker = ProductTracker(["P01", "P02", "P03"], [*NAMES, "Toner"])
    tracker.step("mọi người ơi", None)
    tracker.observe("P03")
    assert tracker.step("thoa đều lên da nha", None)[0] == "P03"


def test_a_vlm_answer_outside_the_states_changes_nothing():
    tracker = ProductTracker(["P01", "P02"], NAMES)
    before = tracker.belief.copy()
    tracker.observe("X01")
    assert np.array_equal(tracker.belief, before)


def test_the_vlm_is_asked_only_for_an_unsure_claim_without_a_pin_and_not_too_often():
    assert ask_vlm(0.4, None, True, 1000, None)
    assert not ask_vlm(0.7, None, True, 1000, None)
    assert not ask_vlm(0.4, "P01", True, 1000, None)
    assert not ask_vlm(0.4, None, False, 1000, None)
    assert not ask_vlm(None, None, True, 1000, None)
    assert not ask_vlm(0.4, None, True, 1000 + ASK_EVERY_MS - 1, 1000)
    assert ask_vlm(0.4, None, True, 1000 + ASK_EVERY_MS, 1000)

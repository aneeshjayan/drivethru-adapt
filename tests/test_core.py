import sys
from pathlib import Path

import numpy as np
import pytest

from dta.audio import augment as audio_aug, frontend
from dta.adapt.gate import gate
from dta.agent.ordering import OrderingAgent
from dta.eval.analytics import rollup
from dta.nlu.datagen import generate
from dta.eval.metrics import menu_entity_error_rate
from dta.nlu.extractor import RuleExtractor
from dta.asr.grounding import MenuGrounder
from dta.core.menu import Menu
from dta.core.order import Action, Order
from dta.agent.pos import MockPOS
from dta.agent.s2s import audit_spoken, tool_calls_to_actions

MENU = Menu.load(Path(__file__).resolve().parents[1] / "configs/menu.json")


def run(text):
    o = Order(MENU)
    for a in RuleExtractor(MENU).extract(text):
        o.apply(a)
    return o


# ---------- order state machine ----------
def test_prices_come_from_menu_only():
    o = Order(MENU)
    o.apply(Action("add", "waffle fries", 2, "large", ["no salt"]))
    assert o.total() == round((2.99 + 1.2) * 2, 2)


def test_rejects_off_menu_and_bad_size():
    o = Order(MENU)
    assert o.apply(Action("add", "big mac"))[0].kind == "unknown_item"
    assert o.apply(Action("add", "sunset stack", size="large"))[0].kind == "bad_size"
    assert o.lines == []


def test_missing_size_prompts_question():
    o = Order(MENU)
    o.apply(Action("add", "iced tea"))
    assert o.missing_slots() == ["What size Iced Tea?"]


# ---------- extractor ----------
def test_correction_and_cancellation():
    o = run("two small fries and a sunset stack, actually make the fries a large, scratch the sunset stack")
    assert o.canonical() == [{"item_id": "s01", "qty": 2, "size": "large", "modifiers": []}]


def test_piece_size_not_read_as_quantity():
    o = run("i want 3 4 piece crispy tenders")
    assert o.canonical()[0]["qty"] == 3 and o.canonical()[0]["size"] == "4 piece"


def test_rule_extractor_on_synthetic_clean():
    data = generate(MENU, 300, seed=42)
    assert sum(run(s["text"]).canonical() == s["gold_order"] for s in data) / len(data) > 0.97


# ---------- grounding ----------
@pytest.mark.parametrize("noisy,expected", [
    ("a medium or chata shake", "horchata shake"),
    ("one elotay cup", "elote cup"),
    ("a chip ottley ranchero", "chipotle ranchero"),
])
def test_grounding_fixes_brand_terms(noisy, expected):
    fixed, _ = MenuGrounder(MENU).correct(noisy)
    assert expected in fixed


def test_grounding_keeps_quantities_and_exact_terms():
    fixed, fixes = MenuGrounder(MENU).correct("a medium fries no salt and 6 piece crispy tenders")
    assert fixed == "a medium fries no salt and 6 piece crispy tenders" and fixes == []


def test_meer():
    assert menu_entity_error_rate("one horchata shake", "one or chata shake", MENU) == 1.0
    assert menu_entity_error_rate("one horchata shake", "one horchata shake", MENU) == 0.0


# ---------- agent + POS + analytics ----------
def test_agent_handoff_after_two_failures_and_pos_idempotency():
    events, pos = [], MockPOS()
    ag = OrderingAgent(MENU, RuleExtractor(MENU), pos=pos, event_sink=events.append)
    assert not ag.handle("blah blah static").handoff
    assert ag.handle("mmm static noise").handoff
    ag2 = OrderingAgent(MENU, RuleExtractor(MENU), pos=pos, event_sink=events.append)
    r = ag2.handle("a sunset stack and a large iced tea")
    assert "$" in r.reply and not r.handoff
    t1 = ag2.finish()
    assert t1["ticket"] == "T0001" and len(pos.tickets) == 1
    stats = rollup(events)
    assert stats["orders"] == 1
    assert stats["handoff_reasons"] == {"no_understanding": 1}


def test_out_of_stock_removed_and_announced():
    ag = OrderingAgent(MENU, RuleExtractor(MENU), pos=MockPOS(out_of_stock={"d02"}))
    r = ag.handle("a large horchata shake and a sunset stack")
    assert "out of Horchata Shake" in r.reply and [l.item_id for l in ag.order.lines] == ["b01"]


# ---------- S2S safety ----------
def test_s2s_audit_catches_price_and_unordered_item():
    o = Order(MENU); o.apply(Action("add", "sunset stack"))
    a = audit_spoken("got you, a sunset stack and onion rings, that's $9.99", o, MENU)
    assert a.stated_prices and "Onion Rings" in a.not_in_order_confirmations
    assert audit_spoken("sure, anything else?", o, MENU).violations == 0


def test_s2s_tool_calls_validated_by_state_machine():
    o = Order(MENU)
    acts = tool_calls_to_actions([{"name": "add_item", "arguments": {"item": "firebird sandwich", "qty": 2}},
                                  {"name": "add_item", "arguments": {"item": "lobster roll"}}])
    issues = [o.apply(a) for a in acts]
    assert issues[0] == [] and issues[1][0].kind == "unknown_item" and o.lines[0].qty == 2


# ---------- front-end ----------
def test_mix_at_snr_hits_target():
    rng = np.random.default_rng(0)
    s = np.sin(np.linspace(0, 400, 16000))
    assert abs(audio_aug.snr_db(s, audio_aug.mix_at_snr(s, rng.standard_normal(16000), 5)) - 5) < 0.1


def test_aec_reduces_echo():
    rng = np.random.default_rng(1)
    far = rng.standard_normal(8000)
    echo = np.convolve(far, [0, 0.7, 0.2])[:8000]
    out = frontend.nlms_aec(echo, far, taps=16)
    assert np.mean(out[4000:] ** 2) < 0.05 * np.mean(echo[4000:] ** 2)


def test_beamform_improves_snr():
    rng = np.random.default_rng(2)
    s = np.sin(np.linspace(0, 2000, 16000))
    ch = np.stack([np.roll(s, d) + rng.standard_normal(16000) for d in (0, 2, 4, 6)])
    assert audio_aug.snr_db(s, frontend.delay_and_sum(ch)) > audio_aug.snr_db(s, ch[0]) + 4


# ---------- promotion gate ----------
def _ev(vals):
    return {"by_snr": {k: {"order_exact_match": v, "latency_p95_ms": 300} for k, v in vals.items()}, "by_tag": {}}


def test_gate_blocks_noisy_bucket_regression():
    cur = _ev({"20dB": 0.80, "0dB": 0.40})
    assert gate(cur, _ev({"20dB": 0.85, "0dB": 0.42})).promote
    d = gate(cur, _ev({"20dB": 0.95, "0dB": 0.35}))   # better average, worse at 0 dB
    assert not d.promote and any("0dB" in r for r in d.reasons)

import json
from pathlib import Path

import pytest

from dta.core.menu import Menu
from dta.core.order import Action, Order
from dta.rl.rewards import asr_reward, extractor_reward, json_format_reward, make_trl_extractor_reward, reply_reward

MENU = Menu.load(Path(__file__).resolve().parents[1] / "configs/menu.json")
REF = "can i get a large horchata shake and waffle fries"


def test_asr_reward_ranks_entity_errors_worse_than_filler_errors():
    perfect = asr_reward(REF, REF, MENU)
    filler = asr_reward(REF, "can i a large horchata shake and waffle fries", MENU)   # dropped "get"
    entity = asr_reward(REF, "can i get a large or chata shake and waffle fries", MENU)
    assert perfect == pytest.approx(1.0) and perfect > filler > entity


def test_asr_reward_penalises_hallucinated_menu_item():
    assert asr_reward(REF, REF + " onion rings", MENU) < asr_reward(REF, REF + " um", MENU)


GOLD = [{"item_id": "d02", "qty": 1, "size": "large", "modifiers": []}]


def test_extractor_reward_outcome_based():
    a = json.dumps({"actions": [{"op": "add", "item": "horchata shake", "qty": 1, "size": "large"}]})
    # different action sequence, same final order -> same reward
    b = json.dumps({"actions": [{"op": "add", "item": "horchata", "qty": 1, "size": "small"},
                                {"op": "set_size", "item": "horchata shake", "size": "large"}]})
    assert extractor_reward(a, GOLD, MENU) == extractor_reward(b, GOLD, MENU) == 1.0


def test_extractor_reward_penalties():
    halluc = json.dumps({"actions": [{"op": "add", "item": "horchata shake", "qty": 1, "size": "large"},
                                     {"op": "add", "item": "onion rings", "size": "small"}]})
    missed = json.dumps({"actions": []})
    invalid = json.dumps({"actions": [{"op": "add", "item": "lobster roll"}]})
    assert extractor_reward("not json", GOLD, MENU) == -1.0
    assert extractor_reward(halluc, GOLD, MENU) < 1.0
    assert extractor_reward(invalid, GOLD, MENU) < extractor_reward(missed, GOLD, MENU)


def test_trl_wrappers_accept_chat_completions():
    f = make_trl_extractor_reward(MENU)
    c = [[{"role": "assistant", "content": json.dumps({"actions": [{"op": "add", "item": "horchata shake", "size": "large"}]})}]]
    assert f(c, gold_order=[json.dumps(GOLD)]) == [1.0]
    assert json_format_reward(["{\"actions\": []}", "nope"]) == [0.2, -0.2]


def test_reply_reward():
    o = Order(MENU); o.apply(Action("add", "iced tea"))
    assert reply_reward("What size iced tea?", o, MENU) > reply_reward("Got it, that's $1.99", o, MENU)

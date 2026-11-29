"""Microservices, CPU only: tool-server, prompt-server and the agent turn wired together through TestClient
(real HTTP routing, no sockets, no models; the LLM is a fake that returns fixed tool calls)."""
import pytest
from fastapi.testclient import TestClient

from dta.services import prompt_server, tool_server
from dta.services.agent_server import AgentCore, calls_from_chat_message, order_summary, parse_tool_calls
from dta.services.clients import PromptClient, ToolClient


@pytest.fixture()
def tools():
    tool_server.SESSIONS.clear()
    tool_server.RESERVATIONS.clear()
    return ToolClient(TestClient(tool_server.app))


@pytest.fixture()
def prompts():
    prompt_server._menu_cache.update(t=0.0, menu=None)
    return PromptClient(TestClient(prompt_server.app))


class FakeLLM:
    def __init__(self, calls):
        self.calls = calls

    def propose(self, system, user, tools):
        self.seen = (system, user)
        return self.calls, "<tool_call>...</tool_call>"


def test_vllm_chat_message_becomes_tool_calls():
    calls, _ = calls_from_chat_message({
        "content": None,
        "tool_calls": [{"function": {"name": "add_item", "arguments": '{"item": "Waffle Fries", "quantity": 2}'}}],
    })
    assert calls == [{"name": "add_item", "arguments": {"item": "Waffle Fries", "quantity": 2}}]
    calls, _ = calls_from_chat_message({
        "content": '<tool_call>{"name": "make_reservation", "arguments": {"name": "Sam", "party_size": 4, "time": "7:30 pm"}}</tool_call>',
    })
    assert calls[0]["name"] == "make_reservation" and calls[0]["arguments"]["party_size"] == 4


def test_tool_server_validates_every_change(tools):
    sid = tools.new_session()["session_id"]
    r = tools.call(sid, "add_item", {"item": "Waffle Fries", "quantity": 2, "size": "small"})
    assert r["ok"] and r["result"]["total"] > 0
    bad = tools.call(sid, "add_item", {"item": "Lobster Roll"})
    assert not bad["ok"] and bad["issues"][0]["kind"] == "unknown_item"
    bad = tools.call(sid, "set_size", {"item": "Waffle Fries", "size": "gigantic"})
    assert not bad["ok"] and bad["issues"][0]["kind"] == "bad_size"
    assert tools.call(sid, "set_size", {"item": "Waffle Fries", "size": "large"})["ok"]
    sub = tools.call(sid, "submit_order", {})
    assert sub["ok"] and sub["result"]["ticket"].startswith("T")
    again = tools.call(sid, "submit_order", {})
    assert again["result"]["ticket"] == sub["result"]["ticket"]          # idempotent: no double kitchen ticket


def test_fork_is_independent(tools):
    sid = tools.new_session()["session_id"]
    tools.call(sid, "add_item", {"item": "Onion Rings", "size": "small"})
    fid = tools.fork(sid)["session_id"]
    tools.call(fid, "remove_item", {"item": "Onion Rings"})
    assert tools.order(sid)["lines"] and not tools.order(fid)["lines"]


def test_reservations(tools):
    r = tools.call("none", "make_reservation", {"name": "Sam", "party_size": 4, "time": "7:30 pm"})
    assert r["ok"] and r["result"]["reservation_id"] == "R001"
    assert not tools.call("none", "make_reservation", {"name": "Sam", "party_size": 0, "time": "x"})["ok"]
    assert tools.call("none", "cancel_reservation", {"reservation_id": "R001"})["ok"]


def test_prompt_server_renders_menu_without_prices(prompts):
    p = prompts.get("drive_thru")
    assert p["version"] == "v4" and "Waffle Fries" in p["system"] and "$" not in p["system"]
    assert "call NO tool" in p["system"]
    assert "Never state a price" in p["system"]


def test_prompt_versions_must_keep_rules():
    c = TestClient(prompt_server.app)
    r = c.post("/v1/prompts/drive_thru", json={"version": "vX", "system": "Take orders. {% for i in menu %}{{ i.name }} {% endfor %}"})
    assert r.status_code == 422


def test_agent_turn_llm_path_and_deterministic_reply(tools, prompts):
    sid = tools.new_session()["session_id"]
    llm = FakeLLM([{"name": "add_item", "arguments": {"item": "Firebird Sandwich", "quantity": 2}},
                   {"name": "rm_rf", "arguments": {}}])                       # unknown tool is dropped
    core = AgentCore(tools, prompts, llm, policy="llm_first", confirm_adds=False)
    out = core.turn(sid, "book two firebird sandwiches please")
    assert out["source"] == "llm" and [c["name"] for c in out["tool_calls"]] == ["add_item"]
    assert "Firebird Sandwich" in out["reply"] and "$" in out["reply"]       # price comes from the tool-server
    assert "$" not in llm.seen[0] and "$" not in llm.seen[1]                 # ...and the LLM never saw one


def test_agent_turn_rules_fallback_and_closing(tools, prompts):
    sid = tools.new_session()["session_id"]
    core = AgentCore(tools, prompts, llm=FakeLLM([]), confirm_adds=False)                       # LLM proposes nothing usable
    out = core.turn(sid, "can i get two small waffle fries")
    assert out["source"] == "rules" and out["order"]["lines"][0]["qty"] == 2
    out = core.turn(sid, "actually make that a large waffle fries")
    assert out["order"]["lines"][0]["size"] == "large"
    out = core.turn(sid, "that's it thanks")
    assert out["order"]["done"] and "pull forward" in out["reply"]


def test_retrieved_menu_is_in_the_prompt_and_the_hold_is_optional(tools, prompts, monkeypatch):
    core = AgentCore(tools, prompts, None, policy="llm_first")
    monkeypatch.setattr(core, "retrieved", lambda text: ["Waffle Fries: small, medium, large | no salt"])

    class See:
        def propose(self, system, user, tools):
            self.system = system
            return [], ""

        def say(self, facts, customer, menu_context="", holds=None):
            self.menu, self.holds = menu_context, holds
            return "We have waffle fries. What size sounds good?"

    llm = See()
    core.llm = llm
    out = core.turn(tools.new_session()["session_id"], "what do you have")
    assert "Menu context retrieved for this turn" in llm.system
    assert "no salt" in llm.menu and "Let me pull that up." in llm.holds
    assert out["processing"] is None and "waffle fries" in out["reply"].lower()

    class Hold:
        def say(self, facts, customer, menu_context="", holds=None):
            return "Let me pull that up. Two small waffle fries, does that sound right?"

    core.llm = Hold()
    out = core.turn(tools.new_session()["session_id"], "two small waffle fries")
    assert out["processing"] == "Let me pull that up."
    assert out["reply"].lower().startswith("two small")


def test_model_phrases_the_facts_and_cannot_invent(tools, prompts):
    class Talk:
        def say(self, facts, customer):
            return "Doing well, thanks. What can I get started for you?"

    class Invents:
        def say(self, facts, customer):
            return "The fries are $1.00, or try a Horchata Shake."

    sid = tools.new_session()["session_id"]
    out = AgentCore(tools, prompts, Talk(), policy="llm_first").turn(sid, "Hey, how are you doing?")
    assert "Doing well" in out["reply"] and out["pending"] == []
    sid = tools.new_session()["session_id"]
    out = AgentCore(tools, prompts, Invents(), policy="llm_first").turn(sid, "Hey, how are you doing?")
    assert "$" not in out["reply"] and "I'm good" in out["reply"]
    sid = tools.new_session()["session_id"]

    class ReadsBack:
        def say(self, facts, customer):
            return "Two small waffle fries, does that sound right?"

    out = AgentCore(tools, prompts, ReadsBack()).turn(sid, "two small waffle fries")
    assert "sound right" in out["reply"] and out["pending"][0]["item"] == "Waffle Fries"


def test_chat_does_not_invent_a_menu_item(tools, prompts):
    sid = tools.new_session()["session_id"]
    llm = FakeLLM([{"name": "add_item", "arguments": {"item": "Prickly Pear Lemonade", "size": "large"}}])
    core = AgentCore(tools, prompts, llm, policy="llm_first")
    out = core.turn(sid, "Hey, how are you doing?")
    assert out["tool_calls"] == [] and out["order"]["lines"] == [] and out["pending"] == []
    assert "I'm good" in out["reply"]
    out = core.turn(sid, "I didn't ask you for that")
    assert "drop it" in out["reply"] and out["pending"] == []
    out = core.turn(sid, "two small waffle fries")
    assert out["pending"] and out["pending"][0]["item"] == "Waffle Fries"


def test_not_understood_twice_hands_off(tools, prompts):
    sid = tools.new_session()["session_id"]
    core = AgentCore(tools, prompts, llm=None, confirm_adds=False)
    assert "didn't catch" in core.turn(sid, "blah blah")["reply"]
    assert core.turn(sid, "mumble")["handoff"]


def test_parse_tool_calls_and_summary():
    txt = '<tool_call>\n{"name": "add_item", "arguments": {"item": "Onion Rings"}}\n</tool_call> junk <tool_call>{bad'
    assert parse_tool_calls(txt) == [{"name": "add_item", "arguments": {"item": "Onion Rings"}}]
    s = order_summary({"lines": [{"qty": 2, "size": "small", "name": "Waffle Fries", "modifiers": ["no salt"]}]})
    assert s == "2 small Waffle Fries (no salt)"


def test_rules_first_skips_llm_and_clean_args_repairs_slips(tools, prompts):
    from dta.services.agent_server import clean_args
    core = AgentCore(tools, prompts, llm=FakeLLM([{"name": "add_item", "arguments": {"item": "Onion Rings"}}]), confirm_adds=False)
    out = core.turn(tools.new_session()["session_id"], "two small waffle fries")
    assert out["source"] == "rules" and "llm_ms" not in out["timings"]      # LLM never called
    c = clean_args({"name": "add_item", "arguments": {"item": "small Waffle Fries", "quantity": 2, "size": "Small",
                                                      "modifiers": ["NO SALT", "glitter"], "bogus": 1}}, core.menu)
    assert c["arguments"] == {"item": "Waffle Fries", "quantity": 2, "size": "small", "modifiers": ["no salt"]}
    c = clean_args({"name": "add_item", "arguments": {"item": "Firebird Sandwich", "size": "no sizes"}}, core.menu)
    assert "size" not in c["arguments"]


def test_llm_handles_what_rules_cannot(tools, prompts):
    llm = FakeLLM([{"name": "make_reservation", "arguments": {"name": "Priya", "party_size": 4, "time": "7:30 pm"}}])
    sid = tools.new_session()["session_id"]
    out = AgentCore(tools, prompts, llm=llm, confirm_adds=False).turn(sid, "book a table for four at 7:30 under Priya")
    assert out["source"] == "llm" and "table for 4" in out["reply"]


def test_phrases_are_versioned_and_price_free(tmp_path, monkeypatch, tools):
    import shutil
    shutil.copy("configs/prompts/drive_thru.yaml", tmp_path / "drive_thru.yaml")
    monkeypatch.setattr(prompt_server, "PROMPT_DIR", tmp_path)
    prompt_server._menu_cache.update(t=0.0, menu=None)
    c = TestClient(prompt_server.app)
    p = c.get("/v1/prompts/drive_thru").json()
    assert p["phrases"]["welcome"].startswith("Welcome to Sunset Grill")          # {brand} filled
    assert "{{ readback }}" in p["phrases"]["closing"]                                   # left for the agent-server
    assert p["phrases"]["processing"] != "One moment while I check that."          # v2 overrides the default
    bad = c.post("/v1/prompts/drive_thru", json={"version": "v30", "system": p["template"],
                                                 "phrases": {"anything_else": "Fries are only $1.99!"}})
    assert bad.status_code == 422                                                   # no prices in phrases
    ok = c.post("/v1/prompts/drive_thru", json={"version": "v30", "system": p["template"], "activate": True,
                                                "phrases": {"anything_else": "Can I get you anything else today?"}})
    assert ok.status_code == 200 and ok.json()["active"] == "v30"
    saved = (tmp_path / "drive_thru.yaml").read_text(encoding="utf-8")
    assert "# Agent prompts AND spoken phrases" in saved                            # comments survive a save
    # the agent-server words its reply with the new phrase, and the price still comes from {readback}
    core = AgentCore(tools, PromptClient(c), llm=None, confirm_adds=False)
    out = core.turn(tools.new_session()["session_id"], "two small waffle fries")
    assert out["reply"].endswith("Can I get you anything else today?") and "$" in out["reply"]
    assert out["prompt_version"] == "v30"


def test_jinja_prompt_guardrails(tmp_path, monkeypatch):
    import shutil
    shutil.copy("configs/prompts/drive_thru.yaml", tmp_path / "drive_thru.yaml")
    monkeypatch.setattr(prompt_server, "PROMPT_DIR", tmp_path)
    prompt_server._menu_cache.update(t=0.0, menu=None)
    c = TestClient(prompt_server.app)
    p = c.get("/v1/prompts/drive_thru").json()
    assert p["format"] == "jinja2" and "{%" in p["template"] and "{%" not in p["system"]
    assert "Burger:" in p["system"] and "Table reservations" in p["system"]          # groupby + {% if %} on tools
    rules = "Never state a price. Only use items from the menu. "

    def post(system, **kw):
        return c.post("/v1/prompts/drive_thru", json={"version": kw.pop("version", "vT"), "system": system, **kw})

    assert post(rules + "{% for i in menu %}").status_code == 422                         # syntax error
    assert post(rules + "{{ menu_items }}").status_code == 422                            # undefined variable
    assert post(rules + "{{ ''.__class__.__mro__ }}").status_code == 422                  # sandbox
    assert post(rules + "{{ menu[0].price }}").status_code == 422                         # prices aren't in context
    assert post(rules + "Fries are $2.99.").status_code == 422                            # price in the prompt
    assert post("Take orders: {{ brand }}").status_code == 422                            # rules dropped
    assert post(rules, phrases={"closing": "Bye {{ readbak }}"}).status_code == 422       # phrase typo
    ok = post(rules + "Menu: {{ menu | map(attribute='name') | join(', ') }}", version="v9", activate=True,
              phrases={"welcome": "Hi from {{ brand }} lane {{ store_id | default('1') }}!"})
    assert ok.status_code == 200, ok.text
    p9 = c.get("/v1/prompts/drive_thru").json()
    assert p9["version"] == "v9" and "Waffle Fries, Onion Rings" in p9["system"]
    assert p9["phrases"]["welcome"] == "Hi from Sunset Grill lane 1!"


# ---------------------------------------------------------------- confirm-then-add (default behaviour)
def _cart(out):
    return [(ln["qty"], ln["size"], ln["name"]) for ln in out["order"]["lines"]]


def test_confirm_then_add_no_duplicates(tools, prompts):
    core = AgentCore(tools, prompts, llm=None)
    sid = tools.new_session()["session_id"]
    out = core.turn(sid, "two small waffle fries")
    assert _cart(out) == [] and "Is that right?" in out["reply"] and "2 small Waffle Fries" in out["reply"]
    assert "$" not in out["reply"]                                                   # nothing priced until it's real
    out = core.turn(sid, "yes two small waffle fries")                              # confirming by repeating
    assert _cart(out) == [(2, "small", "Waffle Fries")] and "$" in out["reply"]     # added once, total now spoken
    sid = tools.new_session()["session_id"]
    out = core.turn(sid, "a large horchata shake, yeah the horchata shake")         # same item twice in a sentence
    assert [(p["item"], p["size"]) for p in out["pending"]] == [("Horchata Shake", "large")]
    assert _cart(core.turn(sid, "yes")) == [(1, "large", "Horchata Shake")]
    out = core.turn(sid, "a large horchata shake please")                           # already in the cart
    assert "another" in out["reply"] and "you already have 1" in out["reply"]
    out = core.turn(sid, "no")
    assert _cart(out) == [(1, "large", "Horchata Shake")] and out["pending"] == []


def test_confirm_flow_size_question_corrections_and_closing(tools, prompts):
    core = AgentCore(tools, prompts, llm=None)
    sid = tools.new_session()["session_id"]
    out = core.turn(sid, "can i get some onion rings")
    assert out["reply"].startswith("What size Onion Rings")                         # ask before reading back
    out = core.turn(sid, "medium")                                                   # bare answer fills the size
    assert out["pending"][0]["size"] == "medium" and "Is that right?" in out["reply"]
    out = core.turn(sid, "actually make that a large")                              # correction to the staged item
    assert out["pending"][0]["size"] == "large" and _cart(out) == []
    out = core.turn(sid, "and a firebird sandwich")
    assert len(out["pending"]) == 2
    out = core.turn(sid, "no pickles")                                               # modifier for a staged item
    assert out["pending"][1]["modifiers"] == ["no pickles"]
    out = core.turn(sid, "that's it")                                               # confirms AND submits
    assert out["order"]["done"] and sorted(map(str, _cart(out))) == sorted(map(str, [(1, "large", "Onion Rings"), (1, None, "Firebird Sandwich")]))
    assert "pull forward" in out["reply"]


def test_confirm_flow_skips_llm_for_yes_no(tools, prompts):
    class SlowLLM(FakeLLM):
        def propose(self, *a):
            raise AssertionError("LLM must not be called for yes/no answers")
    core = AgentCore(tools, prompts, llm=SlowLLM([]))
    sid = tools.new_session()["session_id"]
    core.turn(sid, "two small waffle fries")
    assert _cart(core.turn(sid, "yep")) == [(2, "small", "Waffle Fries")]

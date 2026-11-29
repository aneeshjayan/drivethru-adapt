"""Synthetic drive-thru order generator.

Produces (customer utterance, gold actions, gold canonical order) triples directly from a menu,
so a new customer's menu can be turned into training + eval data with no human labeling.
This is the data engine behind self-service adaptation.

The generator covers the failure modes that actually break drive-thru agents:
fillers/disfluency, self-corrections, cancellations, quantity words, off-menu items,
and alias usage ("rings" for "Onion Rings").
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict

from dta.core.menu import Menu
from dta.core.order import Action, Order

NUM_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
OPENERS = ["", "hi, ", "hey, ", "um, ", "yeah hi, ", "can i get ", "lemme get ", "i'll have ",
           "could i get ", "i want ", "uh can i do "]
FILLERS = ["uh", "um", "like", "uhh", "hmm"]
JOINERS = [" and ", ", ", " and uh ", " plus ", " and also "]
OFF_MENU = ["a pizza", "a footlong", "a big mac", "a frappuccino", "some nachos supreme"]
CLOSERS = ["", " that's it", " that'll be all", " thanks", " that's everything"]


def _qty_phrase(rng: random.Random, q: int) -> str:
    if q == 1:
        return rng.choice(["a", "one", "a", "uh one"])
    return rng.choice([NUM_WORDS.get(q, str(q)), str(q)])


def _item_phrase(rng: random.Random, menu: Menu, item_id: str, qty: int, size, mods) -> str:
    it = menu.items[item_id]
    surface = rng.choice(it.surface_forms) if rng.random() < 0.35 else it.name.lower()
    s = f"{_qty_phrase(rng, qty)} {size + ' ' if size else ''}{surface}"
    if mods:
        s += rng.choice([" with ", " ", ", "]) + " and ".join(mods)
    return s


def generate_sample(menu: Menu, rng: random.Random, sid: int) -> dict:
    ids = list(menu.items)
    n_items = rng.choices([1, 2, 3, 4], weights=[3, 4, 3, 1])[0]
    chosen = rng.sample(ids, n_items)
    phrases, actions = [], []
    for iid in chosen:
        it = menu.items[iid]
        qty = rng.choices([1, 2, 3], weights=[6, 3, 1])[0]
        size = rng.choice(it.sizes) if it.sizes else None
        mods = rng.sample(list(it.modifiers), k=min(len(it.modifiers), rng.choice([0, 0, 1, 2])))
        phrases.append(_item_phrase(rng, menu, iid, qty, size, mods))
        actions.append(Action("add", it.name, qty, size, mods))

    tags = []
    # self-correction on size or qty
    if rng.random() < 0.3:
        tgt = rng.choice(actions)
        it = menu.by_name(tgt.item)
        if it.sizes and len(it.sizes) > 1:
            new = rng.choice([s for s in it.sizes if s != tgt.size])
            phrases.append(rng.choice([f"actually make the {it.name.lower()} a {new}",
                                       f"wait, {new} on the {it.name.lower()}",
                                       f"no sorry make that {it.name.lower()} {new}"]))
            actions.append(Action("set_size", it.name, size=new)); tags.append("correction")
        else:
            new_q = (tgt.qty or 1) + 1
            phrases.append(f"actually make that {NUM_WORDS.get(new_q, new_q)} {it.name.lower()}")
            actions.append(Action("set_qty", it.name, qty=new_q)); tags.append("correction")
    # cancellation
    if len(chosen) > 1 and rng.random() < 0.2:
        tgt = menu.items[chosen[0]]
        phrases.append(rng.choice([f"scratch the {tgt.name.lower()}", f"actually no {tgt.name.lower()}",
                                   f"take off the {tgt.name.lower()}"]))
        actions.append(Action("remove", tgt.name)); tags.append("cancellation")
    # off-menu request: must NOT appear in gold order
    if rng.random() < 0.15:
        phrases.insert(rng.randrange(len(phrases) + 1), rng.choice(OFF_MENU)); tags.append("off_menu")

    text = rng.choice(OPENERS)
    for i, p in enumerate(phrases):
        if i:
            text += rng.choice(JOINERS)
        if rng.random() < 0.2:
            text += rng.choice(FILLERS) + " "
        text += p
    text += rng.choice(CLOSERS)

    order = Order(menu)
    for a in actions:
        order.apply(a)
    return {"id": f"s{sid:05d}", "text": text.strip(), "tags": tags,
            "actions": [asdict(a) for a in actions], "gold_order": order.canonical()}


def generate(menu: Menu, n: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    return [generate_sample(menu, rng, i) for i in range(n)]


def to_sft_record(sample: dict, menu: Menu) -> dict:
    """Chat-format record for fine-tuning the transcript -> actions extractor."""
    system = ("You convert a drive-thru customer's words into JSON order actions. "
              "Only use items from this menu; ignore anything not on it. Menu: "
              + "; ".join(f"{it.name} (sizes: {', '.join(it.sizes) or 'none'}; mods: {', '.join(it.modifiers) or 'none'})"
                          for it in menu.items.values()))
    return {"messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": sample["text"]},
        {"role": "assistant", "content": json.dumps({"actions": sample["actions"]})},
    ]}

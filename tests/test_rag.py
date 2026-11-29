"""Menu RAG, CPU only (BM25 so no model download in tests): parsing, chunking, retrieval, metrics, upload and
publishing a parsed menu to the tool-server."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dta.core.menu import Menu
from dta.core.order import Action, Order
from dta.rag.index import MenuIndex, evaluate
from dta.rag.ingest import chunk, extract_text, strip_prices
from dta.rag.menu_parser import parse_menu

TACO = Path("data/menus/harbor_taco_menu.txt")


def test_parser_reads_sizes_options_aliases_and_upcharges():
    pr = parse_menu(TACO.read_text(encoding="utf-8"))
    m = {it["name"]: it for it in pr["menu"]["items"]}
    assert pr["warnings"] == [] and len(m) == 11
    assert m["Chips & Salsa"]["size_prices"] == {"small": 2.49, "medium": 3.29, "large": 4.19}
    assert m["Churro Bites"]["sizes"] == ["4 piece", "8 piece", "12 piece"]
    assert "add avocado" in m["Baja Fish Taco"]["modifiers"] and m["Baja Fish Taco"]["category"] == "tacos"
    assert m["Carne Asada Taco"]["aliases"] == ["the asada"]
    assert pr["menu"]["modifier_upcharge"]["add guacamole"] == 1.75


def test_parsed_menu_prices_orders_per_item_size():
    menu = Menu.from_dict(parse_menu(TACO.read_text(encoding="utf-8"))["menu"])
    o = Order(menu)
    assert not o.apply(Action("add", "Chips & Salsa", 1, "large"))
    assert not o.apply(Action("add", "Baja Fish Taco", 2, modifiers=["add avocado"]))
    assert o.total() == round(4.19 + 2 * (4.49 + 1.25), 2)


def test_parser_warns_instead_of_guessing():
    pr = parse_menu("SIDES\n$4.99\nOptions: extra salt\nFries .... $2.99")
    assert len(pr["menu"]["items"]) == 1 and pr["warnings"]


def test_pdf_and_text_extract_the_same_items():
    pdf = Path("data/menus/harbor_taco_menu.pdf")
    if not pdf.exists():
        pytest.skip("sample PDF not generated")
    a = parse_menu(extract_text("m.pdf", pdf.read_bytes())["raw"])["menu"]["items"]
    b = parse_menu(TACO.read_text(encoding="utf-8"))["menu"]["items"]
    assert [i["name"] for i in a] == [i["name"] for i in b]


def test_splitters_and_settings_change_the_chunks():
    text = TACO.read_text(encoding="utf-8")
    items = chunk(text, "item", 400, 0)
    assert any(c["text"].startswith("Sides: Chips & Salsa") for c in items)          # category prefix kept
    small, big = chunk(text, "fixed", 100, 20), chunk(text, "fixed", 400, 20)
    assert len(small) > len(big) and all(len(c["text"]) <= 100 for c in small)
    assert len(chunk(text, "lines", 150, 0)) > len(chunk(text, "lines", 600, 0))


def test_retrieval_and_metrics_bm25():
    text = TACO.read_text(encoding="utf-8")
    names = [i["name"] for i in parse_menu(text)["menu"]["items"]]
    idx = MenuIndex(chunk(text, "item", 400, 0), "bm25")
    hit = idx.search("large chips and salsa", top_k=1)[0]
    assert "Chips & Salsa" in hit["text"] and hit["bm25"] > 0
    m = evaluate(idx, names)
    assert m["queries"] >= len(names) and 0 < m["recall@1"] <= m["recall@3"] <= m["recall@5"] <= 1
    assert {"exact", "misheard", "partial"} <= set(m["by_kind"])
    assert "$" not in strip_prices(hit["text"])                                        # what the LLM would see


def test_rag_server_upload_settings_and_publish_to_tool_server(monkeypatch, tmp_path):
    from dta.services import rag_server, tool_server
    monkeypatch.setattr(rag_server, "UPLOAD_DIR", tmp_path)
    monkeypatch.setenv("DTA_RAG_PRELOAD", "0")
    rag_server.S.update(docs={}, index=None, chunks=[], metrics={},
                        settings=rag_server.Settings(embedder="bm25"))
    with TestClient(rag_server.app) as c:
        r = c.post("/v1/documents", files={"file": ("harbor_taco_menu.txt", TACO.read_bytes(), "text/plain")})
        assert r.status_code == 200, r.text
        doc = r.json()["document"]
        assert doc["items"] == 11 and r.json()["metrics"]["recall@3"] > 0.8
        m1 = c.put("/v1/settings", json={"splitter": "fixed", "chunk_size": 120, "chunk_overlap": 20,
                                         "embedder": "bm25"}).json()["metrics"]
        assert m1["max_chunk_chars"] <= 120 and m1["settings"]["splitter"] == "fixed"
        assert c.post("/v1/search", json={"query": "horchata"}).json()["hits"]
        assert c.post("/v1/documents", files={"file": ("x.exe", b"MZ", "application/octet-stream")}).status_code == 415
        parsed = c.get(f"/v1/documents/{doc['id']}/menu").json()["menu"]
    t = TestClient(tool_server.app)
    old = t.get("/v1/menu").json()
    try:
        assert t.put("/v1/menu", json={"brand": "x", "store_id": "y", "items": []}).status_code == 422
        r = t.put("/v1/menu", json=parsed)
        assert r.status_code == 200 and r.json()["items"] == 11
        sid = t.post("/v1/sessions").json()["session_id"]
        ok = t.post("/v1/tools/call", json={"session_id": sid, "name": "add_item",
                                            "arguments": {"item": "Horchata", "size": "large"}}).json()
        assert ok["ok"] and ok["result"]["total"] == 3.79                               # per-item size price
    finally:
        t.put("/v1/menu", json=old)                                                     # restore for other tests

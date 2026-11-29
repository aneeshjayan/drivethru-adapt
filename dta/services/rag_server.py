"""rag-server: upload menus, chunk + index them with tunable settings, evaluate retrieval, search, parse.

    uvicorn dta.services.rag_server:app --port 8003

GET    /health
GET    /v1/settings                     chunking + retrieval settings
PUT    /v1/settings                     change any of them -> re-chunk, re-index, re-evaluate
POST   /v1/documents                    multipart upload (pdf, txt, md, csv, json) -> parsed + indexed
GET    /v1/documents                    uploaded documents with item/chunk counts and parse warnings
DELETE /v1/documents/{doc_id}
GET    /v1/chunks?doc_id=&limit=        the chunks the retriever sees
POST   /v1/search                       {query, top_k?, min_score?} -> scored chunks (bm25 / dense / combined)
GET    /v1/metrics                      recall@1/3/5, MRR, by query kind, index size, build and query time
GET    /v1/documents/{doc_id}/menu      the parsed menu (configs/menu.json schema) + warnings
The agent-server publishes a parsed menu to the tool-server (POST /v1/rag/publish there) and, if
`augment_agent` is on, sends retrieved chunks (prices stripped) to the LLM with the customer's words.
"""
from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from dta.rag.index import MenuIndex, evaluate
from dta.rag.ingest import chunk, extract_text
from dta.rag.menu_parser import parse_menu

UPLOAD_DIR = Path("data/menus/uploads")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start with the default menu indexed (and the embedding model loaded) so the console has data at once."""
    import os
    default = Path(os.environ.get("DTA_MENU", "configs/menu.json"))
    if default.exists() and os.environ.get("DTA_RAG_PRELOAD", "1") == "1":
        _add(default.name + " (default menu)", default.read_bytes(), save=False)
    yield


app = FastAPI(title="dta rag-server", version="1.0", lifespan=lifespan)


class Settings(BaseModel):
    splitter: str = Field("item", pattern="^(item|lines|fixed)$")
    chunk_size: int = Field(400, ge=50, le=4000)
    chunk_overlap: int = Field(40, ge=0, le=2000)
    embedder: str = Field("hybrid", pattern="^(bm25|minilm|hybrid)$")
    alpha: float = Field(0.5, ge=0.0, le=1.0)          # hybrid weight on the dense score
    top_k: int = Field(3, ge=1, le=20)
    min_score: float = Field(0.0, ge=0.0)
    augment_agent: bool = True                         # put retrieved menu chunks in the agent's prompt


S: dict = {"settings": Settings(), "docs": {}, "index": None, "chunks": [], "metrics": {}}


def rebuild():
    st: Settings = S["settings"]
    t0 = time.perf_counter()
    chunks = []
    for did, d in S["docs"].items():
        for c in chunk(d["text"], st.splitter, st.chunk_size, st.chunk_overlap):
            chunks.append({**c, "doc": did, "doc_name": d["name"]})
        d["chunks"] = sum(1 for c in chunks if c["doc"] == did)
    chunk_ms = (time.perf_counter() - t0) * 1000
    S["chunks"] = chunks
    S["index"] = MenuIndex(chunks, st.embedder, st.alpha)
    names = [it["name"] for d in S["docs"].values() for it in d["menu"]["items"]]
    m = evaluate(S["index"], names, top_k=5, min_score=st.min_score) if names else {"queries": 0}
    sizes = [len(c["text"]) for c in chunks] or [0]
    S["metrics"] = {**m, "chunks": len(chunks), "avg_chunk_chars": round(sum(sizes) / len(sizes)),
                    "max_chunk_chars": max(sizes), "chunk_ms": round(chunk_ms, 1),
                    "index_ms": round(S["index"].build_ms, 1), "settings": st.model_dump()}


@app.get("/health")
def health():
    return {"ok": True, "service": "rag-server", "documents": len(S["docs"]), "chunks": len(S["chunks"])}


@app.get("/v1/settings")
def get_settings():
    return S["settings"].model_dump()


@app.put("/v1/settings")
def put_settings(st: Settings):
    S["settings"] = st
    rebuild()
    return {"settings": st.model_dump(), "metrics": S["metrics"]}


def _add(filename: str, data: bytes, save: bool = True) -> str:
    fname = filename.split(" (")[0]
    try:
        ex = extract_text(fname, data)
    except Exception as e:
        raise HTTPException(422, f"could not read {filename}: {e}")
    stem = Path(fname).stem.replace("_", " ").replace("-", " ").title()
    parsed = parse_menu(ex["raw"], brand=stem, store_id=f"UP-{len(S['docs']) + 1:04d}")
    did = uuid.uuid4().hex[:8]
    if save:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        (UPLOAD_DIR / f"{did}_{Path(fname).name}").write_bytes(data)
    S["docs"][did] = {"id": did, "name": filename, "text": ex["text"], "menu": parsed["menu"],
                      "warnings": parsed["warnings"], "uploaded": time.strftime("%H:%M:%S"), "chunks": 0}
    rebuild()
    return did


@app.post("/v1/documents")
async def upload(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > 5 * 2 ** 20:
        raise HTTPException(413, "menu files up to 5 MB")
    if not file.filename.lower().endswith((".pdf", ".txt", ".md", ".csv", ".json")):
        raise HTTPException(415, "upload a .pdf, .txt, .md, .csv or .json menu")
    did = _add(file.filename, data)
    return {"document": _doc_view(S["docs"][did]), "metrics": S["metrics"]}


def _doc_view(d: dict) -> dict:
    return {"id": d["id"], "name": d["name"], "items": len(d["menu"]["items"]), "chunks": d["chunks"],
            "warnings": d["warnings"], "uploaded": d["uploaded"], "chars": len(d["text"])}


@app.get("/v1/documents")
def documents():
    return {"documents": [_doc_view(d) for d in S["docs"].values()], "metrics": S["metrics"]}


@app.delete("/v1/documents/{did}")
def delete(did: str):
    if S["docs"].pop(did, None) is None:
        raise HTTPException(404, "no such document")
    rebuild()
    return {"ok": True, "metrics": S["metrics"]}


@app.get("/v1/documents/{did}/menu")
def doc_menu(did: str):
    d = S["docs"].get(did)
    if d is None:
        raise HTTPException(404, "no such document")
    return {"menu": d["menu"], "warnings": d["warnings"]}


@app.get("/v1/chunks")
def chunks(doc_id: str | None = None, limit: int = 100):
    cs = [c for c in S["chunks"] if doc_id in (None, c["doc"])]
    return {"total": len(cs), "chunks": [{"i": i, "doc": c["doc_name"], "chars": len(c["text"]), "text": c["text"]}
                                         for i, c in enumerate(cs[:limit])]}


class Query(BaseModel):
    query: str
    top_k: int | None = None
    min_score: float | None = None


@app.post("/v1/search")
def search(q: Query):
    st: Settings = S["settings"]
    if S["index"] is None:
        return {"hits": [], "ms": 0, "settings": st.model_dump()}
    t0 = time.perf_counter()
    hits = S["index"].search(q.query, q.top_k or st.top_k, st.min_score if q.min_score is None else q.min_score)
    return {"hits": hits, "ms": round((time.perf_counter() - t0) * 1000, 2), "settings": st.model_dump()}


@app.get("/v1/metrics")
def metrics():
    return S["metrics"]

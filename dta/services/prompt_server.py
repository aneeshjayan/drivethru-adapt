"""prompt-server: versioned Jinja2 agent prompts + spoken phrases, rendered with the live menu (no prices).

    uvicorn dta.services.prompt_server:app --port 8001          (env DTA_TOOL_URL=http://127.0.0.1:8002)

GET  /health
GET  /v1/prompts                          names, versions, active version
GET  /v1/prompts/{name}?version=v2        -> {name, version, system (rendered), template (Jinja source),
                                              phrases (rendered where they need only {{ brand }}),
                                              phrase_templates (Jinja source; the agent-server fills readback etc.)}
POST /v1/prompts/{name}                   {version, system, phrases, note, activate}: add a version. Rejected (422)
                                          unless the template compiles and renders in the sandbox, the RENDERED
                                          prompt keeps every `required_rules` line and contains no price, and every
                                          phrase is a known key, renders with sample values and has no price.
Templates: see the header of configs/prompts/drive_thru.yaml for the variables. The menu (and tool list) comes
from the tool-server when DTA_TOOL_URL is set (one source of truth), else from configs/menu.json.
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path

import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from dta.services.templating import (PRICE, SAMPLE_PHRASE_CONTEXT, TemplateError, menu_context, render, spoken_brand,
                                     try_render)

PROMPT_DIR = Path(os.environ.get("DTA_PROMPT_DIR", "configs/prompts"))
TOOL_URL = os.environ.get("DTA_TOOL_URL")
app = FastAPI(title="dta prompt-server", version="1.1")
_menu_cache: dict = {"t": 0.0, "menu": None, "tools": None}


class NewVersion(BaseModel):
    version: str
    system: str
    phrases: dict[str, str] = {}
    note: str = ""
    activate: bool = False


def _load(name: str) -> tuple[Path, dict]:
    p = PROMPT_DIR / f"{name}.yaml"
    if not p.exists():
        raise HTTPException(404, f"no prompt '{name}'")
    return p, yaml.safe_load(p.read_text(encoding="utf-8"))


def _context() -> dict:
    """Template context from the tool-server's menu and tool list (cached 30 s)."""
    if _menu_cache["menu"] is None or time.time() - _menu_cache["t"] > 30:
        if TOOL_URL:
            import httpx
            m = httpx.get(f"{TOOL_URL}/v1/menu", timeout=5).json()
            tools = httpx.get(f"{TOOL_URL}/v1/tools", timeout=5).json()["tools"]
        else:
            from dta.services import tool_server
            m, tools = tool_server.menu(), tool_server.tools()["tools"]
        _menu_cache.update(t=time.time(), menu=m, tools=[t["function"]["name"] for t in tools])
    return menu_context(_menu_cache["menu"], _menu_cache["tools"])


def phrase_templates(d: dict, version: str) -> dict[str, str]:
    return dict(d.get("default_phrases", {})) | dict(d["versions"][version].get("phrases") or {})


@app.get("/health")
def health():
    return {"ok": True, "service": "prompt-server", "format": "jinja2",
            "prompts": sorted(p.stem for p in PROMPT_DIR.glob("*.yaml"))}


@app.post("/v1/cache/clear")
def clear_cache():
    """Called after a new menu is published so the next prompt render uses it."""
    _menu_cache.update(t=0.0, menu=None, tools=None)
    return {"ok": True}


@app.get("/v1/prompts")
def list_prompts():
    out = {}
    for p in PROMPT_DIR.glob("*.yaml"):
        d = yaml.safe_load(p.read_text(encoding="utf-8"))
        out[p.stem] = {"active": d["active"], "versions": {k: v.get("note", "") for k, v in d["versions"].items()}}
    return out


@app.get("/v1/prompts/{name}")
def get_prompt(name: str, version: str | None = None):
    _, d = _load(name)
    v = version or d["active"]
    if v not in d["versions"]:
        raise HTTPException(404, f"no version '{v}' of '{name}'")
    ctx = _context()
    tpl = d["versions"][v]["system"]
    try:
        system = render(tpl, **ctx)
    except TemplateError as e:
        raise HTTPException(500, f"stored template {name}/{v} does not render: {e}")
    pt = phrase_templates(d, v)
    phrases = {k: (try_render(t, brand=ctx["brand"]) or t) for k, t in pt.items()}
    return {"name": name, "version": v, "format": "jinja2", "system": system, "template": tpl,
            "note": d["versions"][v].get("note", ""), "phrases": phrases, "phrase_templates": pt,
            "variables": {"system": sorted(ctx), "phrases": sorted(SAMPLE_PHRASE_CONTEXT)},
            "versions": list(d["versions"]), "active": d["active"]}


def validate(d: dict, nv: NewVersion) -> list[str]:
    errors = []
    try:
        rendered = render(nv.system, **_context())
    except TemplateError as e:                               # syntax, undefined variable, sandbox violation
        line = f" (line {e.lineno})" if getattr(e, "lineno", None) else ""
        return [f"prompt template: {type(e).__name__}{line}: {e}"]
    missing = [r for r in d.get("required_rules", []) if r.lower() not in rendered.lower()]
    if missing:
        errors.append(f"prompt must keep the rules: {missing}")
    if PRICE.search(rendered):
        errors.append("the rendered prompt contains a price; prices come only from the order system")
    known = set(d.get("default_phrases", {}))
    for k, t in nv.phrases.items():
        if k not in known:
            errors.append(f"phrase '{k}': unknown key (known: {sorted(known)})")
            continue
        if PRICE.search(t):
            errors.append(f"phrase '{k}': prices are not allowed; totals come from {{{{ readback }}}}")
        try:
            render(t, **SAMPLE_PHRASE_CONTEXT)
        except TemplateError as e:
            errors.append(f"phrase '{k}': {type(e).__name__}: {e}")
    return errors


@app.post("/v1/prompts/{name}")
def add_version(name: str, nv: NewVersion):
    p, d = _load(name)
    if nv.version in d["versions"]:
        raise HTTPException(409, f"version '{nv.version}' exists; versions are immutable")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,32}", nv.version):
        raise HTTPException(422, "version: letters, digits, . _ - only")
    errors = validate(d, nv)
    if errors:
        raise HTTPException(422, "; ".join(errors))
    entry = {"created": time.strftime("%Y-%m-%d"), "note": nv.note, "system": nv.system}
    if nv.phrases:
        entry["phrases"] = dict(nv.phrases)
    # Append the version as text (versions is the last block) and swap only the `active:` line, so the file's
    # comments survive; a full yaml.safe_dump would strip them. Re-parse to be sure the result is valid.
    text = p.read_text(encoding="utf-8").rstrip("\n") + "\n"
    block = yaml.safe_dump({nv.version: entry}, sort_keys=False, allow_unicode=True, width=1000)
    text += "".join("  " + ln + "\n" if ln else "\n" for ln in block.splitlines())
    if nv.activate:
        text = re.sub(r"(?m)^active:.*$", f"active: {nv.version}", text, count=1)
    check = yaml.safe_load(text)
    if nv.version not in check.get("versions", {}) or check["versions"][nv.version]["system"] != nv.system:
        d["versions"][nv.version] = entry                            # unusual layout: fall back to a full rewrite
        if nv.activate:
            d["active"] = nv.version
        text = yaml.safe_dump(d, sort_keys=False, allow_unicode=True)
    p.write_text(text, encoding="utf-8")
    d = yaml.safe_load(text)
    return {"ok": True, "active": d["active"], "versions": list(d["versions"])}


__all__ = ["app", "spoken_brand"]

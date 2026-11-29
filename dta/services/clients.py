"""HTTP clients for the services, plus adapters that let the streaming VoiceAgent (dta/realtime/agent.py) run
against the agent-server instead of in-process models.

Every client takes either a base URL or an httpx.Client (e.g. FastAPI's TestClient, for tests without a network).
"""
from __future__ import annotations

import base64

import httpx
import numpy as np


def _http(base) -> httpx.Client:
    """A base URL, or anything with an httpx-style .get/.post (httpx.Client, Starlette's TestClient, ...)."""
    if isinstance(base, str):
        return httpx.Client(base_url=base, timeout=30)
    return base


class ToolClient:
    def __init__(self, base):
        self.h = _http(base)

    def menu(self) -> dict:
        return self.h.get("/v1/menu").raise_for_status().json()

    def schemas(self) -> list[dict]:
        return self.h.get("/v1/tools").raise_for_status().json()["tools"]

    def new_session(self) -> dict:
        return self.h.post("/v1/sessions").raise_for_status().json()

    def fork(self, sid: str) -> dict:
        return self.h.post(f"/v1/sessions/{sid}/fork").raise_for_status().json()

    def order(self, sid: str) -> dict:
        return self.h.get(f"/v1/sessions/{sid}/order").raise_for_status().json()

    def call(self, sid: str, name: str, arguments: dict) -> dict:
        r = self.h.post("/v1/tools/call", json={"session_id": sid, "name": name, "arguments": arguments})
        if r.status_code >= 400:
            return {"ok": False, "issues": [{"kind": "tool_error", "detail": r.text[:200]}]}
        return r.json()


class PromptClient:
    def __init__(self, base):
        self.h = _http(base)

    def get(self, name: str, version: str | None = None) -> dict:
        return self.h.get(f"/v1/prompts/{name}", params={"version": version} if version else None).raise_for_status().json()


class RagClient:
    def __init__(self, base):
        self.h = _http(base)

    def settings(self) -> dict:
        return self.h.get("/v1/settings").raise_for_status().json()

    def search(self, query: str, top_k: int | None = None) -> dict:
        return self.h.post("/v1/search", json={"query": query, "top_k": top_k}).raise_for_status().json()

    def doc_menu(self, doc_id: str) -> dict:
        return self.h.get(f"/v1/documents/{doc_id}/menu").raise_for_status().json()


class AgentClient:
    def __init__(self, base):
        self.h = _http(base)

    def new_session(self) -> str:
        return self.h.post("/v1/sessions").raise_for_status().json()["session_id"]

    def fork(self, sid: str) -> str:
        return self.h.post(f"/v1/sessions/{sid}/fork").raise_for_status().json()["session_id"]

    def turn(self, sid: str, text: str) -> dict:
        return self.h.post("/v1/turn", json={"session_id": sid, "text": text}).raise_for_status().json()

    def order(self, sid: str) -> dict:
        return self.h.get(f"/v1/sessions/{sid}/order").raise_for_status().json()

    def asr(self, audio: np.ndarray) -> dict:
        return self.h.post("/v1/asr", content=np.asarray(audio, np.float32).tobytes(),
                           headers={"content-type": "application/octet-stream"}).raise_for_status().json()

    def tts(self, text: str, warm: bool = False) -> list[dict]:
        cl = self.h.post("/v1/tts", json={"text": text, "warm": warm}).raise_for_status().json()["clauses"]
        for c in cl:
            c["audio"] = np.frombuffer(base64.b64decode(c.pop("audio_b64")), dtype=np.float32)
        return cl


# ------------------------------------------------------------------ VoiceAgent adapters (edge -> agent-server)
class RemoteASR:
    def __init__(self, agent: AgentClient):
        self.agent = agent

    def transcribe(self, audios, sr=16000):
        return [self.agent.asr(a)["text"] for a in audios]


class RemoteTTS:
    """speak()/warm() like dta.realtime.tts.StreamingTTS. synth_ms includes the network round trip."""

    def __init__(self, agent: AgentClient):
        self.agent = agent

    def warm(self, phrases):
        for p in phrases:
            self.agent.tts(p, warm=True)

    def speak(self, text):
        import time
        t0 = time.perf_counter()
        cl = self.agent.tts(text)
        rtt = (time.perf_counter() - t0) * 1000 - sum(c["synth_ms"] for c in cl)
        if cl:
            cl[0]["synth_ms"] += max(0.0, rtt)                       # charge the network to the first clause
        return cl


class _Result:
    def __init__(self, d: dict):
        self.reply, self.handoff, self.data, self.events = d["reply"], d["handoff"], d, []


class _OrderView:
    def __init__(self, d: dict):
        self.lines, self._readback, self._canonical = d["lines"], d["readback"], d["canonical"]

    def readback(self):
        return self._readback

    def canonical(self):
        return self._canonical


class RemoteOrderAgent:
    """Stands in for dta.agent.ordering.OrderingAgent inside VoiceAgent. deepcopy() forks the session on the server,
    which is how the VoiceAgent prepares a reply speculatively; the fork simply becomes the live session on commit."""

    def __init__(self, agent: AgentClient, session_id: str | None = None):
        self.agent = agent
        self.sid = session_id or agent.new_session()

    def handle(self, text: str) -> _Result:
        return _Result(self.agent.turn(self.sid, text))

    def __deepcopy__(self, memo):
        return RemoteOrderAgent(self.agent, self.agent.fork(self.sid))

    @property
    def order(self) -> _OrderView:
        return _OrderView(self.agent.order(self.sid))

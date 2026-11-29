/* Drive-Thru Agent Console: talk or type to the agent; the order, tool calls and latency update live.
   Talks only to the agent-server (same origin): /v1/asr, /v1/turn, /v1/tts/stream, /v1/config, /v1/prompts. */
const { useState, useEffect, useRef } = React;
const html = htm.bind(React.createElement);

async function api(path, opts = {}) {
  const r = await fetch(path, { headers: { "content-type": "application/json" }, ...opts });
  if (!r.ok) {
    let d = r.statusText;
    try { d = (await r.json()).detail || d; } catch (e) { /* not JSON */ }
    throw new Error(typeof d === "string" ? d : JSON.stringify(d));
  }
  return r.json();
}

function b64ToF32(b64) {
  const bin = atob(b64);
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return new Float32Array(u8.buffer);
}

/* ---------------- audio out: clauses are scheduled back to back as they stream in */
class Player {
  constructor() { this.ctx = null; this.nodes = []; this.next = 0; }
  ensure() {
    if (!this.ctx) this.ctx = new AudioContext();
    if (this.ctx.state === "suspended") this.ctx.resume();
    return this.ctx;
  }
  play(f32) {
    const ctx = this.ensure();
    const buf = ctx.createBuffer(1, f32.length, 16000);
    buf.copyToChannel(f32, 0);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    const start = Math.max(ctx.currentTime + 0.03, this.next);
    src.start(start);
    this.next = start + buf.duration;
    this.nodes.push(src);
    src.onended = () => { this.nodes = this.nodes.filter((n) => n !== src); };
    return { start, end: this.next, now: ctx.currentTime };
  }
  stop() {
    this.nodes.forEach((n) => { try { n.stop(); } catch (e) { /* already stopped */ } });
    this.nodes = [];
    this.next = 0;
  }
  get speaking() { return !!this.ctx && this.next > this.ctx.currentTime; }
}

/* Streams /v1/tts/stream (NDJSON, one clause per line) and plays each clause as soon as it arrives. */
async function speak(text, player, onClause) {
  const t0 = performance.now();
  const r = await fetch("/v1/tts/stream", { method: "POST", headers: { "content-type": "application/json" },
                                            body: JSON.stringify({ text }) });
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = "", first = null, i = 0;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let k;
    while ((k = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, k); buf = buf.slice(k + 1);
      if (!line.trim()) continue;
      const c = JSON.parse(line);
      const when = player.play(b64ToF32(c.audio_b64));
      if (first === null) first = performance.now() - t0 + Math.max(0, (when.start - when.now) * 1000);
      if (onClause) onClause(i++, c, when);
    }
  }
  return first;
}

/* ---------------- audio in: raw PCM, downsampled to 16 kHz in the browser */
function downsample(x, sr, target) {
  if (sr === target) return x;
  const ratio = sr / target, n = Math.floor(x.length / ratio), out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const a = Math.floor(i * ratio), b = Math.min(x.length, Math.floor((i + 1) * ratio));
    let s = 0;
    for (let j = a; j < b; j++) s += x[j];
    out[i] = s / Math.max(1, b - a);
  }
  return out;
}

class Recorder {
  async start(onLevel) {
    this.ctx = new AudioContext();
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: false, autoGainControl: true } });
    const src = this.ctx.createMediaStreamSource(this.stream);
    this.proc = this.ctx.createScriptProcessor(4096, 1, 1);
    this.chunks = [];
    this.proc.onaudioprocess = (e) => {
      const d = e.inputBuffer.getChannelData(0);
      this.chunks.push(new Float32Array(d));
      let s = 0;
      for (let i = 0; i < d.length; i++) s += d[i] * d[i];
      onLevel(Math.sqrt(s / d.length));
    };
    src.connect(this.proc);
    this.proc.connect(this.ctx.destination);
  }
  async stop() {
    this.proc.disconnect();
    this.stream.getTracks().forEach((t) => t.stop());
    const sr = this.ctx.sampleRate;
    await this.ctx.close();
    const n = this.chunks.reduce((a, c) => a + c.length, 0), all = new Float32Array(n);
    let o = 0;
    for (const c of this.chunks) { all.set(c, o); o += c.length; }
    return downsample(all, sr, 16000);
  }
}

const fmtMs = (v) => (v == null ? "–" : v >= 1000 ? `${(v / 1000).toFixed(1)} s` : `${Math.round(v)} ms`);
const callText = (c) => `${c.name}(${Object.entries(c.arguments || {})
  .filter(([, v]) => v !== null && v !== "" && !(Array.isArray(v) && !v.length))
  .map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", ")})`;

/* ---------------- panels */
function OrderPanel({ order, flashKeys, ticket }) {
  if (!order || !order.lines.length)
    return html`<p className="hint">The order appears here as you talk. Items, sizes and prices come only from the tool-server.</p>`;
  return html`<div>
    ${order.lines.map((l) => {
      const key = `${l.item_id}|${l.size}`;
      return html`<div key=${key} className=${"order-line" + (flashKeys.has(key) ? " flash" : "")}>
        <span className="q">${l.qty}×</span>
        <span className="n">${l.size ? l.size + " " : ""}${l.name}
          ${l.modifiers.length ? html`<div className="m">${l.modifiers.join(", ")}</div>` : null}</span>
      </div>`;
    })}
    <div className="total"><span>Total</span><span>$${order.total.toFixed(2)}</span></div>
    ${order.missing.length ? html`<div className="banner warn">Still to ask: ${order.missing.join(" ")}</div>` : null}
    ${order.done ? html`<div className="banner ok">Sent to the kitchen${ticket ? ` · ticket ${ticket}` : ""}</div>` : null}
  </div>`;
}

function TracePanel({ trace }) {
  if (!trace.length) return html`<p className="hint">Each turn shows what was heard, the tool calls (rules or LLM), and where the time went.</p>`;
  return html`<div>${trace.map((t, i) => {
    const bars = [["speech to text", t.asr_ms, ""], ["rules", t.timings.rules_ms, ""], ["LLM", t.timings.llm_ms, "llm"],
                  ["tools", t.timings.tools_ms, ""], ["turn round trip", t.rt, ""], ["first audio", t.first_audio, ""]]
      .filter(([, v]) => v != null);
    const max = Math.max(...bars.map(([, v]) => v), 1);
    return html`<div className="trace" key=${i}>
      <div className="row" style=${{ flexWrap: "wrap" }}>
        <span className="said">“${t.heard}”</span><span className="spacer"></span>
        <span className=${"chip " + t.source}>${t.source === "llm" ? "LLM" : t.source === "rules" ? "rules" : "no action"}</span>
        <span className="chip">prompt ${t.prompt_version}</span>
      </div>
      ${t.tool_calls.length ? html`<div className="call">${t.tool_calls.map(callText).join("\n")}</div>` : null}
      ${t.issues.length ? html`<div className="banner bad">${t.issues.map((x) => x.detail).join("; ")}</div>` : null}
      <div className="bars">${bars.map(([k, v, c]) => html`<span key=${k}>${k}</span>
        <i className=${c} style=${{ width: `${Math.max(2, (100 * v) / max)}%` }}></i><span className="v">${fmtMs(v)}</span>`)}</div>
    </div>`;
  })}</div>`;
}

function PromptPanel({ config, onSaved }) {
  const p = config && config.prompt;
  const [tpl, setTpl] = useState("");
  const [phrases, setPhrases] = useState({});
  const [ver, setVer] = useState("");
  const [note, setNote] = useState("");
  const [msg, setMsg] = useState(null);
  useEffect(() => {
    if (!p) return;
    setTpl(p.template); setPhrases(p.phrase_templates || p.phrases);
    setVer(`v${p.versions.length + 1}`); setMsg(null);
  }, [p && p.version, p && p.versions.length]);
  if (!p) return html`<p className="hint">Loading…</p>`;
  const src = p.phrase_templates || p.phrases;
  const vars = p.variables || { system: [], phrases: [] };
  const save = async () => {
    try {
      const changed = Object.fromEntries(Object.entries(phrases).filter(([k, v]) => v !== src[k]));
      const c = await api("/v1/prompts", { method: "POST",
        body: JSON.stringify({ version: ver, system: tpl, phrases: changed, note, activate: true }) });
      setMsg({ ok: true, text: `Saved ${ver}. It is live now.` });
      onSaved(c);
    } catch (e) { setMsg({ ok: false, text: e.message }); }
  };
  return html`<div className="form">
    <p className="hint">Live: <b>${p.name}</b> ${p.version} (active ${p.active}) · Jinja2 templates in configs/prompts/${p.name}.yaml, served by the prompt-server. Saving adds a new version; it is rejected if the template doesn't render, drops a required rule, or contains a price.</p>
    <label htmlFor="tpl">Agent prompt (Jinja2). Variables: ${vars.system.join(", ")}. Each menu item has name, category, sizes, modifiers; prices are not available on purpose.
      <textarea id="tpl" value=${tpl} onInput=${(e) => setTpl(e.target.value)}></textarea></label>
    <details><summary className="hint">Preview: the rendered prompt the LLM sees (${p.version})</summary>
      <pre className="call" style=${{ maxHeight: "240px", overflow: "auto" }}>${p.system}</pre></details>
    <p className="hint">Phrases (Jinja2). Variables: ${vars.phrases.join(", ")}. Totals are spoken only through {{ readback }}.</p>
    ${Object.keys(phrases).map((k) => html`<label key=${k} htmlFor=${"ph-" + k}>${k.replace(/_/g, " ")}
      <input className="field" id=${"ph-" + k} value=${phrases[k]} onInput=${(e) => setPhrases({ ...phrases, [k]: e.target.value })} /></label>`)}
    <div className="row">
      <input className="field" id="ver" aria-label="New version name" value=${ver} onInput=${(e) => setVer(e.target.value)} style=${{ maxWidth: "7em" }} />
      <input className="field" id="note" aria-label="Note" placeholder="what changed" value=${note} onInput=${(e) => setNote(e.target.value)} />
      <button className="primary" onClick=${save}>Save and use</button>
    </div>
    ${msg ? html`<div className=${"banner " + (msg.ok ? "ok" : "bad")}>${msg.text}</div>` : null}
  </div>`;
}

/* ---------------- Menu RAG: upload, chunk/index settings, retrieval metrics, search, parse + publish */
const METRIC_KEYS = [["recall@1", "recall@1"], ["recall@3", "recall@3"], ["recall@5", "recall@5"], ["mrr@5", "MRR@5"]];

function Delta({ now, before }) {
  if (before == null || now == null || Math.abs(now - before) < 0.0005) return null;
  const up = now > before;
  return html`<span style=${{ color: up ? "var(--ok)" : "var(--bad)", marginLeft: "6px", fontSize: ".8rem" }}>
    ${up ? "▲" : "▼"} ${Math.abs(now - before).toFixed(3)}</span>`;
}

function RagPanel({ onPublished }) {
  const [docs, setDocs] = useState([]);
  const [st, setSt] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [prev, setPrev] = useState(null);
  const [chunks, setChunks] = useState(null);
  const [q, setQ] = useState("can i get a large horchata");
  const [hits, setHits] = useState(null);
  const [preview, setPreview] = useState(null);
  const [brand, setBrand] = useState("");
  const [busy, setBusy] = useState(null);
  const [msg, setMsg] = useState(null);
  const [drag, setDrag] = useState(false);

  const refresh = async () => {
    const d = await api("/v1/rag/documents");
    setDocs(d.documents); setMetrics(d.metrics);
    setChunks(await api("/v1/rag/chunks?limit=40"));
  };
  useEffect(() => {
    api("/v1/rag/settings").then(setSt).catch((e) => setMsg({ ok: false, text: "rag-server: " + e.message }));
    refresh().catch(() => {});
  }, []);

  const run = async (label, f) => {
    setBusy(label); setMsg(null);
    try { await f(); } catch (e) { setMsg({ ok: false, text: e.message }); }
    setBusy(null);
  };
  const upload = (file) => run(`Uploading ${file.name}…`, async () => {
    const fd = new FormData(); fd.append("file", file);
    const r = await fetch("/v1/rag/documents", { method: "POST", body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || r.statusText);
    setPrev(metrics); await refresh();
    setMsg({ ok: true, text: `${file.name}: ${d.document.items} items parsed, ${d.document.chunks} chunks` +
      (d.document.warnings.length ? ` · ${d.document.warnings.length} warnings` : "") });
  });
  const apply = () => run("Re-indexing…", async () => {
    const r = await api("/v1/rag/settings", { method: "PUT", body: JSON.stringify(st) });
    setPrev(metrics); setMetrics(r.metrics); setSt(r.settings);
    setChunks(await api("/v1/rag/chunks?limit=40"));
    if (q.trim()) setHits(await api("/v1/rag/search", { method: "POST", body: JSON.stringify({ query: q }) }));
  });
  const search = () => run("Searching…", async () =>
    setHits(await api("/v1/rag/search", { method: "POST", body: JSON.stringify({ query: q }) })));
  const showMenu = (d) => run("Loading…", async () => {
    const r = await api(`/v1/rag/documents/${d.id}/menu`);
    setPreview({ doc: d, ...r }); setBrand(r.menu.brand);
  });
  const publish = () => run("Publishing…", async () => {
    const r = await api("/v1/rag/publish", { method: "POST", body: JSON.stringify({ doc_id: preview.doc.id, brand }) });
    setMsg({ ok: true, text: `Live: ${r.published.brand}, ${r.published.items} items. Start a new order to use it.` });
    onPublished(r.config);
  });
  const restore = () => run("Restoring…", async () => {
    const r = await api("/v1/rag/restore", { method: "POST" });
    setMsg({ ok: true, text: `Default menu restored: ${r.published.brand}.` }); onPublished(r.config);
  });
  const del = (d) => run("Deleting…", async () => { await api(`/v1/rag/documents/${d.id}`, { method: "DELETE" }); setPrev(metrics); await refresh(); });
  const set = (k, v) => setSt({ ...st, [k]: v });

  return html`<div className="form">
    <div className=${"drop" + (drag ? " on" : "")}
      onDragOver=${(e) => { e.preventDefault(); setDrag(true); }} onDragLeave=${() => setDrag(false)}
      onDrop=${(e) => { e.preventDefault(); setDrag(false); if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]); }}>
      <b>Upload a menu</b> <span className="hint">PDF, TXT, MD, CSV or JSON · drop it here or</span>
      <label className="filebtn" htmlFor="menufile">choose a file
        <input id="menufile" type="file" accept=".pdf,.txt,.md,.csv,.json" onChange=${(e) => e.target.files[0] && upload(e.target.files[0])} /></label>
    </div>
    ${busy ? html`<div className="banner warn">${busy}</div>` : null}
    ${msg ? html`<div className=${"banner " + (msg.ok ? "ok" : "bad")}>${msg.text}</div>` : null}

    <h3 className="sub">Documents</h3>
    ${docs.map((d) => html`<div key=${d.id} className="docrow">
      <div><b>${d.name}</b><div className="hint">${d.items} items · ${d.chunks} chunks · ${d.chars} chars${d.warnings.length ? ` · ${d.warnings.length} warnings` : ""}</div></div>
      <div className="row"><button onClick=${() => showMenu(d)}>Parsed menu</button><button onClick=${() => del(d)}>Delete</button></div>
    </div>`)}
    ${preview ? html`<div className="card inner">
      <div className="row" style=${{ flexWrap: "wrap" }}><b>${preview.doc.name}</b><span className="spacer"></span>
        <input className="field" id="brand" aria-label="Brand name" value=${brand} onInput=${(e) => setBrand(e.target.value)} style=${{ maxWidth: "14em" }} />
        <button className="primary" onClick=${publish}>Publish to agent</button></div>
      ${preview.warnings.length ? html`<div className="banner warn">${preview.warnings.join(" · ")}</div>` : null}
      <div className="tw"><table><thead><tr><th>Item</th><th>Category</th><th>Price / sizes</th><th>Options</th></tr></thead><tbody>
        ${preview.menu.items.map((it) => html`<tr key=${it.id}><td>${it.name}${it.aliases && it.aliases.length ? html`<div className="hint">aka ${it.aliases.join(", ")}</div>` : null}</td>
          <td>${it.category}</td>
          <td>${it.size_prices && Object.keys(it.size_prices).length ? Object.entries(it.size_prices).map(([s, p]) => `${s} $${p.toFixed(2)}`).join(" · ") : "$" + Number(it.price).toFixed(2)}</td>
          <td className="hint">${(it.modifiers || []).join(", ")}</td></tr>`)}
      </tbody></table></div>
    </div>` : null}
    <div className="row"><button onClick=${restore}>Restore default menu</button></div>

    <h3 className="sub">Chunking & retrieval</h3>
    ${st ? html`<div className="form"><div className="grid2">
      <label htmlFor="splitter">Splitter
        <select className="field" id="splitter" value=${st.splitter} onChange=${(e) => set("splitter", e.target.value)}>
          <option value="item">item-aware (one item per chunk)</option><option value="lines">line groups</option><option value="fixed">fixed characters</option></select></label>
      <label htmlFor="embedder">Retriever
        <select className="field" id="embedder" value=${st.embedder} onChange=${(e) => set("embedder", e.target.value)}>
          <option value="hybrid">hybrid (BM25 + MiniLM)</option><option value="bm25">BM25 (keywords)</option><option value="minilm">MiniLM (embeddings)</option></select></label>
      <label htmlFor="csize">Chunk size: ${st.chunk_size} chars
        <input id="csize" type="range" min="50" max="1500" step="10" value=${st.chunk_size} onInput=${(e) => set("chunk_size", +e.target.value)} /></label>
      <label htmlFor="cover">Overlap: ${st.chunk_overlap} chars
        <input id="cover" type="range" min="0" max=${Math.max(0, st.chunk_size - 10)} step="5" value=${Math.min(st.chunk_overlap, st.chunk_size - 10)} onInput=${(e) => set("chunk_overlap", +e.target.value)} /></label>
      <label htmlFor="alpha">Hybrid weight on embeddings: ${st.alpha.toFixed(2)}
        <input id="alpha" type="range" min="0" max="1" step="0.05" value=${st.alpha} disabled=${st.embedder !== "hybrid"} onInput=${(e) => set("alpha", +e.target.value)} /></label>
      <label htmlFor="topk">Top-k: ${st.top_k}
        <input id="topk" type="range" min="1" max="10" step="1" value=${st.top_k} onInput=${(e) => set("top_k", +e.target.value)} /></label>
      <label htmlFor="minsc">Minimum score
        <input className="field" id="minsc" type="number" min="0" step="0.05" value=${st.min_score} onInput=${(e) => set("min_score", +e.target.value || 0)} /></label>
      <label htmlFor="aug" className="check"><input id="aug" type="checkbox" checked=${st.augment_agent} onChange=${(e) => set("augment_agent", e.target.checked)} />
        Use retrieved chunks in the agent's LLM turns (prices stripped)</label>
    </div>
    <div className="row"><button className="primary" onClick=${apply} disabled=${!!busy}>Apply & re-index</button>
      <span className="hint">Metrics are recomputed on queries generated from the menu: exact names, misheard names (one letter dropped, like an ASR slip) and partial references.</span></div></div>` : html`<p className="hint">rag-server not reachable.</p>`}

    ${metrics && metrics.queries ? html`<div className="card inner">
      <div className="metrics">${METRIC_KEYS.map(([k, l]) => html`<div key=${k} className="metric">
        <span className="hint">${l}</span><b>${metrics[k] != null ? metrics[k].toFixed(3) : "–"}</b><${Delta} now=${metrics[k]} before=${prev && prev[k]} />
        <i style=${{ width: `${100 * (metrics[k] || 0)}%` }}></i></div>`)}</div>
      <div className="hint">${metrics.queries} queries · ${metrics.chunks} chunks (avg ${metrics.avg_chunk_chars}, max ${metrics.max_chunk_chars} chars) · index built in ${metrics.index_ms} ms · ${metrics.query_ms} ms per query</div>
      ${metrics.by_kind ? html`<div className="tw"><table><thead><tr><th>Query kind</th><th>n</th><th>recall@1</th><th>recall@3</th></tr></thead><tbody>
        ${Object.entries(metrics.by_kind).map(([k, v]) => html`<tr key=${k}><td>${k}</td><td>${v.n}</td><td>${v["recall@1"].toFixed(2)}</td><td>${v["recall@3"].toFixed(2)}</td></tr>`)}
      </tbody></table></div>` : null}
    </div>` : null}

    <h3 className="sub">Try a query</h3>
    <form className="row" onSubmit=${(e) => { e.preventDefault(); search(); }}>
      <input className="field" id="ragq" aria-label="Search query" value=${q} onInput=${(e) => setQ(e.target.value)} />
      <button type="submit">Search</button></form>
    ${hits ? html`<div>${hits.hits.length ? hits.hits.map((h) => html`<div key=${h.chunk_id} className="hit">
      <div className="row"><span className="chip">#${h.rank}</span><span className="chip">score ${h.score}</span>
        ${h.bm25 != null ? html`<span className="chip">bm25 ${h.bm25}</span>` : null}${h.dense != null ? html`<span className="chip">dense ${h.dense}</span>` : null}</div>
      <pre className="call">${h.text}</pre></div>`) : html`<p className="hint">No chunk scored above the minimum.</p>`}
      <p className="hint">${hits.ms} ms</p></div>` : null}

    ${chunks ? html`<details><summary className="hint">Chunks the retriever sees (${chunks.total})</summary>
      ${chunks.chunks.map((c) => html`<pre key=${c.i} className="call">#${c.i} · ${c.chars} chars\n${c.text}</pre>`)}</details>` : null}
  </div>`;
}

function MenuPanel({ menu }) {
  if (!menu) return html`<p className="hint">Loading…</p>`;
  return html`<div>${menu.items.map((it) => html`<div className="menu-item" key=${it.id}>
    <b>${it.name}</b> <span className="hint">$${it.price.toFixed(2)}</span>
    <div>${it.sizes.length ? "sizes: " + it.sizes.join(", ") + " · " : ""}${it.modifiers.join(", ")}</div></div>`)}</div>`;
}

/* ---------------- app */
function App() {
  const player = useRef(new Player());
  const rec = useRef(null);
  const msgsEnd = useRef(null);
  const [health, setHealth] = useState(null);
  const [config, setConfig] = useState(null);
  const [menu, setMenu] = useState(null);
  const [session, setSession] = useState(null);
  const [msgs, setMsgs] = useState([]);
  const [order, setOrder] = useState(null);
  const [flashKeys, setFlashKeys] = useState(new Set());
  const [ticket, setTicket] = useState(null);
  const [trace, setTrace] = useState([]);
  const [tab, setTab] = useState("order");
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [recording, setRecording] = useState(false);
  const [level, setLevel] = useState(0);
  const [err, setErr] = useState(null);

  useEffect(() => {
    api("/health").then(setHealth).catch((e) => setErr("agent-server unreachable: " + e.message));
    api("/v1/config").then(setConfig).catch(() => {});
    api("/v1/menu").then(setMenu).catch(() => {});
  }, []);
  useEffect(() => { msgsEnd.current && msgsEnd.current.scrollIntoView({ block: "end" }); }, [msgs]);

  const addMsg = (m) => {
    const id = Math.random().toString(36).slice(2);
    setMsgs((x) => [...x, { id, ...m }]);
    return id;
  };
  const patchMsg = (id, f) => setMsgs((x) => x.map((m) => (m.id === id ? { ...m, ...f(m) } : m)));

  /* agent speech: clauses appear and highlight as they play */
  const say = async (textToSay, extra = {}) => {
    const id = addMsg({ role: "agent", text: textToSay, clauses: [], on: -1, ...extra });
    if (!health || !health.tts) return null;
    return speak(textToSay, player.current, (i, c, when) => {
      patchMsg(id, (m) => ({ clauses: [...m.clauses, c.text] }));
      const ctx = player.current.ctx;
      setTimeout(() => patchMsg(id, () => ({ on: i })), Math.max(0, (when.start - ctx.currentTime) * 1000));
      setTimeout(() => patchMsg(id, (m) => (m.on === i ? { on: -1 } : {})), Math.max(0, (when.end - ctx.currentTime) * 1000));
    });
  };

  const start = async () => {
    setErr(null); player.current.stop();
    const s = await api("/v1/sessions", { method: "POST" });
    setSession(s.session_id); setMsgs([]); setOrder(null); setTrace([]); setTicket(null);
    const cfg = await api("/v1/config"); setConfig(cfg);
    await say(cfg.prompt.phrases.welcome || "What can I get for you?");
  };

  const send = async (said, asrMs) => {
    if (!said.trim() || !session) return;
    setBusy(true); setErr(null);
    addMsg({ role: "you", text: said, asr_ms: asrMs });
    const t0 = performance.now();
    try {
      const r = await api("/v1/turn", { method: "POST", body: JSON.stringify({ session_id: session, text: said }) });
      const rt = performance.now() - t0;
      const before = new Map((order ? order.lines : []).map((l) => [`${l.item_id}|${l.size}`, JSON.stringify(l)]));
      setFlashKeys(new Set(r.order.lines.map((l) => `${l.item_id}|${l.size}`)
        .filter((k, i) => before.get(k) !== JSON.stringify(r.order.lines[i]))));
      setOrder(r.order);
      const sub = r.tool_calls.find((c) => c.name === "submit_order");
      if (sub && r.order.done) setTicket("sent");
      if (r.processing) await say(r.processing, { kind: "processing" });
      const first = await say(r.reply);
      setTrace((t) => [{ ...r, rt, asr_ms: asrMs, first_audio: first != null ? rt + first : null }, ...t]);
    } catch (e) { setErr(e.message); }
    setBusy(false);
  };

  const toggleRec = async () => {
    if (!session) await start();
    if (!recording) {
      player.current.stop();                // talking over the agent stops it (barge-in)
      rec.current = new Recorder();
      try { await rec.current.start((v) => setLevel(v)); setRecording(true); }
      catch (e) { setErr("Microphone: " + e.message); }
      return;
    }
    setRecording(false); setLevel(0);
    const audio = await rec.current.stop();
    if (audio.length < 4000) return;
    setBusy(true);
    try {
      const r = await fetch("/v1/asr", { method: "POST", headers: { "content-type": "application/octet-stream" }, body: audio.buffer });
      const a = await r.json();
      setBusy(false);
      if (a.text.trim()) await send(a.text, a.ms); else setErr("Didn't hear any speech. Try again a bit closer to the mic.");
    } catch (e) { setBusy(false); setErr(e.message); }
  };

  useEffect(() => {                        // hold Space to talk (outside text fields)
    const down = (e) => { if (e.code === "Space" && !e.repeat && !["INPUT", "TEXTAREA"].includes(e.target.tagName)) { e.preventDefault(); if (!recording) toggleRec(); } };
    const up = (e) => { if (e.code === "Space" && !["INPUT", "TEXTAREA"].includes(e.target.tagName)) { e.preventDefault(); if (recording) toggleRec(); } };
    window.addEventListener("keydown", down); window.addEventListener("keyup", up);
    return () => { window.removeEventListener("keydown", down); window.removeEventListener("keyup", up); };
  });

  const p = config && config.prompt;
  return html`<div className="app">
    <header>
      <h1>${config ? config.brand : "Drive-thru"} <span>·</span> agent console</h1>
      <div className="chips">
        <span className=${"chip " + (health ? "ok" : "bad")}>${health ? "agent-server up" : "agent-server down"}</span>
        ${health ? html`<span className="chip">LLM ${health.llm}</span><span className="chip">ASR ${health.asr ? "on" : "off"} · TTS ${health.tts ? "on" : "off"}</span>` : null}
        ${config ? html`<span className="chip">policy ${config.policy}</span><span className="chip">prompt ${p.name} ${p.version}</span>` : null}
      </div>
      <span className="spacer"></span>
      <button className="primary" onClick=${start}>${session ? "New order" : "Start order"}</button>
    </header>
    <main>
      <section className="card convo" aria-label="Conversation">
        <h2>Conversation</h2>
        <div className="msgs">
          ${!msgs.length ? html`<div className="empty">Press <b>Start order</b>, then hold the mic button (or Space) and order, e.g. “two small waffle fries and a firebird sandwich, no pickles”.</div>` : null}
          ${msgs.map((m) => html`<div key=${m.id} className=${"msg " + m.role + (m.kind ? " " + m.kind : "")}>
            ${m.role === "agent" && m.clauses && m.clauses.length
              ? m.clauses.map((c, i) => html`<span key=${i} className=${"clause" + (m.on === i ? " on" : "")}>${c} </span>`)
              : m.text}
            ${m.role === "you" && m.asr_ms != null ? html`<div className="meta"><span className="chip">heard by Parakeet · ${fmtMs(m.asr_ms)}</span></div>` : null}
          </div>`)}
          <div ref=${msgsEnd}></div>
        </div>
        <div className="controls">
          <div className="mic">
            <button className=${recording ? "rec" : ""} onClick=${toggleRec} disabled=${busy || (health && !health.asr)}
              aria-label=${recording ? "Stop recording and send" : "Start recording"}>${recording ? "■" : "🎙"}</button>
            <div style=${{ flex: 1, display: "flex", flexDirection: "column", gap: "6px" }}>
              <div className="meter" aria-hidden="true"><i style=${{ width: `${Math.min(100, level * 900)}%` }}></i></div>
              <span className="hint">${recording ? "Listening… click again (or release Space) to send." : busy ? "Agent is working…" : "Click the mic or hold Space to talk."}</span>
            </div>
          </div>
          <form className="row" onSubmit=${(e) => { e.preventDefault(); const t = text; setText(""); (session ? Promise.resolve() : start()).then(() => send(t)); }}>
            <input id="say" aria-label="Type what the customer says" placeholder="…or type what the customer says" value=${text} onInput=${(e) => setText(e.target.value)} disabled=${busy} />
            <button type="submit" disabled=${busy || !text.trim()}>Send</button>
          </form>
          ${err ? html`<div className="banner bad">${err}</div>` : null}
        </div>
      </section>
      <section className="side">
        <div className="card">
          <div className="tabs" role="tablist">
            ${[["order", "Order"], ["trace", "Tool calls & latency"], ["rag", "Menu RAG"], ["prompt", "Prompt & phrases"], ["menu", "Menu"]].map(([k, l]) =>
              html`<button key=${k} role="tab" aria-selected=${tab === k} onClick=${() => setTab(k)}>${l}</button>`)}
          </div>
          <div className="panel" role="tabpanel">
            ${tab === "order" ? html`<${OrderPanel} order=${order} flashKeys=${flashKeys} ticket=${ticket} />` : null}
            ${tab === "trace" ? html`<${TracePanel} trace=${trace} />` : null}
            ${tab === "prompt" ? html`<${PromptPanel} config=${config} onSaved=${setConfig} />` : null}
            ${tab === "menu" ? html`<${MenuPanel} menu=${menu} />` : null}
            ${tab === "rag" ? html`<${RagPanel} onPublished=${(cfg) => { setConfig(cfg); api("/v1/menu").then(setMenu); }} />` : null}
          </div>
        </div>
      </section>
    </main>
  </div>`;
}

ReactDOM.createRoot(document.getElementById("root")).render(html`<${App} />`);

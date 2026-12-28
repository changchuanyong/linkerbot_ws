"use strict";
const main = document.getElementById("main");
const conn = document.getElementById("conn");
const S = { view: "list", runId: null, cursor: { cells: 0, events: 0, states: 0 },
  items: [], pictures: [], frames: [], detail: null, states: [], timer: null,
  autoscroll: true, sealedShown: false };

const esc = (s) => String(s ?? "").replace(/[&<>"']/g,
  (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (v, d = 3) => (v == null ? "—" : Number(v).toFixed(d));

async function api(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${r.status} ${path}`);
  return r.json();
}
function fileUrl(runId, rel) {
  return `/api/run/${encodeURIComponent(runId)}/file?path=${encodeURIComponent(rel)}`;
}
function stopTimer() { if (S.timer) { clearInterval(S.timer); S.timer = null; } }

/* ---------- run list ---------- */
async function renderList() {
  S.view = "list"; stopTimer();
  let runs;
  try { runs = await api("/api/runs"); conn.textContent = ""; }
  catch (e) { conn.textContent = "连接失败"; main.innerHTML = `<p class="errtext">${esc(e.message)}</p>`; return; }
  const rows = runs.map((r) => `
    <tr class="click" data-id="${esc(r.id)}">
      <td><span class="badge ${esc(r.status)}">${esc(r.status)}</span></td>
      <td>${esc(r.task || r.id)}<div class="dim">${esc(r.id)}</div></td>
      <td>${r.success === true ? '<span class="badge ok">success</span>'
        : r.success === false ? '<span class="badge fail">fail</span>'
        : r.end ? esc(r.end) : "—"}</td>
      <td class="kv">${r.step ?? "—"}${r.step_limit ? "/" + r.step_limit : ""}</td>
      <td class="kv">${r.cells ?? 0}</td>
      <td class="kv">${r.turns ?? 0}</td>
      <td class="kv">${r.seconds != null ? fmt(r.seconds, 1) + "s" : "—"}</td>
      <td class="kv ${r.errors ? "errtext" : ""}">${r.errors ?? 0}</td>
    </tr>`).join("");
  main.innerHTML = `<h1>运行列表 <span class="dim">(${runs.length})</span></h1>
    <div class="panel"><table>
      <thead><tr><th>状态</th><th>任务</th><th>结果</th><th>步数</th><th>cells</th><th>轮次</th><th>时长</th><th>错误</th></tr></thead>
      <tbody>${rows || '<tr><td colspan="8" class="dim">暂无运行记录</td></tr>'}</tbody>
    </table></div>`;
  main.querySelectorAll("tr.click").forEach((tr) =>
    tr.addEventListener("click", () => { location.hash = "#/run/" + encodeURIComponent(tr.dataset.id); }));
}

/* ---------- single run ---------- */
async function openRun(id) {
  S.view = "run"; S.runId = id; stopTimer();
  S.cursor = { cells: 0, events: 0, states: 0 };
  S.items = []; S.states = []; S.pictures = []; S.frames = []; S.sealedShown = false;
  main.innerHTML = `<p class="dim">加载 ${esc(id)} …</p>`;
  try {
    S.detail = await api(`/api/run/${encodeURIComponent(id)}`);
    const [cells, events, states, pics] = await Promise.all([
      api(`/api/run/${encodeURIComponent(id)}/cells?after=0`),
      api(`/api/run/${encodeURIComponent(id)}/events?after=0`),
      api(`/api/run/${encodeURIComponent(id)}/states?after=0`),
      api(`/api/run/${encodeURIComponent(id)}/pictures`),
    ]);
    S.cursor.cells = cells.items.length; S.cursor.events = events.items.length;
    S.cursor.states = states.items.length;
    S.items = merge(cells.items, events.items);
    S.states = states.items; S.pictures = pics.pictures; S.frames = pics.frames;
  } catch (e) { main.innerHTML = `<p class="errtext">${esc(e.message)}</p>`; return; }
  renderRun();
  if (S.detail.status === "running") startPolling();
  else showSealed();
}

function merge(cells, events) {
  const items = [];
  for (const e of events) if (["reply", "error", "finish", "nudge"].includes(e.kind))
    items.push({ t: e.t ?? 0, kind: "event", e });
  for (const c of cells) items.push({ t: c.t ?? 0, kind: "cell", c });
  items.sort((a, b) => a.t - b.t);
  return items;
}

function renderRun() {
  const d = S.detail, r = d.result || {};
  const head = `
    <div class="toolbar">
      <button id="back">← 列表</button>
      <span class="badge ${esc(d.status)}">${esc(d.status)}</span>
      <label><input type="checkbox" id="autoscroll" ${S.autoscroll ? "checked" : ""}> 自动滚动</label>
      <span class="dim">${esc(S.runId)}</span>
    </div>
    <div class="panel">
      <h1>${esc(r.task || d.prompt?.split("\n").find((l) => l.trim() && !l.startsWith("#")) || S.runId)}</h1>
      <div class="kv dim">
        ${r.end ? `end=${esc(r.end)} · ` : ""}${r.success === true ? "success · " : ""}
        turns=${r.turns ?? "…"} · cells=${r.cells ?? S.cursor.cells} ·
        steps=${r.step ?? "…"}${r.step_limit ? "/" + r.step_limit : ""} ·
        ${r.seconds != null ? fmt(r.seconds, 1) + "s" : "运行中"}
        ${r.tokens ? ` · tokens=${esc(JSON.stringify(r.tokens))}` : ""}
      </div>
      ${r.errors?.length ? `<details><summary class="errtext">errors (${r.errors.length})</summary><pre class="err">${esc(r.errors.join("\n"))}</pre></details>` : ""}
      ${d.card ? `<details><summary>task card</summary><pre>${esc(JSON.stringify(d.card, null, 1))}</pre></details>` : ""}
    </div>`;
  main.innerHTML = head + `
    <div class="grid">
      <div>
        <h2>时间线</h2><div id="timeline"></div>
        <div id="sealed"></div>
      </div>
      <div>
        <h2>TCP 轨迹（俯视 x/y）</h2><div id="path" class="panel"></div>
        <h2>高度 z 剖面</h2><div id="zprof" class="panel"></div>
        <h2>最新状态</h2><div id="states" class="panel"></div>
        <h2>图片 <span class="dim">(pictures/)</span></h2><div id="gallery" class="panel gallery"></div>
      </div>
    </div>`;
  document.getElementById("back").addEventListener("click", () => { location.hash = "#"; });
  document.getElementById("autoscroll").addEventListener("change", (e) => { S.autoscroll = e.target.checked; });
  renderTimeline(); renderStates(); renderGallery();
}

function renderTimeline() {
  const tl = document.getElementById("timeline");
  if (!tl) return;
  tl.innerHTML = S.items.map((it) => it.kind === "event" ? eventHtml(it.e) : cellHtml(it.c)).join("");
  tl.querySelectorAll("img[data-zoom]").forEach((img) =>
    img.addEventListener("click", () => lightbox(img.src)));
  if (S.autoscroll && S.detail?.status === "running")
    tl.lastElementChild?.scrollIntoView({ block: "end" });
}

function eventHtml(e) {
  if (e.kind === "reply") {
    return `<div class="item reply">
      <div class="meta">模型 reply · turn ${e.turn ?? "?"} · ${fmt(e.seconds, 2)}s
        ${e.usage ? ` · tokens ${esc(JSON.stringify(e.usage))}` : ""}</div>
      ${e.text ? `<pre>${esc(e.text)}</pre>` : ""}
      ${e.reasoning ? `<details><summary>reasoning</summary><pre>${esc(e.reasoning)}</pre></details>` : ""}
    </div>`;
  }
  if (e.kind === "error") return `<div class="item error"><div class="meta">episode error</div><pre class="err">${esc(e.traceback || JSON.stringify(e))}</pre></div>`;
  if (e.kind === "finish") return `<div class="item"><div class="meta">finish</div><pre>${esc(JSON.stringify(e, null, 1))}</pre></div>`;
  return `<div class="item"><div class="meta">${esc(e.kind)}</div><pre>${esc(JSON.stringify(e))}</pre></div>`;
}

function cellHtml(c) {
  const calls = (c.calls || []).map((call) => {
    const bad = call.error || call.stop;
    const arg = call.args != null ? JSON.stringify(call.args) : "";
    return `<details class="chip ${bad ? "bad" : ""}"><summary>robot.${esc(call.name)}${call.s != null ? ` · ${fmt(call.s, 2)}s` : ""}${bad ? " ✗" : ""}</summary>
      <pre>${esc(arg)}\n→ ${esc(call.error || call.stop || JSON.stringify(call.result ?? null))}</pre></details>`;
  }).join("");
  const frames = S.frames.filter((f) => f.startsWith(`frames/cell${String(c.cell).padStart(3, "0")}_`));
  const frameHtml = frames.map((f) =>
    `<figure><img data-zoom src="${fileUrl(S.runId, f)}" loading="lazy"><figcaption>${esc(f.split("/")[1])}</figcaption></figure>`).join("");
  return `<div class="item cell">
    <div class="meta">cell ${c.cell} · turn ${c.turn ?? "?"} · ${fmt(c.seconds, 2)}s
      · step ${c.step_before ?? "?"}→${c.step_after ?? "?"}${c.stopped ? " · STOPPED" : ""}${c.restarted ? " · restarted" : ""}</div>
    <pre class="code">${esc(c.code)}</pre>
    ${c.output ? `<pre>${esc(c.output)}</pre>` : ""}
    ${c.error ? `<pre class="err">${esc(c.error)}</pre>` : ""}
    ${calls ? `<div>${calls}</div>` : ""}
    ${frameHtml ? `<div class="gallery">${frameHtml}</div>` : ""}
  </div>`;
}

function tcpOf(s) {
  const T = s.T_base_tcp;
  return Array.isArray(T) && T.length === 4 ? [T[0][3], T[1][3], T[2][3]] : null;
}

function renderStates() {
  const pts = S.states.map(tcpOf).filter(Boolean);
  const pathEl = document.getElementById("path");
  const zEl = document.getElementById("zprof");
  if (pathEl) pathEl.innerHTML = pts.length ? pathSvg(pts) : '<span class="dim">暂无状态记录</span>';
  if (zEl) zEl.innerHTML = pts.length ? zSvg(pts) : "";
  const el = document.getElementById("states");
  if (!el) return;
  const last = S.states.slice(-6).reverse();
  el.innerHTML = last.length ? `<table class="kv"><thead><tr><th>TCP x/y/z (m)</th><th>手 %</th><th>只读</th></tr></thead><tbody>` +
    last.map((s) => {
      const p = tcpOf(s) || [];
      return `<tr><td>${p.map((v) => fmt(v)).join(" / ")}</td>
        <td>${esc((s.gripper_percent || []).map((v) => Math.round(v)).join(","))}</td>
        <td>${s.read_only ? "是" : "否"}</td></tr>`;
    }).join("") + "</tbody></table>" : '<span class="dim">暂无</span>';
}

function pathSvg(pts) {
  const W = 340, H = 260, P = 26;
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const sx = (x1 - x0) || 1e-6, sy = (y1 - y0) || 1e-6;
  const X = (x) => P + (x - x0) / sx * (W - 2 * P);
  const Y = (y) => H - P - (y - y0) / sy * (H - 2 * P);  // +y left/up in plot
  const line = pts.map((p, i) => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(" ");
  const first = pts[0], last = pts[pts.length - 1];
  return `<svg viewBox="0 0 ${W} ${H}" width="100%">
    <polyline points="${line}" fill="none" stroke="#48b0b4" stroke-width="1.6"/>
    <circle cx="${X(first[0])}" cy="${Y(first[1])}" r="4" fill="#3fb950"/>
    <circle cx="${X(last[0])}" cy="${Y(last[1])}" r="4" fill="#58a6ff"/>
    <text x="${P}" y="${H - 8}" fill="#8b98a9" font-size="10">x ${fmt(x0)}→${fmt(x1)} m</text>
    <text x="${P}" y="14" fill="#8b98a9" font-size="10">y ${fmt(y0)}→${fmt(y1)} m（上=+y）</text>
  </svg>`;
}

function zSvg(pts) {
  const W = 340, H = 90, P = 18;
  const zs = pts.map((p) => p[2]);
  const z0 = Math.min(...zs), z1 = Math.max(...zs);
  const sz = (z1 - z0) || 1e-6;
  const line = pts.map((p, i) =>
    `${(P + i / Math.max(1, pts.length - 1) * (W - 2 * P)).toFixed(1)},${(H - P - (p[2] - z0) / sz * (H - 2 * P)).toFixed(1)}`).join(" ");
  return `<svg viewBox="0 0 ${W} ${H}" width="100%">
    <polyline points="${line}" fill="none" stroke="#d29922" stroke-width="1.4"/>
    <text x="${P}" y="12" fill="#8b98a9" font-size="10">z ${fmt(z0)}→${fmt(z1)} m（按状态序号）</text>
  </svg>`;
}

function renderGallery() {
  const el = document.getElementById("gallery");
  if (!el) return;
  el.innerHTML = S.pictures.length ? S.pictures.map((p) =>
    `<figure><img data-zoom loading="lazy" src="${fileUrl(S.runId, p.file)}">
     <figcaption>#${p.number ?? "?"} ${esc(p.kind)}</figcaption></figure>`).join("")
    : '<span class="dim">暂无图片</span>';
  el.querySelectorAll("img[data-zoom]").forEach((img) =>
    img.addEventListener("click", () => lightbox(img.src)));
}

function lightbox(src) {
  let lb = document.getElementById("lightbox");
  if (!lb) {
    lb = document.createElement("div"); lb.id = "lightbox";
    lb.innerHTML = "<img>"; document.body.appendChild(lb);
    lb.addEventListener("click", () => { lb.style.display = "none"; });
  }
  lb.querySelector("img").src = src; lb.style.display = "flex";
}

/* ---------- live follow ---------- */
function startPolling() {
  stopTimer();
  S.timer = setInterval(poll, 2000);
}
async function poll() {
  const id = encodeURIComponent(S.runId);
  try {
    const [cells, events, states, pics, detail] = await Promise.all([
      api(`/api/run/${id}/cells?after=${S.cursor.cells}`),
      api(`/api/run/${id}/events?after=${S.cursor.events}`),
      api(`/api/run/${id}/states?after=${S.cursor.states}`),
      api(`/api/run/${id}/pictures`),
      api(`/api/run/${id}`),
    ]);
    S.cursor.cells += cells.items.length;
    S.cursor.events += events.items.length;
    S.cursor.states += states.items.length;
    S.items = S.items.concat(merge(cells.items, events.items)).sort((a, b) => a.t - b.t);
    S.states = S.states.concat(states.items);
    S.pictures = pics.pictures; S.frames = pics.frames;
    S.detail = detail;
    conn.textContent = "实时跟随中 · " + new Date().toLocaleTimeString();
    renderTimeline(); renderStates(); renderGallery();
    if (detail.status !== "running") { stopTimer(); showSealed(); }
  } catch (e) { conn.textContent = "轮询失败：" + e.message; }
}

async function showSealed() {
  if (S.sealedShown) return;
  S.sealedShown = true;
  conn.textContent = "已 sealed";
  const id = encodeURIComponent(S.runId);
  const box = document.getElementById("sealed");
  if (!box) return;
  let html = "";
  try {
    const audit = await api(`/api/run/${id}/audit`);
    html += `<details><summary>controller-audit (${audit.length ?? "?"} 条)</summary><pre>${esc(JSON.stringify(audit, null, 1))}</pre></details>`;
  } catch { /* no audit */ }
  try {
    const tr = await api(`/api/run/${id}/transcript`);
    html += `<details><summary>transcript (${tr.length} 条消息)</summary><pre>${esc(JSON.stringify(tr, null, 1))}</pre></details>`;
  } catch { /* still running */ }
  box.innerHTML = html;
  const badge = main.querySelector(".badge.running, .badge.stale");
  if (badge) { badge.className = "badge sealed"; badge.textContent = "sealed"; }
}

/* ---------- routing ---------- */
function route() {
  const m = location.hash.match(/^#\/run\/(.+)$/);
  if (m) openRun(decodeURIComponent(m[1]));
  else renderList();
}
window.addEventListener("hashchange", route);
document.getElementById("brand").addEventListener("click", (e) => { e.preventDefault(); location.hash = "#"; });
route();
setInterval(() => { if (S.view === "list") renderList(); }, 5000);
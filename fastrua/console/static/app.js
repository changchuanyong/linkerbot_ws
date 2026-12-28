"use strict";
let TOKEN = null;
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g,
  (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function toast(msg, bad = false) {
  const t = $("toast");
  t.textContent = msg;
  t.className = "toast" + (bad ? " bad" : "");
  clearTimeout(t._h);
  t._h = setTimeout(() => t.classList.add("hidden"), 5000);
}

async function api(method, path, body) {
  const headers = { "Content-Type": "application/json" };
  if (TOKEN) headers["X-Operator-Token"] = TOKEN;
  const r = await fetch(path, { method, headers, body: body == null ? undefined : JSON.stringify(body) });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || data.detail || `${r.status} ${path}`);
  return data;
}
const post = (path, body) => api("POST", path, body ?? {});

async function guarded(fn) {
  try { await fn(); } catch (e) { toast(e.message, true); }
}

/* ---------- state polling ---------- */
async function refresh() {
  try {
    const s = await api("GET", "/api/state");
    const mode = $("mode");
    mode.textContent = s.mode;
    mode.className = "badge " + s.mode;
    $("release").classList.toggle("hidden", !s.estopped);
    if (!s.operator_present) TOKEN = null;
    $("operator").checked = s.operator_present;
    $("services").innerHTML = Object.entries(s.services).map(([name, st]) => `
      <tr><td>${esc(name)}</td><td><span class="badge ${st === "ok" ? "ok" : st === "starting" ? "running" : ""}">${esc(st)}</span></td>
      <td><button data-svc="${esc(name)}" data-sact="start">启动</button>
          <button data-svc="${esc(name)}" data-sact="stop">停止</button></td></tr>`).join("");
    $("services").querySelectorAll("button").forEach((b) =>
      b.addEventListener("click", () => guarded(() =>
        post(`/api/services/${b.dataset.svc}/${b.dataset.sact}`))));
    const ep = s.episode || {};
    $("ep-status").textContent = JSON.stringify(ep, null, 1);
    $("ep-start").disabled = !!ep.active;
    $("ep-stop").disabled = !ep.active;
    $("ep-kill").disabled = !ep.active;
    const cal = s.calibration || {};
    $("allow-motion").title = `calibration_review.status=${cal.status}`;
  } catch (e) { /* server briefly unreachable */ }
  try {
    const m = await api("GET", "/api/manual/state");
    const dev = (m.devices || {})[$("device").value] || {};
    $("dev-state").textContent = JSON.stringify({
      connected: dev.connected, enabled: dev.enabled,
      angles: (dev.angles || []).map((v) => +v.toFixed(3)),
      pose: (dev.pose || []).map((v) => +v.toFixed(3)),
      speed_ratio: dev.speed_ratio, last_error: dev.last_error,
    }, null, 1);
    const isArm = $("device").value === "left_arm";
    $("arm-controls").classList.toggle("hidden", !isArm);
    $("hand-controls").classList.toggle("hidden", isArm);
    const idx = $("step-index");
    const want = isArm ? (dev.joint_names || []).map((n, i) => [i, n])
      : [[0, "x"], [1, "y"], [2, "z"], [3, "rx"], [4, "ry"], [5, "rz"]];
    if (idx.options.length !== want.length) {
      idx.innerHTML = want.map(([i, n]) => `<option value="${i}">${i} ${esc(n)}</option>`).join("");
    }
  } catch (e) { $("dev-state").textContent = "robot_ui 不可达: " + e.message; }
}

async function refreshRuns() {
  try {
    const runs = await api("GET", "/api/runs");
    $("runs").innerHTML = runs.slice(0, 8).map((r) => `
      <tr><td><span class="badge ${esc(r.status)}">${esc(r.status)}</span></td>
      <td class="kv">${esc(r.id)}</td><td class="kv">${r.cells ?? 0}</td>
      <td class="kv ${r.errors ? "errtext" : ""}">${r.errors ?? 0}</td></tr>`).join("")
      || '<tr><td colspan="4" class="dim">暂无</td></tr>';
  } catch (e) { /* ignore */ }
}

/* ---------- wiring ---------- */
$("operator").addEventListener("change", (e) => guarded(async () => {
  const r = await post("/api/operator", { present: e.target.checked });
  TOKEN = r.token;
  toast(r.operator_present ? "操作员在场已确认" : "操作员在场已撤销");
}));
$("estop").addEventListener("click", () => {
  if (!confirm("E-STOP：停止 robot_ui 两设备 + 当前 episode，并 latch。确认？")) return;
  guarded(() => post("/api/estop"));
});
$("release").addEventListener("click", () => {
  if (!confirm("确认解除 E-STOP？（确认现场安全后）")) return;
  guarded(() => post("/api/estop/release", { confirm: true }));
});
$("ep-start").addEventListener("click", () => guarded(() => post("/api/episode", {
  task: $("task").value, allow_motion: $("allow-motion").checked,
  disconnect_confirm: $("disconnect-confirm").checked,
})));
$("ep-stop").addEventListener("click", () => guarded(() => post("/api/episode/stop", {})));
$("ep-kill").addEventListener("click", () => {
  if (!confirm("SIGKILL 会跳过清理：臂保持使能、无审计。仅最后手段。确认？")) return;
  guarded(() => post("/api/episode/stop", { force: true, confirm: true }));
});
document.querySelectorAll("#manual-panel [data-act]").forEach((b) =>
  b.addEventListener("click", () => guarded(() =>
    post(`/api/manual/${$("device").value}/${b.dataset.act}`, {}))));
document.querySelectorAll("#hand-controls [data-preset]").forEach((b) =>
  b.addEventListener("click", () => guarded(() =>
    post(`/api/manual/hands/${$("device").value}/preset/${b.dataset.preset}`, {}))));
$("joint-step").addEventListener("click", () => guarded(() =>
  post(`/api/manual/${$("device").value}/angle-step`,
    { index: +$("step-index").value, delta: +$("step-delta").value })));
$("pose-step").addEventListener("click", () => guarded(() =>
  post(`/api/manual/${$("device").value}/pose-step`,
    { index: +$("step-index").value, delta: +$("step-delta").value })));
$("speed-set").addEventListener("click", () => guarded(() =>
  post(`/api/manual/${$("device").value}/speed`, { ratio: +$("speed-ratio").value })));
$("device").addEventListener("change", refresh);
$("camera").addEventListener("error", () => {
  setTimeout(() => { $("camera").src = "/api/camera/stream?t=" + Date.now(); }, 3000);
});

refresh(); refreshRuns();
setInterval(refresh, 2000);
setInterval(refreshRuns, 5000);
const state = {
  currentProjectId: null,
  currentSolutionId: null,
  pendingConfirmId: null,
  chatRunning: false,
};

async function api(path, options = {}, retried = false) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (res.status === 401 && !retried && path !== "/api/auth/login") {
    const username = prompt("需要登录，请输入用户名（默认 default）", "default");
    if (username !== null) {
      const pwd = prompt("请输入密码");
      if (pwd !== null) {
        const lr = await fetch("/api/auth/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ username, password: pwd }),
        });
        if (lr.ok) return api(path, options, true);
      }
    }
  }
  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = text; }
  if (!res.ok) {
    const detail = data && data.detail ? data.detail : (data && data.error) || res.statusText;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return data;
}

function $(id) { return document.getElementById(id); }

function toast(msg, kind = "info") {
  const el = document.createElement("div");
  el.textContent = msg;
  el.style.cssText = `position:fixed;right:16px;bottom:16px;padding:8px 12px;border-radius:6px;z-index:99;font-size:13px;color:#fff;background:${kind === "error" ? "#c0392b" : "#1f6feb"};max-width:420px;white-space:pre-wrap;`;
  document.body.appendChild(el);
  setTimeout(() => el.remove(), 4000);
}

const messages = $("messages");
let followLatest = true;
messages.addEventListener("scroll", () => {
  followLatest = messages.scrollHeight - messages.clientHeight - messages.scrollTop <= 24;
});
new MutationObserver(() => {
  if (followLatest) messages.scrollTop = messages.scrollHeight;
}).observe(messages, { childList: true, subtree: true, characterData: true });

function renderMessage(role, text, extraClass = "") {
  const wrap = document.createElement("div");
  wrap.className = `msg ${role} ${extraClass}`.trim();
  const roleEl = document.createElement("div");
  roleEl.className = "role";
  roleEl.textContent = role === "user" ? "你" : role === "tool" ? "工具" : role === "error" ? "错误" : "助手";
  const body = document.createElement("div");
  body.className = "body";
  body.textContent = text;
  wrap.appendChild(roleEl);
  wrap.appendChild(body);
  if (role === "user") followLatest = true;
  messages.appendChild(wrap);
  return body;
}

async function refreshAll() {
  await Promise.all([loadProjects(), loadInfo()]);
  await refreshProjectScoped();
}

function loadInfo() {
  return api("/api/info").then((data) => {
    $("stateBadge").textContent = data.state || "idle";
    const cur = data.current_project_id;
    if (cur) {
      $("projectBadge").textContent = `项目 ${cur}`;
    } else {
      $("projectBadge").textContent = "未打开项目";
    }
  }).catch((e) => toast(e.message, "error"));
}

async function loadProjects() {
  const data = await api("/api/projects");
  state.currentProjectId = data.current_project_id;
  const list = $("projectList");
  list.innerHTML = "";
  for (const p of data.projects || []) {
    const li = document.createElement("li");
    li.textContent = `${p.name} (${p.id})`;
    if (p.id === state.currentProjectId) li.classList.add("active");
    li.onclick = () => switchProject(p.id);
    list.appendChild(li);
  }
  if (!state.currentProjectId) {
    $("projectCard").textContent = "未打开项目";
    $("memoryView").textContent = "—";
    $("fileList").innerHTML = "";
  }
}

async function refreshProjectScoped() {
  if (!state.currentProjectId) {
    $("solutionList").innerHTML = "";
    $("runList").innerHTML = "";
    $("fileList").innerHTML = "";
    return;
  }
  try {
    const [proj, sols, runs, files, mcp, jobs, cams, plcs] = await Promise.all([
      api(`/api/projects/${state.currentProjectId}`),
      api(`/api/solutions?project_id=${encodeURIComponent(state.currentProjectId)}`),
      api(`/api/projects/${state.currentProjectId}/runs?limit=20`),
      api(`/api/projects/${state.currentProjectId}/files`),
      api("/api/mcp"),
      api("/api/jobs?limit=20"),
      api("/api/cameras"),
      api("/api/plcs"),
    ]);
    state.cameras = cams.cameras || [];
    $("projectCard").textContent = `${proj.project.name}\n${proj.project.id}\nspec: ${JSON.stringify(proj.project.spec || {}, null, 2)}`;
    $("memoryView").textContent = proj.memory || "—";
    renderSolutions(sols.solutions || []);
    renderRuns(runs.runs || []);
    renderFiles(files.files || []);
    renderMcp(mcp.servers || []);
    const jl = $("jobList");
    jl.innerHTML = "";
    for (const j of jobs.jobs || []) {
      const li = document.createElement("li");
      li.textContent = `${j.id} · ${j.kind} · ${j.status} · ${Math.round((j.progress || 0) * 100)}%${j.error ? " · " + j.error : ""}`;
      if (j.status === "running" || j.status === "queued") {
        const btn = document.createElement("button");
        btn.textContent = "取消";
        btn.onclick = async () => {
          try { await api(`/api/jobs/${encodeURIComponent(j.id)}/cancel`, { method: "POST" }); refreshProjectScoped(); }
          catch (e) { toast(e.message, "error"); }
        };
        li.appendChild(btn);
      }
      jl.appendChild(li);
    }
    const cl = $("cameraList");
    cl.innerHTML = "";
    for (const c of cams.cameras || []) {
      const li = document.createElement("li");
      li.textContent = `${c.name} (${c.id}) · ${c.type} · ${c.enabled ? (c.available ? "在线" : "离线") : "停用"}`;
      const cap = document.createElement("button");
      cap.textContent = "采集";
      cap.onclick = async () => {
        const countStr = prompt("采集帧数", "3");
        if (countStr === null) return;
        const modelId = prompt("采集后推理模型（留空不推理）", "builtin-anomaly-v1");
        if (!window.confirm(`从 ${c.name} 采集 ${countStr} 帧到当前项目？`)) return;
        try {
          const r = await api(`/api/cameras/${encodeURIComponent(c.id)}/capture`, {
            method: "POST",
            body: JSON.stringify({
              project_id: state.currentProjectId,
              count: parseInt(countStr, 10) || 1,
              model_id: (modelId || "").trim(),
              confirm: true,
            }),
          });
          toast(`采集完成：${r.acquisition_id}` + (r.run_id ? ` / run ${r.run_id}` : ""));
          await refreshProjectScoped();
        } catch (e) { toast(e.message, "error"); }
      };
      li.appendChild(cap);
      cl.appendChild(li);
    }
    const pl = $("plcList");
    pl.innerHTML = "";
    for (const p of plcs.plcs || []) {
      const li = document.createElement("li");
      li.textContent = `${p.name} (${p.id}) · ${p.type} · ${p.enabled ? (p.available ? "在线" : "离线") : "停用"}`;
      const btn = document.createElement("button");
      btn.textContent = "运行周期";
      btn.onclick = async () => {
        const cameraId = state.cameras[0] ? state.cameras[0].id : "sim-camera-01";
        const modelId = prompt("视觉模型", "builtin-anomaly-v1") || "builtin-anomaly-v1";
        const cyclesStr = prompt("触发周期数", "1");
        if (cyclesStr === null) return;
        if (!window.confirm(`通过 ${p.name} 触发 ${cyclesStr} 个周期（相机 ${cameraId}）？`)) return;
        try {
          const r = await api(`/api/plcs/${encodeURIComponent(p.id)}/cycle`, {
            method: "POST",
            body: JSON.stringify({
              project_id: state.currentProjectId,
              camera_id: cameraId,
              model_id: modelId,
              cycles: parseInt(cyclesStr, 10) || 1,
              confirm: true,
            }),
          });
          toast(`触发闭环完成：NG ${r.ng}/${r.total}`);
          await refreshProjectScoped();
        } catch (e) { toast(e.message, "error"); }
      };
      li.appendChild(btn);
      pl.appendChild(li);
    }
  } catch (e) {
    toast(e.message, "error");
  }
}

function renderFiles(files) {
  const ul = $("fileList");
  ul.innerHTML = "";
  for (const f of files.slice(0, 80)) {
    const li = document.createElement("li");
    li.textContent = `${f.path} (${f.size}B)${f.readable ? "" : " [不可读]"}`;
    ul.appendChild(li);
  }
}

function renderSolutions(solutions) {
  const ul = $("solutionList");
  ul.innerHTML = "";
  for (const s of solutions) {
    const li = document.createElement("li");
    li.textContent = `${s.name} · v${s.version} · ${s.status}`;
    if (s.id === state.currentSolutionId) li.classList.add("active");
    li.onclick = () => selectSolution(s.id);
    ul.appendChild(li);
  }
}

function renderRuns(runs) {
  const ul = $("runList");
  ul.innerHTML = "";
  for (const r of runs) {
    const li = document.createElement("li");
    li.textContent = `${r.id} · ${r.status} · ${r.model_id} · NG ${r.metrics?.ng ?? "?"}/${r.metrics?.total ?? "?"}`;
    li.onclick = () => openRun(r.id);
    ul.appendChild(li);
  }
}

function renderMcp(servers) {
  const ul = $("mcpList");
  ul.innerHTML = "";
  for (const s of servers) {
    const li = document.createElement("li");
    li.textContent = `${s.id} [${s.transport}] ${s.enabled ? (s.available ? "在线" : "离线") : "停用"} · ${s.url}`;
    const btn = document.createElement("button");
    btn.textContent = "测试";
    btn.onclick = async () => {
      try {
        const r = await api(`/api/mcp/${encodeURIComponent(s.id)}/test`, { method: "POST" });
        toast(JSON.stringify(r));
        refreshProjectScoped();
      } catch (e) { toast(e.message, "error"); }
    };
    li.appendChild(btn);
    ul.appendChild(li);
  }
}

async function switchProject(pid) {
  try {
    const data = await api("/api/projects/switch", { method: "POST", body: JSON.stringify({ project_id: pid }) });
    state.currentProjectId = pid;
    followLatest = true;
    messages.innerHTML = "";
    state.currentSolutionId = null;
    toast(`已切换到 ${data.project.name}`);
    await refreshAll();
  } catch (e) { toast(e.message, "error"); }
}

async function createProject() {
  const name = $("newProjectName").value.trim();
  if (!name) return toast("请输入项目名称", "error");
  try {
    const data = await api("/api/projects", { method: "POST", body: JSON.stringify({ name }) });
    $("newProjectName").value = "";
    toast(`已创建 ${data.project.name}`);
    await loadProjects();
    await switchProject(data.project.id);
  } catch (e) { toast(e.message, "error"); }
}

async function selectSolution(sid) {
  state.currentSolutionId = sid;
  try {
    const data = await api(`/api/solutions/${encodeURIComponent(sid)}`);
    $("solutionDetail").textContent = `${data.solution.name} v${data.solution.version} [${data.solution.status}]\n${JSON.stringify(data.spec, null, 2)}\nversions: ${data.versions.map(v => v.version).join(",")}`;
    await refreshProjectScoped();
  } catch (e) { toast(e.message, "error"); }
}

async function createSolution() {
  if (!state.currentProjectId) return toast("请先打开项目", "error");
  const name = prompt("方案名称", "缺陷检测方案");
  if (!name) return;
  try {
    const data = await api("/api/solutions", {
      method: "POST",
      body: JSON.stringify({ project_id: state.currentProjectId, name, spec: { model: { id: "builtin-anomaly-v1" }, params: {}, judgement: {} } }),
    });
    state.currentSolutionId = data.solution.id;
    toast(`已创建方案 ${name}`);
    await refreshProjectScoped();
    await selectSolution(state.currentSolutionId);
  } catch (e) { toast(e.message, "error"); }
}

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
}

async function previewSolution() {
  if (!state.currentSolutionId) return toast("请先选择方案", "error");
  try {
    const data = await api(`/api/solutions/${encodeURIComponent(state.currentSolutionId)}/preview`);
    const run = data.latest_run;
    let html = `<div class="preview-block"><div><b>${esc(data.solution.name)}</b> · v${esc(data.version)} · ${esc(data.solution.status)}</div>`;
    html += `<div>spec_hash: ${esc(data.spec_hash).slice(0, 16)}…</div>`;
    if (!run) {
      html += `<div>尚无执行记录（未验证）</div>`;
    } else {
      const m = run.metrics || {};
      html += `<div>run: ${esc(run.id)} · ${esc(run.status)} · NG ${esc(m.ng ?? "?")}/${esc(m.total ?? "?")} · specs ${esc(run.spec_hash || "-").slice(0, 12)}…</div>`;
      if ((data.overlay_urls || []).length) {
        html += `<div class="thumb-grid">`;
        for (const url of data.overlay_urls) html += `<img src="${esc(url)}" alt="overlay" />`;
        html += `</div>`;
      }
      html += `<table><thead><tr><th>文件</th><th>判定</th><th>分数</th><th>缺陷</th></tr></thead><tbody>`;
      for (const r of run.results || []) {
        html += `<tr><td>${esc(r.file)}</td><td class="${r.verdict === "NG" ? "ng" : "ok"}">${esc(r.verdict)}</td><td>${esc(r.score)}</td><td>${(r.defects || []).length}</td></tr>`;
      }
      html += `</tbody></table>`;
    }
    if ((data.artifacts || []).length) {
      html += `<div>制品：${data.artifacts.map((a) => `${esc(a.kind)}:${esc(a.sha256).slice(0, 10)}…`).join(" · ")}</div>`;
    }
    html += `</div>`;
    $("previewView").innerHTML = html;
  } catch (e) { toast(e.message, "error"); }
}

async function applyPatchPrompt() {
  if (!state.currentSolutionId) return toast("请先选择方案", "error");
  const raw = prompt("输入 JSON patch（写入新版本）", '{"params":{"score_threshold":0.55}}');
  if (raw === null) return;
  let patch;
  try { patch = JSON.parse(raw); } catch { return toast("patch 不是合法 JSON", "error"); }
  const reason = prompt("变更原因", "参数调整") || "";
  try {
    const data = await api(`/api/solutions/${encodeURIComponent(state.currentSolutionId)}`, {
      method: "PATCH",
      body: JSON.stringify({ patch, reason }),
    });
    toast(`已生成 v${data.version.version}`);
    await refreshProjectScoped();
    await selectSolution(state.currentSolutionId);
    await previewSolution();
  } catch (e) { toast(e.message, "error"); }
}

async function rollbackPrompt() {
  if (!state.currentSolutionId) return toast("请先选择方案", "error");
  const verStr = prompt("回滚到版本号", "1");
  if (verStr === null) return;
  const version = parseInt(verStr, 10);
  if (!version) return toast("版本号非法", "error");
  if (!window.confirm(`确认回滚到 v${version}？（会生成新版本）`)) return;
  try {
    const data = await api(`/api/solutions/${encodeURIComponent(state.currentSolutionId)}/rollback`, {
      method: "POST",
      body: JSON.stringify({ version, reason: "手动回滚" }),
    });
    toast(`已回滚并生成 v${data.version.version}`);
    await refreshProjectScoped();
    await selectSolution(state.currentSolutionId);
    await previewSolution();
  } catch (e) { toast(e.message, "error"); }
}

async function diffPrompt() {
  if (!state.currentSolutionId) return toast("请先选择方案", "error");
  const raw = prompt("输入要比较的版本：v1,v2", "1,2");
  if (raw === null) return;
  const parts = raw.split(/[,，\s]+/).map((x) => parseInt(x, 10)).filter((x) => x > 0);
  if (parts.length !== 2) return toast("请输入两个版本号，如 1,2", "error");
  try {
    const data = await api(`/api/solutions/${encodeURIComponent(state.currentSolutionId)}/diff?v1=${parts[0]}&v2=${parts[1]}`);
    $("previewView").textContent = JSON.stringify(data.changes, null, 2);
  } catch (e) { toast(e.message, "error"); }
}

async function exportSolution() {
  if (!state.currentSolutionId) return toast("请先选择方案", "error");
  try {
    const data = await api(`/api/solutions/${encodeURIComponent(state.currentSolutionId)}/export`, { method: "POST", body: JSON.stringify({}) });
    $("previewView").textContent = JSON.stringify(data, null, 2);
    toast("导出完成：" + data.package_dir);
    await refreshProjectScoped();
  } catch (e) { toast(e.message, "error"); }
}

async function openRun(runId) {
  try {
    const data = await api(`/api/runs/${encodeURIComponent(runId)}`);
    $("previewView").textContent = JSON.stringify(data.run, null, 2);
  } catch (e) { toast(e.message, "error"); }
}

function showConfirm(payload) {
  state.pendingConfirmId = payload.id;
  $("confirmDetail").textContent = `${payload.name}\n${payload.detail || ""}`;
  $("confirmArea").classList.remove("hidden");
}

async function resolveConfirm(approved) {
  if (!state.pendingConfirmId) return;
  const id = state.pendingConfirmId;
  state.pendingConfirmId = null;
  $("confirmArea").classList.add("hidden");
  try {
    await api("/api/confirm", { method: "POST", body: JSON.stringify({ id, approved }) });
  } catch (e) { toast(e.message, "error"); }
}

async function sendMessage() {
  if (state.chatRunning) return toast("当前对话尚未结束", "error");
  const input = $("chatInput");
  const message = input.value.trim();
  if (!message) return;
  input.value = "";
  renderMessage("user", message);
  const assistantBody = renderMessage("assistant", "…");
  const toolBodies = new Map();
  state.chatRunning = true;
  $("sendBtn").disabled = true;
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    });
    if (!res.ok || !res.body) throw new Error(await res.text());
    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buffer.indexOf("\n\n")) >= 0) {
        const block = buffer.slice(0, idx);
        buffer = buffer.slice(idx + 2);
        let event = "message";
        let dataText = "";
        for (const line of block.split("\n")) {
          if (line.startsWith("event:")) event = line.slice(6).trim();
          if (line.startsWith("data:")) dataText += line.slice(5).trim();
        }
        let payload = dataText;
        try { payload = JSON.parse(dataText); } catch {}
        if (event === "text") {
          const chunk = typeof payload === "string" ? payload : (payload.content || "");
          assistantBody.textContent = assistantBody.textContent === "…" ? chunk : assistantBody.textContent + chunk;
        } else if (event === "reason") {
          // 思考过程默认不打断主文本
        } else if (event === "tool_start") {
          const id = payload.id || payload.name;
          const body = renderMessage("tool", `▶ ${payload.name} ${payload.args || ""}`);
          toolBodies.set(id, body);
        } else if (event === "tool") {
          const id = payload.id || payload.name;
          const body = toolBodies.get(id) || renderMessage("tool", "");
          body.textContent = `◀ ${payload.name} [${payload.status}] ${payload.result || ""}`;
        } else if (event === "confirm") {
          showConfirm(payload);
        } else if (event === "error") {
          renderMessage("error", typeof payload === "string" ? payload : (payload.message || JSON.stringify(payload)));
        } else if (event === "done") {
          // 结束
        }
      }
    }
  } catch (e) {
    renderMessage("error", e.message);
  } finally {
    state.chatRunning = false;
    $("sendBtn").disabled = false;
    loadInfo();
  }
}

$("createProject").onclick = createProject;
$("sendBtn").onclick = sendMessage;
$("chatInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) sendMessage();
});
$("approveBtn").onclick = () => resolveConfirm(true);
$("rejectBtn").onclick = () => resolveConfirm(false);
$("refreshAll").onclick = refreshAll;
$("newSolutionBtn").onclick = createSolution;
$("previewBtn").onclick = previewSolution;
$("exportBtn").onclick = exportSolution;
$("applyPatchBtn").onclick = applyPatchPrompt;
$("rollbackBtn").onclick = rollbackPrompt;
$("diffBtn").onclick = diffPrompt;
$("saveMcp").onclick = async () => {
  try {
    await api("/api/mcp", {
      method: "POST",
      body: JSON.stringify({
        id: $("mcpId").value.trim(),
        name: $("mcpName").value.trim() || $("mcpId").value.trim(),
        url: $("mcpUrl").value.trim(),
        token_ref: $("mcpTokenRef").value.trim(),
      }),
    });
    toast("已保存 MCP 配置");
    await refreshProjectScoped();
  } catch (e) { toast(e.message, "error"); }
};
$("loadAudit").onclick = async () => {
  try { $("opsView").textContent = JSON.stringify(await api("/api/audit?days=7&limit=50"), null, 2); }
  catch (e) { toast(e.message, "error"); }
};
$("loadUsage").onclick = async () => {
  try { $("opsView").textContent = JSON.stringify(await api("/api/usage?days=7"), null, 2); }
  catch (e) { toast(e.message, "error"); }
};

refreshAll();

const $ = (selector) => document.querySelector(selector);
let dashboardData = null;
let ownerFilter = "All owners";
let showAll = false;

function pct(value) {
  return `${Math.round((Number(value) || 0) * 100)}%`;
}

function setText(selector, value) {
  const node = $(selector);
  if (node) node.textContent = value;
}

function formatDate(iso) {
  const date = new Date(`${iso}T12:00:00`);
  return new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric" }).format(date);
}

function setStatus(mode, label) {
  const node = $("#data-status");
  node.classList.toggle("error", mode === "error");
  node.querySelector("span:last-child").textContent = label;
}

function renderNotice(data) {
  const notice = $("#notice");
  if (data.sourceMode === "demo") {
    notice.hidden = false;
    notice.textContent = "Showing sample data. Add Slack and Google Sheets credentials in the dashboard .env file to load your workspace updates.";
  } else if (data.warnings?.length) {
    notice.hidden = false;
    notice.textContent = data.warnings.join(" ");
  } else {
    notice.hidden = true;
    notice.textContent = "";
  }
}

function renderKpis(data) {
  const k = data.kpis;
  setText("#kpi-completion", pct(k.completion));
  setText("#kpi-on-track", String(k.onTrack));
  setText("#projects-total", `of ${k.projects} projects`);
  setText("#kpi-at-risk", String(k.atRisk));
  setText("#kpi-blockers", String(k.blockers));
  setText("#blocker-source", data.sourceMode === "demo" ? "sample notes" : data.notes.length ? "from Slack" : "this week");
  setText("#metric-count", `${k.metricCount} metrics`);
  $("#completion-track").style.width = pct(k.completion);
  setText("#week-label", `${formatDate(data.reportingWindow.start)} – ${formatDate(data.reportingWindow.end)}`);
  setText("#focus-percent", pct(k.completion));
  setText("#focus-ontrack", String(k.onTrack));
  setText("#focus-risk", String(k.riskProjects || 0));
  setText("#focus-blocked", String(k.blockedProjects || 0));
  const ratio = Math.max(0, Math.min(1, k.completion));
  const atRiskCount = k.riskProjects || 0;
  const blockedCount = k.blockedProjects || 0;
  const onTrackCount = k.onTrack || 0;
  const total = Math.max(k.projects, 1);
  const green = (onTrackCount / total) * 100;
  const amber = (atRiskCount / total) * 100;
  const red = (blockedCount / total) * 100;
  $("#focus-ring").style.background = `conic-gradient(#32ad82 0% ${green}%, #efb657 ${green}% ${green + amber}%, #e5747b ${green + amber}% ${green + amber + red}%, #eff0f4 ${green + amber + red}% 100%)`;
  setText("#focus-summary", k.blockers ? `${k.blockers} blocker${k.blockers === 1 ? "" : "s"} surfaced in this week’s updates.` : "No blockers surfaced in this week’s updates.");
}

function renderChart(history) {
  const svg = $("#trend-chart");
  const labels = $("#chart-x-labels");
  svg.innerHTML = "";
  labels.innerHTML = "";
  const points = history.slice(-8);
  const w = 760;
  const h = 208;
  const padX = 12;
  const padY = 10;
  for (let i = 0; i <= 4; i += 1) {
    const y = padY + ((h - padY * 2) * i) / 4;
    svg.insertAdjacentHTML("beforeend", `<line class="chart-grid-line" x1="0" x2="${w}" y1="${y}" y2="${y}" />`);
  }
  if (!points.length) {
    svg.insertAdjacentHTML("beforeend", `<text x="${w / 2}" y="${h / 2}" text-anchor="middle" class="chart-tooltip">Add dated metric rows to see weekly history</text>`);
    return;
  }
  const xFor = (i) => points.length === 1 ? w / 2 : padX + (i * (w - padX * 2)) / (points.length - 1);
  const yFor = (value) => h - padY - Math.max(0, Math.min(1, value)) * (h - padY * 2);
  const coords = points.map((point, i) => [xFor(i), yFor(point.completion)]);
  const line = coords.map(([x, y], i) => `${i ? "L" : "M"}${x},${y}`).join(" ");
  const area = `${line} L${coords.at(-1)[0]},${h - padY} L${coords[0][0]},${h - padY} Z`;
  svg.insertAdjacentHTML("beforeend", `<defs><linearGradient id="chartFill" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stop-color="#8270ea" stop-opacity=".18"/><stop offset="100%" stop-color="#8270ea" stop-opacity="0"/></linearGradient></defs><path class="chart-area" d="${area}"/><path class="chart-line" d="${line}"/>`);
  coords.forEach(([x, y], i) => {
    const point = points[i];
    svg.insertAdjacentHTML("beforeend", `<circle class="chart-point ${i === coords.length - 1 ? "current" : ""}" cx="${x}" cy="${y}" r="4"><title>${point.week}: ${pct(point.completion)}</title></circle>`);
  });
  points.forEach((point) => labels.insertAdjacentHTML("beforeend", `<span>${point.label || formatDate(point.week)}</span>`));
  if (points.length > 1) {
    const change = points.at(-1).completion - points[0].completion;
    setText("#trend-insight", `${change >= 0 ? "Up" : "Down"} ${Math.abs(Math.round(change * 100))} points since ${formatDate(points[0].week)}.`);
  } else {
    setText("#trend-insight", "Add dated metric rows to see week-over-week movement.");
  }
}

function statusLabel(status) {
  return ({ on_track: "On track", at_risk: "At risk", blocked: "Blocked", complete: "Complete" })[status] || "At risk";
}

function visibleMetrics() {
  let rows = dashboardData?.metrics || [];
  const query = $("#project-search").value.trim().toLowerCase();
  if (ownerFilter !== "All owners") rows = rows.filter((row) => row.owner === ownerFilter);
  if (query) rows = rows.filter((row) => `${row.project} ${row.owner} ${row.metric}`.toLowerCase().includes(query));
  return showAll ? rows : rows.slice(0, 5);
}

function renderProjects() {
  const rows = visibleMetrics();
  const tbody = $("#project-rows");
  tbody.innerHTML = rows.map((row) => {
    const progress = Math.max(0, Math.min(1, Number(row.completion) || 0));
    return `<tr><td class="project-name">${escapeHtml(row.project)}<div class="metric-subtitle">${escapeHtml(row.metric)}</div></td><td class="owner-cell">${escapeHtml(row.owner)}</td><td class="progress-cell"><div class="progress-line-row"><span class="progress-line"><i style="width:${Math.round(progress * 100)}%"></i></span><span class="progress-number">${pct(progress)}</span></div></td><td><span class="status-pill status-${row.status}">${statusLabel(row.status)}</span></td><td class="row-more">···</td></tr>`;
  }).join("");
  $("#projects-empty").hidden = rows.length > 0;
  if (!rows.length) {
    $("#projects-empty").textContent = dashboardData.metrics.length
      ? "No projects match the current filters."
      : "No current week metrics found. Add rows in the configured sheet.";
  }
  setText("#project-row-count", rows.length ? `Showing ${rows.length} of ${dashboardData.metrics.length} metrics` : "No metrics to show");
  setText("#show-all-button", showAll ? "Show fewer" : "Show all projects →");
  $("#show-all-button").querySelector("span")?.remove();
}

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (character) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[character]);
}

function relativeTime(iso) {
  const minutes = Math.max(0, Math.floor((Date.now() - new Date(iso).getTime()) / 60000));
  if (minutes < 2) return "Just now";
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours}h ago`;
  return `${Math.floor(hours / 24)}d ago`;
}

function renderNotes(notes, data) {
  const list = $("#notes-list");
  list.innerHTML = notes.slice(0, 4).map((note) => {
    const icon = note.kind === "blocker" ? "!" : note.kind === "highlight" ? "↗" : "✳";
    const channel = note.channel.startsWith("#") ? note.channel : `#${note.channel}`;
    return `<div class="note-item"><span class="note-icon ${note.kind}">${icon}</span><div class="note-content"><div class="note-meta"><span class="note-channel">${escapeHtml(channel)}</span><span class="note-time">${relativeTime(note.timestamp)}</span></div><div class="note-text">${escapeHtml(note.text)}</div></div></div>`;
  }).join("");
  $("#notes-empty").hidden = notes.length > 0;
  list.hidden = notes.length === 0;
  const slackAttention = data.warnings?.some((warning) => warning.toLowerCase().includes("slack"));
  setText("#notes-empty-title", slackAttention ? "Slack needs setup" : "All clear for now");
  setText("#notes-empty-subtitle", slackAttention ? "Add a bot token and channel IDs to load team notes." : "Team notes from this week will show here.");
  $("#notes-source-indicator").classList.toggle("attention", Boolean(slackAttention));
}

function renderOwners(metrics) {
  const owners = [...new Set(metrics.map((row) => row.owner))].sort();
  const select = $("#owner-filter");
  select.innerHTML = ["All owners", ...owners].map((owner) => `<option>${escapeHtml(owner)}</option>`).join("");
  select.value = owners.includes(ownerFilter) ? ownerFilter : "All owners";
  ownerFilter = select.value;
  select.onchange = () => { ownerFilter = select.value; renderProjects(); };
}

function render(data) {
  dashboardData = data;
  renderNotice(data);
  renderKpis(data);
  renderChart(data.history || []);
  renderOwners(data.metrics || []);
  renderProjects();
  renderNotes(data.notes || [], data);
  setText("#notes-source-label", data.sourceMode === "demo" ? "Sample team notes" : data.warnings?.some((warning) => warning.toLowerCase().includes("slack")) ? "Slack source needs attention" : "Synced from configured Slack channels");
  const refreshed = new Date(data.refreshedAt);
  setText("#refreshed-at", `Updated ${new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" }).format(refreshed)}`);
  if (data.sourceMode === "demo") setStatus("demo", "Sample data");
  else if (data.warnings?.length) setStatus("error", "Some sources need attention");
  else setStatus("ready", "Sources synced");
}

async function refresh() {
  const button = $("#refresh-button");
  button.classList.add("loading");
  button.disabled = true;
  setStatus("loading", "Syncing sources");
  try {
    const response = await fetch("/api/refresh", { method: "POST", cache: "no-store" });
    if (!response.ok) throw new Error("Could not load weekly progress.");
    render(await response.json());
  } catch (error) {
    setStatus("error", "Sync unavailable");
    const notice = $("#notice");
    notice.hidden = false;
    notice.textContent = error.message || "Could not load weekly progress.";
  } finally {
    button.classList.remove("loading");
    button.disabled = false;
  }
}

$("#refresh-button").addEventListener("click", refresh);
$("#project-search").addEventListener("input", renderProjects);
$("#show-all-button").addEventListener("click", () => { showAll = !showAll; renderProjects(); });
refresh();

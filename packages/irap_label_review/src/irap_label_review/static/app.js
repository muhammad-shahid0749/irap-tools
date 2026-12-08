"use strict";

// State ///////////////////////////////////////////////////////////////////////////////////////////
const state = {
  info: null,
  sessions: [],
  session: null,
  segments: [],        // of the current session
  segment: null,       // detail of the current segment
  choices: {},         // segment_id -> {attribute: code|null}, the unsaved selections
  segmentCache: {},    // segment_id -> detail
  potreeReady: false,
};

const $ = (id) => document.getElementById(id);
const api = async (path, options = {}) => {
  const response = await fetch(path, options);
  if (!response.ok) throw new Error(`${response.status} ${await response.text()}`);
  return response.json();
};
const post = (path, body, method = "POST") =>
  api(path, {method, headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});

// Startup /////////////////////////////////////////////////////////////////////////////////////////
async function start() {
  state.info = await api("/api/info");
  $("title").textContent = `iRAP label review – ${state.info.name || ""}`;
  $("reviewer").textContent = `reviewer: ${state.info.reviewer}`;
  // Views are stored mirrored for the right-hand-traffic teacher; show them as driven.
  document.body.classList.toggle("unmirror", Boolean(state.info.mirrored_views));
  state.sessions = await api("/api/sessions");
  const select = $("session-select");
  for (const s of state.sessions) {
    const option = document.createElement("option");
    option.value = s.name;
    option.textContent = `${s.edge_id} ${s.direction} (${s.num_segments})`;
    select.appendChild(option);
  }
  select.onchange = () => openSession(select.value, 0);
  for (const d of state.info.distances) {
    const option = document.createElement("option");
    option.value = d.name;
    option.textContent = d.name;
    option.title = d.description;
    $("distance-select").appendChild(option);
  }
  setupPotree();
  bindControls();
  const [session, index] = decodeURIComponent(location.hash.slice(1)).split("|");
  const known = state.sessions.find((s) => s.name === session);
  await openSession(known ? session : state.sessions[0].name, Number(index) || 0);
}

async function openSession(name, index) {
  state.session = name;
  $("session-select").value = name;
  state.segments = await api(`/api/sessions/${encodeURIComponent(name)}`);
  renderStrip();
  await openSegment(state.segments[Math.min(index, state.segments.length - 1)].segment_id);
}

async function getSegment(sid, refresh = false) {
  if (refresh || !state.segmentCache[sid]) state.segmentCache[sid] = await api(`/api/segments/${encodeURIComponent(sid)}`);
  return state.segmentCache[sid];
}

async function openSegment(sid) {
  state.segment = await getSegment(sid, true);
  const seg = state.segment;
  location.hash = encodeURIComponent(`${seg.session}|${seg.index}`);
  $("segment-position").textContent = `segment ${seg.index + 1} / ${seg.num_segments}`;
  const where = seg.lat != null ? ` · ${seg.lat.toFixed(6)}, ${seg.lon.toFixed(6)}` : "";
  $("segment-location").textContent = `chainage ${seg.chainage_km.toFixed(3)} km${where}`;
  renderView();
  renderContext();
  renderLabels();
  renderDistances();
  renderStrip();
  $("save-status").textContent = "";
  if (state.potreeReady && seg.cloud) loadCloud(seg.cloud);
  else $("lidar-status").textContent = seg.cloud ? "" : "No point cloud yet: press “Load point cloud”.";
}

// Rendering ///////////////////////////////////////////////////////////////////////////////////////
function renderStrip() {
  const strip = $("segment-strip");
  strip.innerHTML = "";
  for (const s of state.segments) {
    const item = document.createElement("button");
    item.className = "strip-item" + (state.segment && s.segment_id === state.segment.segment_id ? " current" : "");
    item.innerHTML = `${s.has_view ? `<img loading="lazy" src="/data/${s.view}" alt="">` : "<img alt=''>"}
      <div class="caption"><span>#${s.index + 1}</span><span>
      <span class="dot ${s.num_verified_labels ? "labels" : ""}" title="${s.num_verified_labels} verified labels"></span>
      <span class="dot ${s.num_verified_distances ? "distances" : ""}" title="${s.num_verified_distances} distances"></span>
      </span></div>`;
    item.onclick = () => openSegment(s.segment_id);
    strip.appendChild(item);
    if (item.classList.contains("current")) item.scrollIntoView({block: "nearest"});
  }
  const done = state.segments.filter((s) => s.num_verified_labels).length;
  $("session-progress").textContent = `${done}/${state.segments.length} segments with verified labels`;
}

function renderView() {
  const seg = state.segment;
  const entry = state.segments.find((s) => s.segment_id === seg.segment_id);
  $("main-view").classList.toggle("hidden", !entry.has_view);
  $("no-view").classList.toggle("hidden", entry.has_view);
  if (entry.has_view) $("main-view").src = `/data/${seg.view}`;
}

function renderContext() {
  const strip = $("context-strip");
  strip.innerHTML = "";
  const k = state.segment.index;
  const first = Math.max(0, k - 2);
  state.segment.context_views.forEach((view, i) => {
    const s = state.segments[first + i];
    const button = document.createElement("button");
    button.className = first + i === k ? "current" : "";
    button.title = `segment ${first + i + 1}`;
    button.innerHTML = s.has_view ? `<img src="/data/${view}" alt="">` : "";
    button.onclick = () => openSegment(s.segment_id);
    strip.appendChild(button);
  });
}

function valueName(attribute, code) {
  if (code == null) return "";
  const value = state.info.attribute_values[attribute].find((v) => v.code === code);
  return value ? value.name : `code ${code}`;
}

function currentChoices() {
  const sid = state.segment.segment_id;
  if (!state.choices[sid]) {
    state.choices[sid] = {};
    for (const a of state.info.attributes) state.choices[sid][a] = state.segment.labels[a].verified;
  }
  return state.choices[sid];
}

function renderLabels() {
  const body = document.querySelector("#label-table tbody");
  body.innerHTML = "";
  const choices = currentChoices();
  const filter = $("attribute-filter").value.toLowerCase();
  for (const attribute of state.info.attributes) {
    if (filter && !attribute.toLowerCase().includes(filter)) continue;
    const label = state.segment.labels[attribute];
    const row = document.createElement("tr");
    const proposal = label.proposal;
    const sources = Object.entries(label.sources).map(([name, [code, conf]]) => {
      const conflict = proposal && code !== proposal.code ? " conflict" : "";
      return `<span class="tag${conflict}" title="${name}: ${valueName(attribute, code)} (${Math.round(conf * 100)}%)">${name}: ${valueName(attribute, code)}</span>`;
    }).join("");
    const proposalText = proposal
      ? `${valueName(attribute, proposal.code)} <span class="conf">${proposal.source || ""} ${proposal.confidence != null ? Math.round(proposal.confidence * 100) + "%" : ""}</span>`
      : `<span class="muted">–</span>`;
    const options = [`<option value="">–</option>`].concat(state.info.attribute_values[attribute].map(
      (v) => `<option value="${v.code}">${v.name}</option>`)).join("");
    row.innerHTML = `<td class="attr">${attribute}</td><td class="proposal">${proposalText}<div>${sources}</div></td>
      <td><select data-attribute="${attribute}">${options}</select></td>`;
    const select = row.querySelector("select");
    select.value = choices[attribute] == null ? "" : String(choices[attribute]);
    const update = () => {
      const code = choices[attribute];
      row.classList.toggle("verified", label.verified != null && code === label.verified);
      row.classList.toggle("edited", code !== label.verified);
      row.classList.toggle("differs", proposal != null && code != null && code !== proposal.code);
    };
    select.onchange = () => {
      choices[attribute] = select.value === "" ? null : Number(select.value);
      update();
    };
    update();
    body.appendChild(row);
  }
}

function renderDistances() {
  const body = document.querySelector("#distance-table tbody");
  body.innerHTML = "";
  const seg = state.segment;
  const proposals = Object.fromEntries(seg.distance_proposals.map((p) => [p.name, p]));
  for (const d of state.info.distances) {
    const verified = seg.verified_distances[d.name];
    const auto = proposals[d.name];
    const row = document.createElement("tr");
    row.className = $("distance-select").value === d.name ? "selected" : "";
    row.title = d.description;
    row.innerHTML = `<td>${d.name.replace(/_m$/, "")}</td><td>${auto ? auto.value_m.toFixed(2) : "–"}</td>
      <td>${verified ? verified.value_m.toFixed(2) : "–"}</td>
      <td>${verified ? `<button data-delete="${d.name}" title="Delete">×</button>` : ""}</td>`;
    row.onclick = (event) => {
      if (event.target.dataset.delete) return;
      $("distance-select").value = d.name;
      renderDistances();
    };
    const del = row.querySelector("button");
    if (del) del.onclick = () => deleteDistance(d.name);
    body.appendChild(row);
  }
}

// Labels //////////////////////////////////////////////////////////////////////////////////////////
function acceptAll() {
  const choices = currentChoices();
  for (const a of state.info.attributes) {
    const p = state.segment.labels[a].proposal;
    if (p) choices[a] = p.code;
  }
  renderLabels();
}

async function copyPrevious() {
  if (!state.segment.previous_id) return;
  const previous = await getSegment(state.segment.previous_id, true);
  const choices = currentChoices();
  for (const a of state.info.attributes) {
    const code = previous.labels[a].verified;
    if (code != null) choices[a] = code;
  }
  renderLabels();
}

function clearAll() {
  const choices = currentChoices();
  for (const a of state.info.attributes) choices[a] = null;
  renderLabels();
}

async function save() {
  const seg = state.segment;
  const result = await post(`/api/segments/${encodeURIComponent(seg.segment_id)}/labels`, {codes: currentChoices()});
  for (const a of state.info.attributes) seg.labels[a].verified = result.verified[a] ?? null;
  const entry = state.segments.find((s) => s.segment_id === seg.segment_id);
  entry.num_verified_labels = Object.keys(result.verified).length;
  $("save-status").textContent = `Saved ${entry.num_verified_labels} verified labels.`;
  renderLabels();
  renderStrip();
}

async function saveAndNext() {
  await save();
  if (state.segment.next_id) {
    delete state.choices[state.segment.next_id];
    await openSegment(state.segment.next_id);
  }
}

// Potree //////////////////////////////////////////////////////////////////////////////////////////
function setupPotree() {
  const frame = $("potree-frame");
  if (!state.info.potree) {
    frame.srcdoc = `<p style="color:#ccc;font:13px sans-serif;padding:12px">Potree is not configured: start the server with
      <code>--potree-dir</code> (an extracted Potree 1.8.2 release) and <code>--mls-dir</code>.</p>`;
    return;
  }
  frame.src = "/static/potree_viewer.html";
  frame.onload = () => {
    const check = () => {
      if (frame.contentWindow.reviewApi) {
        state.potreeReady = true;
        if (state.segment && state.segment.cloud) loadCloud(state.segment.cloud);
      } else setTimeout(check, 200);
    };
    check();
  };
}

const potree = () => $("potree-frame").contentWindow.reviewApi;

function loadCloud(url) {
  if (!state.potreeReady) return;
  potree().loadCloud(url, state.segment.camera);
  $("lidar-status").textContent = "Point cloud loaded. Select a distance, then Measure (two clicks).";
}

async function buildCloud() {
  if (!state.info.clouds) {
    $("lidar-status").textContent = "Start the server with --mls-dir to build point clouds.";
    return;
  }
  $("lidar-status").textContent = "Building the point cloud of this segment…";
  const {url} = await post(`/api/segments/${encodeURIComponent(state.segment.segment_id)}/cloud`, {});
  state.segment.cloud = url;
  loadCloud(url);
}

function startMeasure() {
  if (!state.potreeReady) return;
  potree().startMeasure($("distance-select").value);
  $("lidar-status").textContent = "Click the two end points; drag them to adjust; then Save measurement.";
}

function useProposal() {
  const name = $("distance-select").value;
  const p = state.segment.distance_proposals.find((x) => x.name === name);
  if (!p || !state.potreeReady) {
    $("lidar-status").textContent = "No automatic measurement of this distance.";
    return;
  }
  potree().showMeasure(name, p.points);
  $("lidar-status").textContent = "Automatic measurement shown: drag its points if needed, then Save measurement.";
}

async function saveMeasure() {
  if (!state.potreeReady) return;
  const name = $("distance-select").value;
  const points = potree().getMeasurePoints(name);
  if (!points || points.length !== 2) {
    $("lidar-status").textContent = "The measurement needs exactly two points.";
    return;
  }
  const sid = state.segment.segment_id;
  const record = await post(`/api/segments/${encodeURIComponent(sid)}/distances/${name}`, {points});
  state.segment.verified_distances[name] = record;
  const entry = state.segments.find((s) => s.segment_id === sid);
  entry.num_verified_distances = Object.keys(state.segment.verified_distances).length;
  $("lidar-status").textContent = `Saved ${name}: ${record.value_m.toFixed(2)} m (3D ${record.length_3d_m.toFixed(2)} m).`;
  renderDistances();
  renderStrip();
}

async function deleteDistance(name) {
  const sid = state.segment.segment_id;
  await api(`/api/segments/${encodeURIComponent(sid)}/distances/${name}`, {method: "DELETE"});
  delete state.segment.verified_distances[name];
  renderDistances();
}

// Controls ////////////////////////////////////////////////////////////////////////////////////////
function bindControls() {
  $("accept-all").onclick = acceptAll;
  $("copy-previous").onclick = copyPrevious;
  $("clear-all").onclick = clearAll;
  $("save").onclick = save;
  $("save-next").onclick = saveAndNext;
  $("attribute-filter").oninput = renderLabels;
  $("load-cloud").onclick = buildCloud;
  $("start-measure").onclick = startMeasure;
  $("use-proposal").onclick = useProposal;
  $("save-measure").onclick = saveMeasure;
  $("distance-select").onchange = renderDistances;
  $("help-button").onclick = () => $("help").showModal();
  document.addEventListener("keydown", (event) => {
    const tag = event.target.tagName;
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
    if (event.key === "ArrowRight" && state.segment.next_id) openSegment(state.segment.next_id);
    else if (event.key === "ArrowLeft" && state.segment.previous_id) openSegment(state.segment.previous_id);
    else if (event.key === "Enter") saveAndNext();
    else if (event.key === "a" || event.key === "A") acceptAll();
    else if (event.key === "c" || event.key === "C") copyPrevious();
    else if (event.key === "m" || event.key === "M") startMeasure();
    else if (event.key === "?") $("help").showModal();
    else return;
    event.preventDefault();
  });
}

start().catch((error) => {
  document.body.insertAdjacentHTML("afterbegin", `<p style="color:#b00;padding:8px">${error}</p>`);
});

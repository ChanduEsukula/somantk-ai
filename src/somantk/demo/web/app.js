let samplesCache = [];
let currentReport = null;
let activeTab = "sample";

const $ = (id) => document.getElementById(id);

async function init() {
  try {
    const hResp = await fetch("/api/health");
    const h = await hResp.json();
    $("device-pill").textContent = `Compute: ${h.device}`;
    $("h264-pill").textContent = `H.264 Export: ${h.ffmpeg_available ? "Enabled (ffmpeg)" : "Fallback"}`;
  } catch (err) {
    $("device-pill").textContent = "Compute: Offline";
  }

  try {
    const sResp = await fetch("/api/samples");
    const data = await sResp.json();
    samplesCache = data.samples || [];
    const sel = $("sample-select");
    sel.innerHTML = "";
    if (samplesCache.length === 0) {
      sel.innerHTML = '<option value="">No local sample clips found</option>';
      $("sample-meta").textContent = "Upload a warehouse MP4 using the Upload tab.";
    } else {
      samplesCache.forEach((s) => {
        const opt = document.createElement("option");
        opt.value = s.id;
        opt.textContent = `${s.label} (${s.view_type}, ${s.size_mb} MiB)`;
        sel.appendChild(opt);
      });
      updateSampleMeta();
    }
  } catch (err) {
    $("sample-meta").textContent = "Failed to load samples.";
  }

  $("sample-select").addEventListener("change", updateSampleMeta);
  $("tab-sample").addEventListener("click", () => switchTab("sample"));
  $("tab-upload").addEventListener("click", () => switchTab("upload"));
  $("run-btn").addEventListener("click", runAnalysis);
  $("timeline-canvas").addEventListener("click", onTimelineClick);
  $("video-player").addEventListener("timeupdate", syncExplanationToVideo);
}

function switchTab(tab) {
  activeTab = tab;
  $("tab-sample").classList.toggle("active", tab === "sample");
  $("tab-upload").classList.toggle("active", tab === "upload");
  $("pane-sample").classList.toggle("hidden", tab !== "sample");
  $("pane-upload").classList.toggle("hidden", tab !== "upload");
}

function updateSampleMeta() {
  const s = samplesCache.find((item) => item.id === $("sample-select").value);
  if (!s) return;
  $("sample-meta").innerHTML =
    `<strong>View:</strong> ${s.view_type} &nbsp;|&nbsp; <strong>Size:</strong> ${s.size_mb} MiB<br/>` +
    `<strong>Camera Calibration:</strong> ${s.has_calibration ? "Matched camera_params.jsonl available (z=0)" : "Uncalibrated 2D only"}`;
}

async function runAnalysis() {
  const btn = $("run-btn");
  btn.disabled = true;
  $("run-status").textContent = "Running YOLO-World + ByteTrack + Constant-Velocity forecasting...";

  const form = new FormData();
  form.append("mode", $("mode-select").value);
  form.append("max_frames", $("max-frames").value || "300");

  if (activeTab === "sample") {
    const sid = $("sample-select").value;
    if (!sid) {
      $("run-status").textContent = "Please select a sample or switch to Upload MP4.";
      btn.disabled = false;
      return;
    }
    form.append("sample_id", sid);
  } else {
    const vf = $("video-file").files[0];
    if (!vf) {
      $("run-status").textContent = "Please choose an MP4 file to upload.";
      btn.disabled = false;
      return;
    }
    form.append("video", vf);
    const cf = $("cal-file").files[0];
    if (cf) form.append("calibration_file", cf);
  }

  try {
    const resp = await fetch("/api/analyze", { method: "POST", body: form });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.detail || `HTTP ${resp.status}`);
    }
    currentReport = data;
    renderReport(data);
    $("run-status").textContent = `Complete (${data.total_frames} frames @ ${data.effective_fps} FPS).`;
  } catch (err) {
    $("run-status").textContent = `Error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

function renderReport(r) {
  // KPI cards
  const riskEl = $("kpi-risk");
  riskEl.textContent = r.peak_heuristic_risk;
  riskEl.className = "kpi-value " + (
    r.peak_heuristic_risk === "HIGH" ? "badge-high" :
    r.peak_heuristic_risk === "MEDIUM" ? "badge-med" : "badge-low"
  );

  $("kpi-ttca").textContent = r.min_estimated_ttca_sec !== null ? `${r.min_estimated_ttca_sec.toFixed(2)} s` : "N/A";
  $("kpi-mode").textContent = r.calibration_mode === "calibrated_z0"
    ? `Calibrated z=0 (${r.min_calibrated_sep_m !== null ? r.min_calibrated_sep_m.toFixed(2) + "m min" : "m"})`
    : "Uncalibrated 2D (px-scale)";
  $("kpi-fps").textContent = `${r.mean_inference_ms} ms · ${r.effective_fps} FPS`;
  const missing = (r.data_quality_counts && r.data_quality_counts.MISSING_AGENTS) || 0;
  $("kpi-tracks").textContent = `${r.total_unique_tracks_created} tracks · ${missing} missing-agent frames`;

  // Video & Downloads
  const player = $("video-player");
  player.src = `${r.video_url}?t=${Date.now()}`;
  player.style.display = "block";
  $("video-placeholder").style.display = "none";

  const dlv = $("dl-video");
  dlv.href = r.video_url;
  dlv.classList.remove("disabled");
  const dlr = $("dl-report");
  dlr.href = r.report_url;
  dlr.classList.remove("disabled");

  drawTimeline(r.risk_timeline_sample || []);
  renderAlerts(r.alert_events || []);

  if (r.risk_timeline_sample && r.risk_timeline_sample.length > 0) {
    $("active-explanation").textContent = r.risk_timeline_sample[0].explanation || "Analysis loaded.";
  }
}

function drawTimeline(points) {
  const canvas = $("timeline-canvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#0d1320";
  ctx.fillRect(0, 0, w, h);

  if (!points.length) return;
  const maxT = Math.max(0.1, points[points.length - 1].time_sec);
  const padL = 36, padR = 16, padT = 18, padB = 26;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const riskY = { LOW: padT + plotH * 0.85, MEDIUM: padT + plotH * 0.48, HIGH: padT + plotH * 0.14 };
  const riskCol = { LOW: "#22c55e", MEDIUM: "#f59e0b", HIGH: "#ef4444" };

  // Horizontal tier guides
  ctx.strokeStyle = "#1f293d";
  ctx.lineWidth = 1;
  Object.entries(riskY).forEach(([lvl, y]) => {
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillStyle = "#7c8ea8"; ctx.font = "11px sans-serif";
    ctx.fillText(lvl[0], 12, y + 4);
  });

  // Colored risk bars
  const barW = Math.max(3, plotW / points.length);
  points.forEach((pt, idx) => {
    const x = padL + (pt.time_sec / maxT) * plotW;
    const y = riskY[pt.risk] ?? riskY.LOW;
    ctx.fillStyle = riskCol[pt.risk] || "#22c55e";
    ctx.fillRect(x, y, barW, padT + plotH - y);
  });

  // X-axis labels
  ctx.fillStyle = "#93a4be";
  ctx.font = "11px sans-serif";
  for (let i = 0; i <= 5; i++) {
    const t = (maxT * i) / 5;
    const x = padL + (t / maxT) * plotW;
    ctx.fillText(`${t.toFixed(1)}s`, x - 10, h - 7);
  }
}

function onTimelineClick(evt) {
  if (!currentReport || !currentReport.risk_timeline_sample.length) return;
  const rect = evt.target.getBoundingClientRect();
  const frac = Math.min(1, Math.max(0, (evt.clientX - rect.left) / rect.width));
  const pts = currentReport.risk_timeline_sample;
  const maxT = pts[pts.length - 1].time_sec;
  const targetT = frac * maxT;
  $("video-player").currentTime = targetT;
  syncExplanationToVideo();
}

function syncExplanationToVideo() {
  if (!currentReport || !currentReport.risk_timeline_sample.length) return;
  const t = $("video-player").currentTime;
  const pts = currentReport.risk_timeline_sample;
  let best = pts[0];
  let bestDiff = Math.abs(pts[0].time_sec - t);
  for (const p of pts) {
    const d = Math.abs(p.time_sec - t);
    if (d < bestDiff) { best = p; bestDiff = d; }
  }
  $("active-explanation").textContent = `[t=${best.time_sec.toFixed(2)}s | ${best.data_quality}] ${best.explanation}`;
}

function renderAlerts(events) {
  $("alert-count").textContent = `${events.length} state transitions`;
  const box = $("alerts-list");
  if (!events.length) {
    box.innerHTML = '<p class="muted">No MEDIUM or HIGH heuristic risk transitions recorded.</p>';
    return;
  }
  box.innerHTML = "";
  events.forEach((ev) => {
    const div = document.createElement("div");
    div.className = `alert-item ${ev.risk}`;
    div.innerHTML =
      `<div class="alert-meta">t = ${ev.time_sec.toFixed(2)}s (Frame ${ev.frame}) · ${ev.risk} · ${ev.data_quality}</div>` +
      `<div>${ev.explanation}</div>`;
    div.addEventListener("click", () => {
      $("video-player").currentTime = ev.time_sec;
      $("video-player").play();
    });
    box.appendChild(div);
  });
}

init();

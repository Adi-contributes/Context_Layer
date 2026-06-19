const API = "http://localhost:5050/api";
let timelineChart, failureChart, simChart;

// ── Tab Navigation ──
document.querySelectorAll(".tab").forEach(tab => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(p => p.classList.add("hidden"));
    tab.classList.add("active");
    document.getElementById("panel-" + tab.dataset.tab).classList.remove("hidden");
  });
});

// ── Chart.js Global Defaults ──
Chart.defaults.color = "#94a3b8";
Chart.defaults.borderColor = "rgba(255,255,255,0.06)";
Chart.defaults.font.family = "'Inter', sans-serif";

// ── Utility ──
function stressColor(v) {
  if (v >= 0.8) return "#ef4444";
  if (v >= 0.5) return "#f97316";
  if (v >= 0.3) return "#f59e0b";
  return "#10b981";
}

function badgeClass(type) {
  if (!type) return "";
  if (type.includes("DDoS")) return "badge-ddos";
  if (type.includes("Surge") || type.includes("Organic")) return "badge-surge";
  if (type.includes("Memory")) return "badge-memory";
  if (type.includes("DB")) return "badge-db";
  return "";
}

function friendlyType(t) {
  const m = { Organic_Surge_Crash: "Organic Surge", DDoS_Attack: "DDoS Attack", Memory_Leak_OOM: "Memory Leak (OOM)", DB_Lockup: "DB Lockup" };
  return m[t] || t;
}

// ── LOAD OVERVIEW ──
async function loadOverview() {
  const data = await fetch(API + "/overview").then(r => r.json());
  document.getElementById("dateRange").textContent = data.date_range.start.slice(0, 10) + " → " + data.date_range.end.slice(0, 10);
  document.getElementById("systemStatus").textContent = "Calibrated";
  document.getElementById("systemStatus").className = "status-chip status-healthy";

  document.getElementById("statsRow").innerHTML = `
    <div class="stat-card"><span class="stat-label">Total Telemetry</span><span class="stat-value">${data.total_minutes.toLocaleString()}</span><span class="stat-detail">minutes ingested</span></div>
    <div class="stat-card"><span class="stat-label">Monitoring Window</span><span class="stat-value">7</span><span class="stat-detail">days of data</span></div>
    <div class="stat-card"><span class="stat-label">Failure Events</span><span class="stat-value" style="color:var(--red)">${data.total_failures}</span><span class="stat-detail">injected scenarios</span></div>
    <div class="stat-card"><span class="stat-label">Failure Types</span><span class="stat-value">${data.failure_types.length}</span><span class="stat-detail">${data.failure_types.map(friendlyType).join(", ")}</span></div>`;

  let logHtml = "";
  for (const f of data.failure_events) {
    const peak = f.type.includes("DDoS") ? `Network: ${f.network.toExponential(1)}` :
                 f.type.includes("Memory") ? `Memory: ${f.memory}%` :
                 f.type.includes("DB") ? `DB Resp: ${f.db_resp}ms` : `CPU: ${f.cpu} cores`;
    logHtml += `<div class="failure-log-item">
      <span class="failure-badge ${badgeClass(f.type)}">${friendlyType(f.type)}</span>
      <span class="failure-ts">${f.timestamp}</span>
      <span class="failure-metric">${peak}</span>
      <span class="failure-metric">Error Rate: ${(f.error_rate * 100).toFixed(1)}%</span>
    </div>`;
  }
  document.getElementById("failureLog").innerHTML = logHtml;

  // Build failure selector buttons for the Failures tab
  let selHtml = "";
  const emojis = { Organic_Surge_Crash: "📈", DDoS_Attack: "🛡️", Memory_Leak_OOM: "💾", DB_Lockup: "🗄️" };
  for (const f of data.failure_events) {
    selHtml += `<button class="failure-select-btn" onclick="loadFailure('${f.type}', this)">
      <span class="emoji">${emojis[f.type] || "⚠️"}</span>
      <span class="name">${friendlyType(f.type)}</span>
      <span class="time">${f.timestamp.slice(5, 16)}</span>
    </button>`;
  }
  document.getElementById("failureSelector").innerHTML = selHtml;
}

// ── LOAD TIMELINE ──
async function loadTimeline() {
  const data = await fetch(API + "/timeline").then(r => r.json());
  const labels = data.map(d => d.timestamp.slice(5, 16));
  const ctx = document.getElementById("timelineChart").getContext("2d");
  if (timelineChart) timelineChart.destroy();

  // Mark outage points
  const outageIndices = data.map((d, i) => d.outage === 1 ? i : null).filter(v => v !== null);

  timelineChart = new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [
        { label: "CPU (cores)", data: data.map(d => d.cpu), borderColor: "#3b82f6", borderWidth: 1.5, pointRadius: 0, tension: 0.3 },
        { label: "Memory (%)", data: data.map(d => d.memory), borderColor: "#10b981", borderWidth: 1.5, pointRadius: 0, tension: 0.3 },
        { label: "Error Rate", data: data.map(d => d.error_rate * 100), borderColor: "#ef4444", borderWidth: 1.5, pointRadius: 0, tension: 0.3 },
        { label: "DB Resp (ms)", data: data.map(d => Math.min(d.db_resp, 100)), borderColor: "#a855f7", borderWidth: 1.5, pointRadius: 0, tension: 0.3 },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { position: "top", labels: { usePointStyle: true, pointStyle: "circle", padding: 16, font: { size: 11 } } },
        annotation: outageIndices.length ? undefined : undefined,
      },
      scales: {
        x: { ticks: { maxTicksLimit: 14, font: { size: 10 } }, grid: { display: false } },
        y: { ticks: { font: { size: 10 } } },
      },
    },
  });
}

// ── LOAD FAILURE DETAIL ──
async function loadFailure(type, btn) {
  document.querySelectorAll(".failure-select-btn").forEach(b => b.classList.remove("selected"));
  if (btn) btn.classList.add("selected");

  const data = await fetch(API + "/failure/" + type).then(r => r.json());
  document.getElementById("failureTitle").textContent = friendlyType(type) + " — Minute-by-Minute Ramp";

  const tl = data.timeline;
  const labels = tl.map(d => d.timestamp.slice(11, 16));
  const ctx = document.getElementById("failureChart").getContext("2d");
  if (failureChart) failureChart.destroy();

  // Pick the two most relevant metrics per failure type
  let datasets = [
    { label: "CPU (cores)", data: tl.map(d => d.cpu), borderColor: "#3b82f6", borderWidth: 2, pointRadius: 0, tension: 0.3, fill: false },
    { label: "Memory (%)", data: tl.map(d => d.memory), borderColor: "#10b981", borderWidth: 2, pointRadius: 0, tension: 0.3, fill: false },
    { label: "Error Rate (%)", data: tl.map(d => d.error_rate * 100), borderColor: "#ef4444", borderWidth: 2, pointRadius: 0, tension: 0.3, fill: false },
  ];
  if (type === "DB_Lockup") {
    datasets.push({ label: "DB Resp Time (s)", data: tl.map(d => d.db_resp / 1000), borderColor: "#a855f7", borderWidth: 2, pointRadius: 0, tension: 0.3, yAxisID: "y1" });
  }
  if (type === "DDoS_Attack") {
    datasets.push({ label: "Network (log10 B/s)", data: tl.map(d => d.network > 0 ? Math.log10(d.network) : 0), borderColor: "#f59e0b", borderWidth: 2, pointRadius: 0, tension: 0.3, yAxisID: "y1" });
  }

  const crashIdx = tl.findIndex(d => d.outage === 1);
  const pointBg = tl.map((d, i) => i === crashIdx ? "#ef4444" : "transparent");
  const pointR = tl.map((d, i) => i === crashIdx ? 8 : 0);
  datasets[0].pointBackgroundColor = pointBg;
  datasets[0].pointRadius = pointR;

  failureChart = new Chart(ctx, {
    type: "line",
    data: { labels, datasets },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: { legend: { position: "top", labels: { usePointStyle: true, pointStyle: "circle", padding: 16, font: { size: 11 } } } },
      scales: {
        x: { ticks: { maxTicksLimit: 15, font: { size: 10 } }, grid: { display: false } },
        y: { ticks: { font: { size: 10 } }, position: "left" },
        ...(type === "DB_Lockup" || type === "DDoS_Attack" ? { y1: { position: "right", grid: { drawOnChartArea: false }, ticks: { font: { size: 10 } } } } : {}),
      },
    },
  });

  // Narrative
  const narratives = {
    Organic_Surge_Crash: `<div class="narrative-title">📈 Organic Traffic Surge → CPU Saturation</div><p class="narrative-text">Starting at <span class="metric-highlight">12:59</span>, CPU utilization began climbing past <span class="metric-highlight">5+ cores</span> as organic traffic increased. Over 60 minutes, CPU peaked at <span class="metric-highlight">11.8 cores</span> while error rates escalated to <span class="metric-highlight">5%</span>. The Twin traces this to a purely CPU-bound failure — memory and DB remained healthy throughout.</p>`,
    DDoS_Attack: `<div class="narrative-title">🛡️ DDoS Attack → Network Bandwidth Explosion</div><p class="narrative-text">This was a sudden, catastrophic event. At <span class="metric-highlight">14:01</span>, network RX exploded from <span class="metric-highlight">0 → 100 GB/s</span> in a single minute while CPU spiked to <span class="metric-highlight">10.9 cores</span> and error rate hit <span class="metric-highlight">80%</span>. The Network Bandwidth Acceleration feature (second derivative) would flag this as malicious due to the instantaneous spike with zero ramp-up.</p>`,
    Memory_Leak_OOM: `<div class="narrative-title">💾 Memory Leak → OOM Kill</div><p class="narrative-text">A classic slow-burn failure. Memory climbed steadily from <span class="metric-highlight">87%</span> to <span class="metric-highlight">100%</span> over 60 minutes. CPU tracked upward due to GC pressure. The gradual, linear ramp is the hallmark of a memory leak — the Twin's feedback loops between Memory → GC Pause → CPU captured this cascading effect.</p>`,
    DB_Lockup: `<div class="narrative-title">🗄️ Database Lockup → Connection Pool Starvation</div><p class="narrative-text">Database response time escalated linearly from <span class="metric-highlight">3,305ms → 4,972ms</span> over 60 minutes while error rate climbed from <span class="metric-highlight">26% → 40%</span>. CPU and memory remained stable — this was purely a database-layer failure propagating through the Connection Pool → Error Count path in the causal graph.</p>`,
  };
  document.getElementById("failureNarrative").innerHTML = narratives[type] || "";
}

// ── PRESETS ──
function loadPreset(name) {
  const presets = {
    healthy: { cpu: 0.5, mem: 20, net: 100, accel: 0, db: 0.1, err: 0.001 },
    ddos: { cpu: 8, mem: 40, net: 80000000, accel: 5000, db: 0.5, err: 0.6 },
    memleak: { cpu: 5, mem: 95, net: 500, accel: 0, db: 0.3, err: 0.1 },
    dblock: { cpu: 1.5, mem: 16, net: 0, accel: 0, db: 4500, err: 0.35 },
  };
  const p = presets[name];
  document.getElementById("inp-cpu").value = p.cpu;
  document.getElementById("inp-mem").value = p.mem;
  document.getElementById("inp-net").value = p.net;
  document.getElementById("inp-accel").value = p.accel;
  document.getElementById("inp-db").value = p.db;
  document.getElementById("inp-err").value = p.err;
}

// ── RUN PREDICTION ──
async function runPrediction() {
  const body = {
    cpu: parseFloat(document.getElementById("inp-cpu").value),
    memory: parseFloat(document.getElementById("inp-mem").value),
    network: parseFloat(document.getElementById("inp-net").value),
    net_accel: parseFloat(document.getElementById("inp-accel").value),
    db_resp: parseFloat(document.getElementById("inp-db").value),
    error_rate: parseFloat(document.getElementById("inp-err").value),
  };

  const res = await fetch(API + "/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).then(r => r.json());

  // Determine severity class
  let alertClass = "alert-healthy", alertText = "HEALTHY", alertDetail = "No failure predicted within 60 minutes.";
  if (res.will_fail) {
    if (res.minutes_to_failure <= 5) { alertClass = "alert-crash"; alertText = "CRASH IMMINENT"; }
    else if (res.minutes_to_failure <= 15) { alertClass = "alert-critical"; alertText = "CRITICAL"; }
    else { alertClass = "alert-warning"; alertText = "WARNING"; }
    alertDetail = `Failure predicted in ${res.minutes_to_failure} minute${res.minutes_to_failure !== 1 ? "s" : ""}. Crash probability: ${(res.crash_probability * 100).toFixed(1)}%`;
  }

  let html = `<h2>Prediction Result</h2>
    <div class="result-alert ${alertClass}">
      <div class="level">${res.alert_level || alertText}</div>
      <div class="detail">${alertDetail}</div>
    </div>`;

  if (res.root_cause_path && res.root_cause_path.length > 0) {
    html += `<h3 style="font-size:14px;margin-bottom:8px;color:var(--text-secondary)">Root Cause Chain</h3><div class="root-cause-chain">`;
    for (const [node, stress] of res.root_cause_path) {
      const c = stressColor(stress);
      html += `<div class="rc-step"><span class="rc-node">${node}</span><span class="rc-stress" style="background:${c}22;color:${c}">${(stress * 100).toFixed(0)}%</span></div>`;
    }
    html += `</div>`;
  }
  document.getElementById("predictResult").innerHTML = html;

  // Simulation Timeline Chart
  if (res.simulation_timeline && res.simulation_timeline.length > 0) {
    document.getElementById("simTimelineCard").style.display = "block";
    const simLabels = res.simulation_timeline.map(d => "+" + d[0] + "m");
    const simData = res.simulation_timeline.map(d => d[1]);
    const simColors = simData.map(v => stressColor(v));
    const ctx = document.getElementById("simChart").getContext("2d");
    if (simChart) simChart.destroy();
    simChart = new Chart(ctx, {
      type: "bar",
      data: {
        labels: simLabels,
        datasets: [{ label: "Crash Node Stress", data: simData, backgroundColor: simColors.map(c => c + "66"), borderColor: simColors, borderWidth: 1 }],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { ticks: { font: { size: 10 }, maxTicksLimit: 20 }, grid: { display: false } },
          y: { min: 0, max: 1.2, ticks: { font: { size: 10 }, callback: v => (v * 100).toFixed(0) + "%" } },
        },
      },
    });
  }

  // Node Stress Grid
  if (res.node_stresses) {
    document.getElementById("nodeStressCard").style.display = "block";
    const levels = [1, 2, 3, 4, 5, 6];
    const levelNames = { 1: "Root Triggers", 2: "Primary Vectors", 3: "Secondary Metrics", 4: "Hardware/Capacity", 5: "Log Signals", 6: "Terminal" };
    let gridHtml = "";
    for (const lv of levels) {
      const nodes = Object.entries(res.node_stresses).filter(([, v]) => v.level === lv);
      if (nodes.length === 0) continue;
      gridHtml += `<div style="grid-column:1/-1;font-size:11px;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.5px;margin-top:12px;margin-bottom:4px">Level ${lv}: ${levelNames[lv]}</div>`;
      for (const [name, info] of nodes) {
        const pct = Math.min(info.stress, 1) * 100;
        const c = stressColor(info.stress);
        gridHtml += `<div class="node-stress-item">
          <span class="ns-name">${name}</span>
          <div class="ns-bar"><div class="ns-fill" style="width:${pct}%;background:${c}"></div></div>
          <span class="ns-val" style="color:${c}">${(info.stress * 100).toFixed(0)}%</span>
        </div>`;
      }
    }
    document.getElementById("nodeStressGrid").innerHTML = gridHtml;
  }

  // Forecast Rendering
  if (res.forecasts) {
    let fHtml = `<h2>XGBoost Metric Forecasts</h2>`;
    const horizons = [20, 240, 1440];
    const hzNames = {20: "20 Minutes", 240: "4 Hours", 1440: "24 Hours"};
    
    for (const hz of horizons) {
      if (!res.forecasts[hz]) continue;
      fHtml += `<div style="margin-bottom: 12px; background: rgba(255,255,255,0.02); border: 1px solid var(--border); border-radius: var(--radius-sm); padding: 12px;">
        <h3 style="font-size:13px; color:var(--accent); margin-bottom: 8px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px;">+${hzNames[hz]}</h3>
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px;">`;
      
      const metrics = [
        {k: "cpu_cores_utilization", label: "CPU Cores"},
        {k: "memory_utilization", label: "Memory %"},
        {k: "net_rx_bytes_per_second", label: "Net RX (B/s)"},
        {k: "avg_db_resp_time", label: "DB Resp (ms)"},
        {k: "total_request", label: "Total Req"},
        {k: "error_rate", label: "Error Rate"}
      ];
      
      for (const m of metrics) {
        const val = res.forecasts[hz][m.k];
        let displayVal = "N/A";
        if (val !== undefined) {
           if (m.k === "error_rate") displayVal = (val * 100).toFixed(2) + "%";
           else if (m.k === "net_rx_bytes_per_second" && val > 1000) displayVal = (val / 1000).toFixed(1) + "k";
           else displayVal = val.toFixed(1);
        }
        fHtml += `<div style="font-size:12px; display:flex; justify-content:space-between; align-items: center; padding: 4px 0; border-bottom: 1px solid rgba(255,255,255,0.04);">
            <span style="color:var(--text-secondary);">${m.label}</span>
            <span style="font-family:'JetBrains Mono', monospace; font-weight: 500; color:var(--text-primary);">${displayVal}</span>
          </div>`;
      }
      fHtml += `</div></div>`;
    }
    document.getElementById("predictForecast").innerHTML = fHtml;
  }
}

// ── LOAD WEIGHTS ──
async function loadWeights() {
  const data = await fetch(API + "/weights").then(r => r.json());
  let html = `<div class="weight-row header"><span>Causal Edge</span><span>Seed</span><span>Calibrated</span><span>Drift</span></div>`;
  for (const w of data) {
    const driftClass = Math.abs(w.drift_pct) < 5 ? "drift-neutral" : w.drift_pct < 0 ? "drift-neg" : "drift-pos";
    html += `<div class="weight-row">
      <span class="weight-edge">${w.edge}${w.is_feedback ? ' <span style="font-size:10px;color:var(--text-muted)">(feedback)</span>' : ""}</span>
      <span class="weight-val">${w.seed_weight.toFixed(2)}</span>
      <span class="weight-val">${w.current_weight.toFixed(2)}</span>
      <span><span class="drift-chip ${driftClass}">${w.drift_pct > 0 ? "+" : ""}${w.drift_pct.toFixed(1)}%</span></span>
    </div>`;
  }
  document.getElementById("weightTable").innerHTML = html;
}

// ── INIT ──
(async function init() {
  try {
    await loadOverview();
    await loadTimeline();
    await loadWeights();
  } catch (e) {
    console.error("API Error:", e);
    document.getElementById("systemStatus").textContent = "API Offline";
    document.getElementById("systemStatus").className = "status-chip status-critical";
  }
})();

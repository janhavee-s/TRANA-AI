const h = htm.bind(React.createElement);
const { useState, useEffect, useRef } = React;

const TABS = [
  { id: "live", label: "Live Glove & Monitor" },
  { id: "calibration", label: "Calibration" },
  { id: "feedback", label: "Feedback Gate" },
  { id: "eval", label: "Evaluation (C0–C4)" },
];

const SCENARIOS = [
  { value: "fall_hard", label: "Hard Fall + Immobility (True Fall)" },
  { value: "fall_slow", label: "Slow Fall / Slump" },
  { value: "fall_recover", label: "Fall-Like Impact + Recovery" },
  { value: "hand_wave", label: "Glove Hand Wave (False-Alarm Test)" },
  { value: "walk", label: "Normal Walking" },
];

const CONFIG_MODES = [
  { value: "C0", label: "C0 · Threshold Only" },
  { value: "C1", label: "C1 · Classifier Only" },
  { value: "C3", label: "C3 · Verify (No Baseline)" },
  { value: "C4", label: "C4 · Full Trana AI" },
  { value: "C5", label: "C5 · Full + Feedback Gate" },
];

const STATES = ["MONITOR", "CANDIDATE", "VERIFY", "WARN", "CANCELLED", "ESCALATE"];

function fmtTime(iso) {
  if (!iso) return "—";
  try {
    return new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  } catch {
    return iso;
  }
}

function StateBadge({ state }) {
  const map = {
    active: ["badge-active", "Active"],
    acknowledged: ["badge-ack", "Acknowledged"],
    cancelled: ["badge-cancel", "Cancelled"],
  };
  const [cls, text] = map[state] || ["badge-cancel", state || "Unknown"];
  return h`<span class=${"badge " + cls}>${text}</span>`;
}

function LocationText({ ev }) {
  if (ev.location_status === "available" && ev.lat != null) {
    return h`<span>GPS OK (±${ev.location_accuracy_m ?? 10}m)</span>`;
  }
  if (ev.location_status === "stale") {
    return h`<span class="badge badge-warn">Stale (${ev.location_age_s ?? 420}s)</span>`;
  }
  return h`<span class="badge badge-cancel">Unavailable</span>`;
}

function GloveTwinSVG({ fsmState }) {
  const ledMap = {
    MONITOR: "#10b981",
    CANDIDATE: "#3b82f6",
    VERIFY: "#3b82f6",
    WARN: "#f59e0b",
    CANCELLED: "#94a3b8",
    ESCALATE: "#ef4444",
  };
  const ledColor = ledMap[fsmState] || "#10b981";
  const isWarn = fsmState === "WARN";
  const isAlert = fsmState === "ESCALATE";

  return h`
    <svg class="glove-svg" viewBox="0 0 220 245" aria-hidden="true">
      <rect x="6" y="6" width="208" height="233" rx="18" fill="#0f2342" />
      <path d="M72 158 L56 122 C52 113 64 106 70 116 L80 134 L80 62 C80 53 93 53 93 62 L93 110 L99 44 C99 35 113 35 113 44 L113 108 L121 48 C121 39 135 39 135 48 L135 112 L144 65 C144 56 157 58 157 67 L153 138 C153 156 141 168 135 173 L82 173 Z"
        fill="#1a3a66" stroke="#38bdf8" stroke-width="2" />
      <line x1="110" y1="128" x2="87" y2="70" stroke="#5eead4" stroke-width="1.5" stroke-opacity="0.7" />
      <line x1="110" y1="128" x2="106" y2="54" stroke="#5eead4" stroke-width="1.5" stroke-opacity="0.7" />
      <line x1="110" y1="128" x2="128" y2="58" stroke="#5eead4" stroke-width="1.5" stroke-opacity="0.7" />
      <line x1="110" y1="128" x2="149" y2="74" stroke="#5eead4" stroke-width="1.5" stroke-opacity="0.7" />
      <rect x="91" y="114" width="38" height="32" rx="7" fill="#0d8a8a" stroke="#e2e8f0" stroke-width="2" />
      <text x="110" y="134" text-anchor="middle" fill="#ffffff" font-size="11" font-weight="bold">IMU</text>
      <rect x="50" y="176" width="120" height="44" rx="11" fill="#10294e" stroke="#2dd4bf" stroke-width="2" />
      <rect x="85" y="187" width="50" height="22" rx="5" fill="#09152b" />
      <text x="110" y="201" text-anchor="middle" fill="#f8fafc" font-size="9" font-weight="bold">ESP32-S3</text>
      <circle cx="68" cy="198" r="10" fill=${isAlert ? "#ef4444" : "#c62828"} stroke="#fff" stroke-width="1.5" />
      <text x="68" y="201" text-anchor="middle" fill="#fff" font-size="6.8" font-weight="bold">SOS</text>
      <circle cx="152" cy="198" r="10" fill=${isWarn ? "#f59e0b" : "#d97706"} stroke="#fff" stroke-width="1.5" />
      <text x="152" y="202" text-anchor="middle" fill="#fff" font-size="10" font-weight="bold">✕</text>
      <circle cx="110" cy="181" r="4" fill=${ledColor} />
      ${(isWarn || isAlert) ? h`
        <g class="warn-vibrate" fill="none" stroke=${isAlert ? "#f87171" : "#fbbf24"} stroke-width="3" stroke-linecap="round">
          <path d="M170 105 Q182 122 170 140" />
          <path d="M181 97 Q197 122 181 148" />
        </g>
      ` : null}
    </svg>
  `;
}

function ImuWaveformChart({ windowData, shockThreshold }) {
  if (!windowData || !windowData.acc_mag) {
    return h`<p class="muted">Run a glove scenario to view the simulated 6-axis IMU waveform (||a|| and ||ω||).</p>`;
  }

  const acc = windowData.acc_mag;
  const gyro = windowData.gyro_mag;
  const w = 620;
  const hgt = 185;
  const padL = 42;
  const padR = 12;
  const plotW = w - padL - padR;

  const maxAcc = Math.max(4.2, ...acc);
  const maxGyro = Math.max(260, ...gyro);

  const accPoints = acc
    .map((val, idx) => `${(padL + (idx / (acc.length - 1)) * plotW).toFixed(1)},${(82 - (val / maxAcc) * 68).toFixed(1)}`)
    .join(" ");

  const gyroPoints = gyro
    .map((val, idx) => `${(padL + (idx / (gyro.length - 1)) * plotW).toFixed(1)},${(172 - (val / maxGyro) * 66).toFixed(1)}`)
    .join(" ");

  const shockY = 82 - (shockThreshold / maxAcc) * 68;
  const tiStartX = padL + (65 / 99) * plotW;

  return h`
    <svg class="wave-svg" viewBox=${`0 0 ${w} ${hgt}`} role="img" aria-label="6-axis glove IMU acceleration and gyroscope magnitude">
      <title>Acceleration and Gyroscope Magnitude</title>
      <rect x=${tiStartX} y="8" width=${padL + plotW - tiStartX} height="168" fill="#0d8a8a" fill-opacity="0.10" />
      <text x=${tiStartX + 4} y="20" font-size="9.5" fill="#065f5b" font-weight="bold">Inactivity Tᵢ</text>
      <line x1=${padL} y1="82" x2=${w - padR} y2="82" stroke="#cbd5e1" stroke-width="1" />
      <line x1=${padL} y1=${shockY} x2=${w - padR} y2=${shockY} stroke="#d97706" stroke-dasharray="5 4" stroke-width="1.5" />
      <text x="6" y=${Math.max(16, shockY + 4)} font-size="9.5" fill="#b45309" font-weight="bold">${shockThreshold}g</text>
      <text x="6" y="20" font-size="10" fill="#0f2342" font-weight="bold">||a||</text>
      <polyline fill="none" stroke="#0d8a8a" stroke-width="2.2" points=${accPoints} />
      <line x1=${padL} y1="172" x2=${w - padR} y2="172" stroke="#cbd5e1" stroke-width="1" />
      <text x="6" y="114" font-size="10" fill="#0f2342" font-weight="bold">||ω||</text>
      <polyline fill="none" stroke="#1e40af" stroke-width="2" points=${gyroPoints} />
    </svg>
  `;
}

function EvalComparisonChart({ rows }) {
  if (!rows || !rows.length) return null;
  const w = 620;
  const rowH = 54;
  const hgt = rows.length * rowH + 20;
  const maxFah = Math.max(15, ...rows.map((r) => r.simulated_fah));

  return h`
    <svg class="wave-svg" viewBox=${`0 0 ${w} ${hgt}`} role="img" aria-label="Comparison of F1-score and simulated false alarms per hour">
      <title>Synthetic benchmark: F1 Score vs Simulated False Alarms per Hour</title>
      ${rows.map((r, i) => {
        const y = 14 + i * rowH;
        const f1W = Math.max(4, r.f1 * 220);
        const fahW = Math.max(2, (r.simulated_fah / maxFah) * 220);
        return h`
          <g key=${r.config}>
            <text x="10" y=${y + 15} font-size="12" font-weight="bold" fill="#0f2342">${r.config}</text>
            <text x="52" y=${y + 14} font-size="10.5" fill="#475569">F1: ${r.f1.toFixed(2)} · Recall: ${r.recall.toFixed(2)}</text>
            <rect x="210" y=${y + 2} width=${f1W} height="15" rx="4" fill="#0d8a8a" />
            <text x="52" y=${y + 34} font-size="10.5" fill="#475569">Sim. FAH: ${r.simulated_fah.toFixed(2)}/hr</text>
            <rect x="210" y=${y + 21} width=${fahW} height="15" rx="4" fill=${r.simulated_fah > 5 ? "#c62828" : "#d97706"} />
          </g>
        `;
      })}
    </svg>
  `;
}

function App() {
  const [activeTab, setActiveTab] = useState("live");
  const [online, setOnline] = useState(false);
  const [events, setEvents] = useState([]);
  const [queueData, setQueueData] = useState({ items: [], deduplicated_retries: 0 });
  const [profileBundle, setProfileBundle] = useState(null);

  const [scenario, setScenario] = useState("fall_hard");
  const [configMode, setConfigMode] = useState("C4");
  const [gatewayOnline, setGatewayOnline] = useState(true);
  const [locationMode, setLocationMode] = useState("available");

  const [fsmState, setFsmState] = useState("MONITOR");
  const [lastSim, setLastSim] = useState(null);
  const [pendingWarn, setPendingWarn] = useState(null);
  const [statusMsg, setStatusMsg] = useState("Ready. Select a scenario and click Simulate.");

  const [paramForm, setParamForm] = useState(null);
  const [evalReport, setEvalReport] = useState(null);
  const [busy, setBusy] = useState(false);

  const tabRefs = useRef([]);
  const resolvingRef = useRef(false);
  const simTokenRef = useRef(0);

  async function api(path, options = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(txt || `HTTP ${res.status}`);
    }
    return res.json();
  }

  async function runAction(label, fn) {
    setBusy(true);
    try {
      await fn();
    } catch (err) {
      setStatusMsg(`${label} failed: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  async function refreshAll() {
    try {
      const [evData, qData, pData] = await Promise.all([
        api("/api/events"),
        api("/api/gateway/queue"),
        api("/api/profile"),
      ]);
      setEvents(evData);
      setQueueData(qData);
      setProfileBundle(pData);
      setParamForm((prev) => prev || { ...pData.profile.params });
      setOnline(true);
    } catch {
      setOnline(false);
    }
  }

  useEffect(() => {
    refreshAll();
    const id = setInterval(refreshAll, 4000);
    return () => clearInterval(id);
  }, []);

  useEffect(() => {
    if (!pendingWarn) return;
    if (pendingWarn.remaining_s <= 0) {
      resolveWarn("escalate");
      return;
    }
    const timer = setTimeout(() => {
      setPendingWarn((prev) => (prev ? { ...prev, remaining_s: Math.max(0, prev.remaining_s - 1) } : null));
    }, 1000);
    return () => clearTimeout(timer);
  }, [pendingWarn]);

  async function runScenario(e) {
    if (e) e.preventDefault();
    if (pendingWarn || busy) return;
    const token = ++simTokenRef.current;
    await runAction("Simulation", async () => {
      const res = await api("/api/glove/simulate", {
        method: "POST",
        body: JSON.stringify({
          scenario,
          config_mode: configMode,
          gateway_online: gatewayOnline,
          location_mode: locationMode,
        }),
      });
      if (simTokenRef.current !== token) return;
      setLastSim(res);

      const reduceMotion = typeof window !== "undefined" && window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      const pause = (ms) => (reduceMotion ? Promise.resolve() : new Promise((r) => setTimeout(r, ms)));

      if (res.scenario !== "sos" && res.pipeline?.candidate) {
        setFsmState("CANDIDATE");
        setStatusMsg(`CANDIDATE: ${res.scenario_label} passed candidate gate.`);
        await pause(300);
        if (simTokenRef.current !== token) return;
        if (res.config_mode !== "C0" && res.config_mode !== "C1") {
          setFsmState("VERIFY");
          setStatusMsg("VERIFY: checking personal deviation & inactivity...");
          await pause(350);
          if (simTokenRef.current !== token) return;
        }
      }

      if (res.requires_countdown) {
        resolvingRef.current = false;
        const totalS = res.countdown_s || 10;
        setFsmState("WARN");
        setPendingWarn({ ...res, total_s: totalS, remaining_s: totalS });
        setStatusMsg(`WARN active: press Orange Cancel within ${totalS}s if safe.`);
      } else if (res.immediate_delivery) {
        setFsmState("ESCALATE");
        setStatusMsg(
          res.immediate_delivery.queued
            ? "Alert escalated while offline — stored in gateway retry queue."
            : res.pipeline.reason
        );
        await refreshAll();
      } else {
        setFsmState("MONITOR");
        setStatusMsg(res.pipeline.reason);
      }
    });
  }

  async function resolveWarn(action) {
    if (action === "cancel" && !pendingWarn) {
      setStatusMsg("Orange Cancel only activates during a WARN countdown (run Hard Fall or Fall + Recovery under C4).");
      return;
    }
    if (!pendingWarn || resolvingRef.current) return;
    resolvingRef.current = true;
    const warnObj = pendingWarn;
    setPendingWarn(null);
    setBusy(true);
    try {
      const pl = warnObj.pipeline;
      const res = await api("/api/glove/resolve", {
        method: "POST",
        body: JSON.stringify({
          event_id: warnObj.event_id,
          timestamp: warnObj.timestamp,
          action,
          source: action === "sos" ? "sos" : "auto",
          score: pl.S_t,
          p_t: pl.p_t,
          d_t: pl.d_t,
          inactivity: pl.inactivity ? pl.inactivity.I_t : null,
          shock_peak_g: pl.shock_observer ? pl.shock_observer.peak_g : null,
          config_mode: warnObj.config_mode,
          features: pl.feature_vector,
          gateway_online: gatewayOnline,
          location_mode: locationMode,
        }),
      });

      if (action === "cancel") {
        setFsmState("CANCELLED");
        setStatusMsg(`Warning cancelled by wearer (${warnObj.event_id}). Logged as non-definitive feedback.`);
      } else {
        setFsmState("ESCALATE");
        setStatusMsg(
          res.queued
            ? `Alert queued offline (${warnObj.event_id}) for retry.`
            : `Alert escalated (${action === "sos" ? "Manual SOS" : "Timer Expired"}).`
        );
      }
      await refreshAll();
    } catch (err) {
      setStatusMsg(`Resolution error: ${err.message}`);
    } finally {
      resolvingRef.current = false;
      setBusy(false);
    }
  }

  async function triggerQuickSos() {
    simTokenRef.current += 1;
    if (pendingWarn) {
      await resolveWarn("sos");
      return;
    }
    await runAction("SOS", async () => {
      const res = await api("/api/glove/simulate", {
        method: "POST",
        body: JSON.stringify({
          scenario: "sos",
          config_mode: configMode,
          gateway_online: gatewayOnline,
          location_mode: locationMode,
        }),
      });
      setLastSim(res);
      setFsmState("ESCALATE");
      setStatusMsg(
        res.immediate_delivery?.queued
          ? `Manual SOS queued offline (${res.event_id}).`
          : `Manual SOS escalated immediately (${res.event_id}).`
      );
      await refreshAll();
    });
  }

  async function ackEvent(eid) {
    await runAction("Acknowledge", async () => {
      await api(`/api/events/${eid}/ack`, { method: "POST", body: JSON.stringify({}) });
      const remaining = events.filter((e) => e.id !== eid && e.state === "active").length;
      if (remaining === 0 && !pendingWarn) {
        setFsmState("MONITOR");
      }
      setStatusMsg(`Acknowledged alert ${eid}.`);
      await refreshAll();
    });
  }

  function resetToMonitor() {
    simTokenRef.current += 1;
    setFsmState("MONITOR");
    setStatusMsg("Glove returned to MONITOR.");
  }

  async function reviewEvent(eid, outcome) {
    await runAction("Review", async () => {
      const res = await api(`/api/events/${eid}/review`, {
        method: "POST",
        body: JSON.stringify({ outcome, enable_feedback_gate: true }),
      });
      const g = res.gate_report;
      const remaining = events.filter((e) => e.id !== eid && e.state === "active").length;
      if (remaining === 0 && !pendingWarn) {
        setFsmState("MONITOR");
      }
      setStatusMsg(
        `Reviewed ${eid}: Q(e)=${g.q_pass ? "PASS" : "HOLD"}, G(e)=${g.g_pass ? "PASS" : "BLOCKED"}${g.applied ? ` (v${g.resulting_version})` : ""}.`
      );
      setParamForm({ ...res.profile.params });
      await refreshAll();
    });
  }

  async function flushGateway(eid = null) {
    await runAction("Gateway Flush", async () => {
      setGatewayOnline(true);
      const url = eid ? `/api/gateway/flush?eid=${encodeURIComponent(eid)}` : "/api/gateway/flush";
      const res = await api(url, { method: "POST" });
      setStatusMsg(`Gateway flushed ${res.delivered_count} queued alert(s) (deduplicated: ${res.deduplicated_count}).`);
      await refreshAll();
    });
  }

  async function clearEvents() {
    await runAction("Clear Events", async () => {
      await api("/api/events/clear", { method: "POST" });
      if (!pendingWarn) {
        setFsmState("MONITOR");
      }
      setStatusMsg("Cleared demo events and offline queue.");
      await refreshAll();
    });
  }

  async function runCalibration() {
    await runAction("Calibration", async () => {
      const res = await api("/api/profile/calibrate", {
        method: "POST",
        body: JSON.stringify({ samples_per_activity: 6 }),
      });
      setParamForm({ ...res.profile.params });
      setStatusMsg(`Calibration complete (${res.calibration.sample_count} windows). Profile v${res.profile.version} (δ₀=${res.calibration.delta_0}).`);
      await refreshAll();
    });
  }

  async function saveParams(e) {
    e.preventDefault();
    if (!paramForm) return;
    await runAction("Save Parameters", async () => {
      const res = await api("/api/profile/params", {
        method: "POST",
        body: JSON.stringify(paramForm),
      });
      setParamForm({ ...res.profile.params });
      setStatusMsg(`Saved thresholds as Profile v${res.profile.version}.`);
      await refreshAll();
    });
  }

  async function revertVersion(ver) {
    await runAction("Revert Profile", async () => {
      const res = await api(`/api/profile/revert/${ver}`, { method: "POST" });
      setParamForm({ ...res.profile.params });
      setStatusMsg(`Reverted profile to v${ver} (new snapshot v${res.profile.version}).`);
      await refreshAll();
    });
  }

  async function runEvaluation() {
    await runAction("Evaluation", async () => {
      const res = await api("/api/evaluate/synthetic", {
        method: "POST",
        body: JSON.stringify({ n_per_scenario: 20, seed: 42 }),
      });
      setEvalReport(res);
      setStatusMsg(`Evaluated ${res.total_windows} synthetic windows across C0–C4.`);
    });
  }

  function onTabKeyDown(e, index) {
    let next = index;
    if (e.key === "ArrowRight") next = (index + 1) % TABS.length;
    else if (e.key === "ArrowLeft") next = (index - 1 + TABS.length) % TABS.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = TABS.length - 1;
    else return;
    e.preventDefault();
    setActiveTab(TABS[next].id);
    tabRefs.current[next]?.focus();
  }

  const activeAlerts = events.filter((e) => e.state === "active");
  const queuedItems = queueData.items.filter((q) => q.status === "queued");
  const profile = profileBundle?.profile;
  const p = lastSim?.pipeline;
  const params = profile?.params;
  const showGatewayCard = !gatewayOnline || queuedItems.length > 0;

  return h`
    <div>
      <header class="site-header">
        <div class="header-inner">
          <div class="brand">
            <svg width="34" height="34" viewBox="0 0 36 36" aria-hidden="true">
              <rect width="36" height="36" rx="9" fill="#0d8a8a" />
              <path d="M18 7 C13 7 10 11 10 16 L10 22 C10 26 13 29 18 29 C23 29 26 26 26 22 L26 16 C26 11 23 7 18 7 Z" fill="#0f2342" />
              <circle cx="18" cy="17" r="4" fill="#5eead4" />
            </svg>
            <div>
              <h1>Trana AI · Smart Glove & Caregiver Console</h1>
              <p class="brand-sub">Sense → Personalize → Verify → Escalate (Software Simulation)</p>
            </div>
          </div>

          <div class="status-chips" aria-label="System status">
            <span class=${`chip ${online ? "ok" : "danger"}`}>
              ${online ? "● Connected" : "○ Offline"}
            </span>
            <span class="chip">
              ${profile ? `Profile v${profile.version} (${profile.calibrated ? "Calibrated" : "Default"})` : "Loading…"}
            </span>
          </div>
        </div>
      </header>

      <main id="main-content" class="page-main" tabindex="-1">
        <div class="live-banner" role="status" aria-live="polite" style=${{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: "0.5rem" }}>
          <span><strong>Status:</strong> ${statusMsg}</span>
          <span class="muted">Synthetic IMU & BLE Sim Mode</span>
        </div>

        <div class="tabs-wrapper">
          <div class="tablist" role="tablist" aria-label="Dashboard sections">
            ${TABS.map((t, idx) => h`
              <button
                key=${t.id}
                ref=${(el) => { tabRefs.current[idx] = el; }}
                type="button"
                role="tab"
                id=${`tab-${t.id}`}
                class="tab-btn"
                aria-selected=${activeTab === t.id ? "true" : "false"}
                tabIndex=${activeTab === t.id ? 0 : -1}
                onClick=${() => setActiveTab(t.id)}
                onKeyDown=${(e) => onTabKeyDown(e, idx)}
              >
                ${t.label}
              </button>
            `)}
          </div>

          <div role="tabpanel" aria-labelledby="tab-live" hidden=${activeTab !== "live"}>
            <div class="tabpanel-inner">
              <div class="grid-2">
                <section class="card" aria-labelledby="glove-twin-heading">
                  <h2 id="glove-twin-heading">1. Smart Glove & Simulator</h2>

                  <div class="state-flow" aria-label="Automatic warn-and-cancel state flow">
                    ${STATES.map((st) => h`
                      <span key=${st} class=${`state-pill ${fsmState === st ? `active-${st}` : ""}`}>
                        ${st}
                      </span>
                    `)}
                  </div>

                  <div class="glove-panel">
                    <div class="glove-svg-box">
                      <${GloveTwinSVG} fsmState=${fsmState} />
                    </div>
                    <div>
                      <p style=${{ marginBlockStart: 0, marginBlockEnd: "0.6rem" }}>
                        <strong>State:</strong> <span class="badge badge-teal">${fsmState}</span>
                      </p>
                      <div class="btn-row">
                        <button
                          type="button"
                          class="btn btn-orange"
                          aria-disabled=${!pendingWarn || busy ? "true" : "false"}
                          onClick=${() => { if (!busy) resolveWarn("cancel"); }}
                        >
                          Orange Cancel
                        </button>
                        <button
                          type="button"
                          class="btn btn-red"
                          onClick=${triggerQuickSos}
                        >
                          Red SOS
                        </button>
                        <button
                          type="button"
                          class="btn btn-outline"
                          disabled=${fsmState === "MONITOR" || !!pendingWarn || busy}
                          onClick=${resetToMonitor}
                        >
                          Reset to MONITOR
                        </button>
                      </div>
                    </div>
                  </div>

                  ${pendingWarn ? h`
                    <div class="warn-callout" role="alert">
                      <h3>Glove Warning Active — ${pendingWarn.remaining_s}s Remaining</h3>
                      <p style=${{ margin: 0 }}>
                        Score Sₜ = <strong>${pendingWarn.pipeline.S_t}</strong> ≥ τₛ. Press Orange Cancel if safe.
                      </p>
                      <progress class="warn-progress" max=${pendingWarn.total_s} value=${pendingWarn.remaining_s}>
                        ${pendingWarn.remaining_s}s
                      </progress>
                      <div class="btn-row" style=${{ margin: 0 }}>
                        <button type="button" class="btn btn-orange btn-sm" disabled=${busy} onClick=${() => resolveWarn("cancel")}>
                          Cancel Alert Now
                        </button>
                      </div>
                    </div>
                  ` : null}

                  <form onSubmit=${runScenario}>
                    <div class="field">
                      <label for="scenario-select">Motion Scenario</label>
                      <select id="scenario-select" value=${scenario} onChange=${(e) => setScenario(e.target.value)}>
                        ${SCENARIOS.map((s) => h`<option key=${s.value} value=${s.value}>${s.label}</option>`)}
                      </select>
                    </div>

                    <div class="grid-compact">
                      <div class="field">
                        <label for="config-select">Configuration</label>
                        <select id="config-select" value=${configMode} onChange=${(e) => setConfigMode(e.target.value)}>
                          ${CONFIG_MODES.map((c) => h`<option key=${c.value} value=${c.value}>${c.label}</option>`)}
                        </select>
                      </div>

                      <div class="field">
                        <label for="loc-select">Phone GPS Status</label>
                        <select id="loc-select" value=${locationMode} onChange=${(e) => setLocationMode(e.target.value)}>
                          <option value="available">Available</option>
                          <option value="stale">Stale</option>
                          <option value="unavailable">Unavailable</option>
                        </select>
                      </div>
                    </div>

                    <div class="inline-options" style=${{ marginBlockEnd: "0.75rem" }}>
                      <label class="check-label" for="gw-online">
                        <input
                          type="checkbox"
                          id="gw-online"
                          checked=${gatewayOnline}
                          onChange=${(e) => setGatewayOnline(e.target.checked)}
                        />
                        <span>Phone Gateway Online</span>
                      </label>
                    </div>

                    <button type="submit" class="btn btn-teal" disabled=${!!pendingWarn || busy}>
                      ${busy ? "Running…" : "Simulate Glove Motion"}
                    </button>
                  </form>
                </section>

                <section class="card" aria-labelledby="imu-pipeline-heading">
                  <h2 id="imu-pipeline-heading">2. Verification Breakdown</h2>

                  <${ImuWaveformChart}
                    windowData=${lastSim?.window}
                    shockThreshold=${params?.shock_threshold_g ?? 2.05}
                  />

                  ${p && p.shock_observer ? h`
                    <div class="kpi-grid">
                      <div class="kpi-tile">
                        <div class="kpi-label">Shock Peak</div>
                        <div class="kpi-val">${p.shock_observer.peak_g} g</div>
                      </div>
                      <div class="kpi-tile">
                        <div class="kpi-label">Classifier pₜ</div>
                        <div class="kpi-val">${p.p_t}</div>
                      </div>
                      <div class="kpi-tile">
                        <div class="kpi-label">Mahalanobis dₜ</div>
                        <div class="kpi-val">${p.d_t}</div>
                      </div>
                      <div class="kpi-tile">
                        <div class="kpi-label">Inactivity Iₜ</div>
                        <div class="kpi-val">${p.inactivity.I_t === 1 ? "1 (Still)" : "0 (Active)"}</div>
                      </div>
                      <div class="kpi-tile">
                        <div class="kpi-label">Fused Score Sₜ</div>
                        <div class="kpi-val">${p.S_t}</div>
                      </div>
                    </div>
                    <p class="muted" style=${{ marginBlock: "0.5rem 0" }}>
                      <strong>Verdict:</strong> ${p.reason}
                    </p>
                  ` : h`
                    <p class="muted" style=${{ marginBlockStart: "0.75rem" }}>
                      ${lastSim?.pipeline?.reason || "Simulate a scenario to inspect Shock Peak, pₜ, dₜ, Iₜ, and Sₜ."}
                    </p>
                  `}
                </section>
              </div>

              ${activeAlerts.length ? h`
                <section class="card" aria-labelledby="active-alerts-heading">
                  <h2 id="active-alerts-heading">Active Caregiver Alerts (${activeAlerts.length})</h2>
                  ${activeAlerts.map((ev) => h`
                    <div class="alert-card" key=${ev.id} role="alert">
                      <div class="alert-card-head">
                        <strong>${ev.source === "sos" ? "Manual SOS" : "Verified Fall Alert"} · ${ev.id}</strong>
                        <span class="badge badge-active">${ev.config_mode || "C4"}</span>
                      </div>
                      <p style=${{ margin: "0.35rem 0 0.6rem" }}>
                        ${fmtTime(ev.time)} · Score: ${ev.score ?? "SOS"} · <${LocationText} ev=${ev} />
                      </p>
                      <button type="button" class="btn btn-teal btn-sm" onClick=${() => ackEvent(ev.id)}>
                        Acknowledge Alert
                      </button>
                    </div>
                  `)}
                </section>
              ` : null}

              ${showGatewayCard ? h`
                <section class="card" aria-labelledby="gateway-queue-heading">
                  <h2 id="gateway-queue-heading">Smartphone Gateway Offline Queue (${queuedItems.length})</h2>
                  <p class="muted">Events triggered offline keep their original ID and timestamp until reconnected.</p>
                  <button type="button" class="btn btn-teal btn-sm" disabled=${queuedItems.length === 0} onClick=${() => flushGateway(null)}>
                    Restore Network & Flush Queue (${queuedItems.length})
                  </button>
                </section>
              ` : null}

              <section class="card" aria-labelledby="history-heading">
                <div style=${{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem", marginBlockEnd: "0.65rem" }}>
                  <h2 id="history-heading" style=${{ margin: 0 }}>Event History (${events.length})</h2>
                  ${events.length ? h`
                    <button type="button" class="btn btn-outline btn-sm" disabled=${busy} onClick=${clearEvents}>
                      Clear Events
                    </button>
                  ` : null}
                </div>
                <div class="table-wrapper responsive-stack" tabIndex="0" role="region" aria-labelledby="history-caption">
                  <table class="data-table">
                    <caption id="history-caption">Stored Events</caption>
                    <thead>
                      <tr>
                        <th scope="col">Time</th>
                        <th scope="col">Event</th>
                        <th scope="col">Score Sₜ</th>
                        <th scope="col">Location</th>
                        <th scope="col">State</th>
                        <th scope="col">Review</th>
                      </tr>
                    </thead>
                    <tbody>
                      ${events.map((ev) => h`
                        <tr key=${ev.id}>
                          <th scope="row">${fmtTime(ev.time)}</th>
                          <td data-label="Event">${ev.source === "sos" ? "SOS" : "Auto"} · ${ev.config_mode || "C4"}</td>
                          <td data-label="Score Sₜ">${ev.score ?? "—"}</td>
                          <td data-label="Location"><${LocationText} ev=${ev} /></td>
                          <td data-label="State"><${StateBadge} state=${ev.state} /></td>
                          <td data-label="Review">
                            <div class="btn-row" style=${{ margin: 0 }}>
                              ${ev.state === "active" ? h`
                                <button type="button" class="btn btn-teal btn-sm" onClick=${() => ackEvent(ev.id)}>Ack</button>
                              ` : null}
                              ${ev.outcome === "reviewed-fall" ? h`
                                <span class="badge badge-active">Reviewed: Fall</span>
                              ` : ev.outcome === "reviewed-nonfall" ? h`
                                <span class="badge badge-ack">Reviewed: False Alarm</span>
                              ` : [
                                h`<button key="fa" type="button" class="btn btn-outline btn-sm" onClick=${() => reviewEvent(ev.id, "reviewed-nonfall")}>False Alarm</button>`,
                                h`<button key="cf" type="button" class="btn btn-outline btn-sm" onClick=${() => reviewEvent(ev.id, "reviewed-fall")}>Confirm Fall</button>`,
                              ]}
                            </div>
                          </td>
                        </tr>
                      `)}
                    </tbody>
                  </table>
                </div>
              </section>
            </div>
          </div>

          <div role="tabpanel" aria-labelledby="tab-calibration" hidden=${activeTab !== "calibration"}>
            <div class="tabpanel-inner">
              <div class="grid-2">
                <section class="card" aria-labelledby="calib-heading">
                  <h2 id="calib-heading">Personal Baseline Calibration</h2>
                  <p class="muted">
                    Samples 5 normal glove movements (walking, sitting, standing, turning, hand wave) to compute personal mean μᵤ, covariance Σᵤ + εI, and offset δ₀.
                  </p>
                  <div class="kpi-grid">
                    <div class="kpi-tile">
                      <div class="kpi-label">Status</div>
                      <div class="kpi-val">${profile?.calibrated ? "Calibrated" : "Default"}</div>
                    </div>
                    <div class="kpi-tile">
                      <div class="kpi-label">Windows N</div>
                      <div class="kpi-val">${profile?.sample_count ?? 0}</div>
                    </div>
                    <div class="kpi-tile">
                      <div class="kpi-label">Offset δ₀</div>
                      <div class="kpi-val">${params?.delta_0 ?? 3.0}</div>
                    </div>
                  </div>
                  <div class="btn-row">
                    <button type="button" class="btn btn-teal" disabled=${busy} onClick=${runCalibration}>
                      ${busy ? "Calibrating…" : "Run Guided Calibration (30 Windows)"}
                    </button>
                  </div>

                  ${profile ? h`
                    <h3 style=${{ marginBlockStart: "1rem" }}>Personal Mean Vector μᵤ</h3>
                    <div class="table-wrapper" tabIndex="0" role="region" aria-labelledby="mu-caption">
                      <table class="data-table">
                        <caption id="mu-caption">Mean Features μᵤ</caption>
                        <thead>
                          <tr>${profileBundle.feature_names.map((fn) => h`<th key=${fn} scope="col">${fn}</th>`)}</tr>
                        </thead>
                        <tbody>
                          <tr>${profile.mu.map((val, i) => h`<td key=${i}>${Number(val).toFixed(3)}</td>`)}</tr>
                        </tbody>
                      </table>
                    </div>

                    <details style=${{ marginBlockStart: "0.85rem" }}>
                      <summary style=${{ cursor: "pointer", fontWeight: 600 }}>View 6×6 Covariance Matrix Σᵤ + εI</summary>
                      <div class="matrix-grid" style=${{ marginBlockStart: "0.5rem" }}>
                        <div class="matrix-cell matrix-head">Σᵤ</div>
                        ${profileBundle.feature_names.map((fn, i) => h`<div key=${i} class="matrix-cell matrix-head">${fn.slice(0, 6)}</div>`)}
                        ${profile.cov.map((row, r) => [
                          h`<div key=${`rh-${r}`} class="matrix-cell matrix-head">${profileBundle.feature_names[r].slice(0, 6)}</div>`,
                          ...row.map((val, c) => h`<div key=${`${r}-${c}`} class="matrix-cell">${Number(val).toFixed(2)}</div>`),
                        ])}
                      </div>
                    </details>
                  ` : null}
                </section>

                <section class="card" aria-labelledby="tuning-heading">
                  <h2 id="tuning-heading">Threshold Settings</h2>
                  ${paramForm ? h`
                    <form onSubmit=${saveParams}>
                      <div class="field">
                        <label for="param-tau-c">Candidate Threshold τ_c: ${paramForm.tau_c}</label>
                        <input id="param-tau-c" type="range" min="0.2" max="0.9" step="0.05"
                          value=${paramForm.tau_c}
                          onInput=${(e) => setParamForm({ ...paramForm, tau_c: Number(e.target.value) })}
                        />
                      </div>
                      <div class="field">
                        <label for="param-tau-s">Verification Threshold τₛ: ${paramForm.tau_s}</label>
                        <input id="param-tau-s" type="range" min="0.3" max="0.9" step="0.02"
                          value=${paramForm.tau_s}
                          onInput=${(e) => setParamForm({ ...paramForm, tau_s: Number(e.target.value) })}
                        />
                      </div>
                      <div class="field">
                        <label for="param-delta-0">Personal Deviation Offset δ₀: ${paramForm.delta_0}</label>
                        <input id="param-delta-0" type="range" min="1.0" max="8.0" step="0.1"
                          value=${paramForm.delta_0}
                          onInput=${(e) => setParamForm({ ...paramForm, delta_0: Number(e.target.value) })}
                        />
                      </div>
                      <div class="field">
                        <label for="param-tc">Cancel Countdown T_c: ${paramForm.countdown_s}s</label>
                        <input id="param-tc" type="range" min="4" max="25" step="1"
                          value=${paramForm.countdown_s}
                          onInput=${(e) => setParamForm({ ...paramForm, countdown_s: Number(e.target.value) })}
                        />
                      </div>
                      <button type="submit" class="btn btn-teal" disabled=${busy}>Save Parameters</button>
                    </form>
                  ` : null}
                </section>
              </div>
            </div>
          </div>

          <div role="tabpanel" aria-labelledby="tab-feedback" hidden=${activeTab !== "feedback"}>
            <div class="tabpanel-inner">
              <div class="card">
                <h2>Controlled Feedback Gate: Q(e) ∧ G(e)</h2>
                <p class="muted">
                  A single wearer cancellation is held as non-definitive evidence (Q=HOLD). Updates apply only after caregiver review or ≥3 consistent cancellations, and only if Safety Gate G(e) keeps fall sensitivity ≥ ${((params?.sensitivity_floor ?? 0.9) * 100).toFixed(0)}% across ${profileBundle?.confirmed_templates_count ?? 5} confirmed templates.
                </p>
              </div>

              <div class="grid-2">
                <section class="card" aria-labelledby="fb-log-heading">
                  <h3 id="fb-log-heading">Feedback Log</h3>
                  <div class="table-wrapper responsive-stack" tabIndex="0" role="region" aria-labelledby="fb-caption">
                    <table class="data-table">
                      <caption id="fb-caption">Gate Decisions</caption>
                      <thead>
                        <tr>
                          <th scope="col">Event</th>
                          <th scope="col">Outcome</th>
                          <th scope="col">Quality Q(e)</th>
                          <th scope="col">Safety G(e)</th>
                        </tr>
                      </thead>
                      <tbody>
                        ${(profileBundle?.feedback_logs || []).length ? profileBundle.feedback_logs.map((log) => h`
                          <tr key=${log.id}>
                            <th scope="row">${log.event_id}</th>
                            <td data-label="Outcome">${log.outcome}</td>
                            <td data-label="Quality Q(e)">
                              <span class=${`badge ${log.q_pass ? "badge-ack" : "badge-warn"}`}>${log.q_pass ? "PASS" : "HOLD"}</span>
                            </td>
                            <td data-label="Safety G(e)">
                              <span class=${`badge ${log.g_pass ? "badge-ack" : "badge-cancel"}`}>${log.g_pass ? "PASS" : "BLOCKED"}</span>
                            </td>
                          </tr>
                        `) : h`<tr><td colspan="4">No feedback logged yet.</td></tr>`}
                      </tbody>
                    </table>
                  </div>
                </section>

                <section class="card" aria-labelledby="versions-heading">
                  <h3 id="versions-heading">Profile Versions</h3>
                  <div class="table-wrapper responsive-stack" tabIndex="0" role="region" aria-labelledby="ver-caption">
                    <table class="data-table">
                      <caption id="ver-caption">Reversible Snapshots</caption>
                      <thead>
                        <tr>
                          <th scope="col">Version</th>
                          <th scope="col">Action</th>
                          <th scope="col">Sensitivity</th>
                          <th scope="col">Rollback</th>
                        </tr>
                      </thead>
                      <tbody>
                        ${(profileBundle?.versions || []).map((ver) => h`
                          <tr key=${ver.version}>
                            <th scope="row">v${ver.version}</th>
                            <td data-label="Action">${ver.action}</td>
                            <td data-label="Sensitivity">${((ver.sensitivity_after ?? 1) * 100).toFixed(0)}%</td>
                            <td data-label="Rollback">
                              ${profile && ver.version === profile.version
                                ? h`<span class="badge badge-teal">Active</span>`
                                : h`<button type="button" class="btn btn-outline btn-sm" onClick=${() => revertVersion(ver.version)}>Revert</button>`}
                            </td>
                          </tr>
                        `)}
                      </tbody>
                    </table>
                  </div>
                </section>
              </div>
            </div>
          </div>

          <div role="tabpanel" aria-labelledby="tab-eval" hidden=${activeTab !== "eval"}>
            <div class="tabpanel-inner">
              <section class="card" aria-labelledby="eval-heading">
                <h2 id="eval-heading">Synthetic Evaluation (C0–C4)</h2>
                <p class="muted">
                  Reproducible 160-window synthetic test comparing threshold (C0), classifier-only (C1), unpersonalized verify (C3), and full Trana AI (C4).
                </p>
                <div class="btn-row">
                  <button type="button" class="btn btn-teal" disabled=${busy} onClick=${runEvaluation}>
                    ${busy ? "Running…" : "Run Synthetic Benchmark (160 Windows)"}
                  </button>
                </div>

                ${evalReport ? h`
                  <div style=${{ marginBlockStart: "1rem" }}>
                    <${EvalComparisonChart} rows=${evalReport.results} />
                    <div class="table-wrapper responsive-stack" style=${{ marginBlockStart: "1rem" }} tabIndex="0" role="region" aria-labelledby="eval-caption">
                      <table class="data-table">
                        <caption id="eval-caption">Synthetic Benchmark Metrics</caption>
                        <thead>
                          <tr>
                            <th scope="col">Config</th>
                            <th scope="col">Precision</th>
                            <th scope="col">Recall</th>
                            <th scope="col">F1</th>
                            <th scope="col">Sim. FAH</th>
                            <th scope="col">Hand-Wave FP</th>
                            <th scope="col">Cancelled</th>
                          </tr>
                        </thead>
                        <tbody>
                          ${evalReport.results.map((r) => h`
                            <tr key=${r.config}>
                              <th scope="row">${r.config}</th>
                              <td data-label="Precision">${r.precision.toFixed(3)}</td>
                              <td data-label="Recall">${r.recall.toFixed(3)}</td>
                              <td data-label="F1"><strong>${r.f1.toFixed(3)}</strong></td>
                              <td data-label="Sim. FAH">${r.simulated_fah.toFixed(2)}/hr</td>
                              <td data-label="Hand-Wave FP">${r.hand_wave_false_alarms}</td>
                              <td data-label="Cancelled">${r.prevented_by_cancel}</td>
                            </tr>
                          `)}
                        </tbody>
                      </table>
                    </div>
                  </div>
                ` : null}
              </section>
            </div>
          </div>
        </div>
      </main>
    </div>
  `;
}

ReactDOM.createRoot(document.getElementById("root")).render(h`<${App} />`);

# Trana AI: Smart Glove Initial Software Implementation (Review 1)

Software prototype for **Trana AI: Feedback-Guided Personalized Fall Verification and Verified Emergency Response on a Smart Glove (Edge AI)**.

## Run
```zsh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```
Open `http://127.0.0.1:8000` (API docs at `http://127.0.0.1:8000/docs`).

## Test
```zsh
.venv/bin/python -m unittest discover -s tests
```

## Architecture & Modules
- `verification.py` — 6-axis glove IMU synthetic generator (`walk`, `sit`, `stand`, `turn`, `hand_wave`, `abrupt_sit`, `fall_recover`, `fall_slow`, `fall_hard`), Stage 1 Shock Observer, kinematic proxy classifier `p_t`, personal baseline $(\mu_u, \Sigma_u + \epsilon I)$, Mahalanobis deviation $d_t$, post-event inactivity $I_t$, fused verification score $S_t$, Controlled Feedback Gates $Q(e) \land G(e)$, and synthetic evaluation across `C0`, `C1`, `C3`, `C4`.
- `storage.py` — SQLite persistence (`events.db`) with automatic schema migration, idempotent event ingestion, offline gateway retry queue, versioned/reversible personal profiles, feedback logs, and confirmed-fall templates.
- `main.py` — FastAPI REST endpoints for glove simulation, atomic `WARN` cancellation/SOS resolution, smartphone gateway queue flushing, guided calibration, parameter tuning, rollback, and synthetic protocol benchmarking.
- `static/` — React + `htm` Caregiver Dashboard & Smart Glove Digital Twin (`index.html`, `styles.css`, `app.js`, and vendored `react.js`, `react-dom.js`, `htm.js`).

## Status & Scope Notice
| Module | Status |
|---|---|
| Smart Glove Digital Twin, IMU Inspector & Caregiver Dashboard | Implemented (Software Simulation) |
| FastAPI + SQLite Backend, Idempotent Retry & Offline Gateway Queue | Implemented |
| Shock Observer, Baseline Calibration, Mahalanobis & Score Fusion | Implemented (Synthetic IMU + Kinematic Proxy Classifier) |
| Controlled Feedback Gate ($Q(e) \land G(e)$) & Profile Versioning | Implemented (Confirmed-Fall Template Safety Guard) |
| ESP32-S3 Firmware, 6-axis IMU Hardware, BLE Link & Real GPS | Pending |
| Quantized TinyCNN / CNN-LSTM Training on SisFall + Glove Data | Pending |

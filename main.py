"""Trana AI FastAPI Backend — Smart Glove Initial Software Implementation."""
from __future__ import annotations

from datetime import datetime, timezone
import inspect
from typing import Any, Dict, List, Literal, Optional
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from storage import DEFAULT_DB_PATH, Storage
import verification as v

_fastapi_kwargs: Dict[str, Any] = {"title": "Trana AI — Smart Glove Fall Verification Platform"}
if "telemetry" in inspect.signature(FastAPI.__init__).parameters:
    # Disable native OTel bridge where opentelemetry-api 1.46 ProxyLoggerProvider mismatches FastAPI 0.165
    _fastapi_kwargs["telemetry"] = {"tracing": False, "metrics": False, "logs": False}

app = FastAPI(**_fastapi_kwargs)
store = Storage(DEFAULT_DB_PATH)


@app.middleware("http")
async def disable_static_cache(request: Request, call_next: Any) -> Any:
    response = await call_next(request)
    if request.url.path in ("/", "/index.html", "/styles.css", "/app.js"):
        response.headers["Cache-Control"] = "no-store"
    return response


class EventIn(BaseModel):
    id: str
    time: str
    source: Literal["auto", "sos"]
    score: Optional[float] = Field(None, ge=0, le=1)
    location_status: Literal["available", "stale", "unavailable"] = "unavailable"
    lat: Optional[float] = None
    lon: Optional[float] = None
    state: Literal["active", "cancelled", "acknowledged"] = "active"
    p_t: Optional[float] = Field(None, ge=0, le=1)
    d_t: Optional[float] = None
    inactivity: Optional[int] = Field(None, ge=0, le=1)
    shock_peak_g: Optional[float] = None
    config_mode: str = "C4"
    location_accuracy_m: Optional[float] = None
    location_age_s: Optional[int] = None
    outcome: str = "pending"
    features: Optional[List[float]] = None


class AckRequest(BaseModel):
    note: Optional[str] = None


class ReviewRequest(BaseModel):
    outcome: Literal["reviewed-fall", "reviewed-nonfall"]
    note: Optional[str] = None
    enable_feedback_gate: bool = True


class SimulateGloveRequest(BaseModel):
    scenario: Literal[
        "walk",
        "sit",
        "stand",
        "turn",
        "hand_wave",
        "abrupt_sit",
        "fall_recover",
        "fall_slow",
        "fall_hard",
        "sos",
    ] = "fall_hard"
    config_mode: Literal["C0", "C1", "C3", "C4", "C5"] = "C4"
    gateway_online: bool = True
    location_mode: Literal["available", "stale", "unavailable"] = "available"
    seed: Optional[int] = None


class ResolveGloveRequest(BaseModel):
    event_id: str
    timestamp: str
    action: Literal["cancel", "escalate", "sos"]
    source: Literal["auto", "sos"] = "auto"
    score: Optional[float] = None
    p_t: Optional[float] = None
    d_t: Optional[float] = None
    inactivity: Optional[int] = None
    shock_peak_g: Optional[float] = None
    config_mode: Literal["C0", "C1", "C3", "C4", "C5"] = "C4"
    features: Optional[List[float]] = None
    gateway_online: bool = True
    location_mode: Literal["available", "stale", "unavailable"] = "available"


class CalibrateRequest(BaseModel):
    samples_per_activity: int = Field(6, ge=2, le=20)


class ParamsUpdateRequest(BaseModel):
    tau_c: float = Field(0.50, ge=0.1, le=0.95)
    tau_s: float = Field(0.65, ge=0.1, le=0.95)
    delta_0: float = Field(3.00, ge=0.5, le=10.0)
    lambda_1: float = Field(0.50, ge=0.0, le=1.0)
    lambda_2: float = Field(0.30, ge=0.0, le=1.0)
    lambda_3: float = Field(0.20, ge=0.0, le=1.0)
    countdown_s: int = Field(10, ge=3, le=30)
    sensitivity_floor: float = Field(0.90, ge=0.5, le=1.0)


class EvalRequest(BaseModel):
    n_per_scenario: int = Field(20, ge=5, le=60)
    seed: int = 42


def _build_location_payload(mode: str) -> Dict[str, Any]:
    """Attach simulated smartphone gateway GPS location and explicit freshness status."""
    if mode == "available":
        return {
            "location_status": "available",
            "lat": 18.6517,
            "lon": 73.7616,
            "location_accuracy_m": 8.4,
            "location_age_s": 2,
        }
    if mode == "stale":
        return {
            "location_status": "stale",
            "lat": 18.6509,
            "lon": 73.7604,
            "location_accuracy_m": 64.0,
            "location_age_s": 420,
        }
    return {
        "location_status": "unavailable",
        "lat": None,
        "lon": None,
        "location_accuracy_m": None,
        "location_age_s": None,
    }


def _apply_feedback_gate(
    event_id: str,
    outcome: str,
    features: Optional[List[float]],
    enable_update: bool = True,
) -> Dict[str, Any]:
    profile = store.get_profile()
    params = v.VerificationParams(**profile["params"])
    templates = store.get_confirmed_fall_templates()
    prior_cancels = store.get_cancellation_feature_vectors()

    gate = v.evaluate_feedback_gates(
        outcome=outcome,
        event_features=features,
        prior_cancellations=prior_cancels,
        mu=profile["mu"],
        cov=profile["cov"],
        params=params,
        confirmed_fall_templates=templates,
    )

    resulting_version = profile["version"]
    if enable_update and gate["applied"]:
        new_params = v.VerificationParams(
            **{
                **params.to_dict(),
                "delta_0": gate["candidate_delta_0"],
                "tau_s": gate["candidate_tau_s"],
            }
        )
        updated = store.save_new_profile_version(
            mu=profile["mu"],
            cov=profile["cov"],
            params=new_params,
            action=f"feedback_{outcome}",
            trigger_event_id=event_id,
            notes=f"Controlled profile update from {outcome}: delta_0={new_params.delta_0}, tau_s={new_params.tau_s}",
            q_pass=gate["q_pass"],
            q_reason=gate["q_reason"],
            g_pass=gate["g_pass"],
            g_reason=gate["g_reason"],
            sensitivity_after=gate["estimated_sensitivity"],
        )
        resulting_version = updated["version"]
    elif not enable_update:
        gate["applied"] = False
        gate["g_reason"] = "Feedback logging only (gate adaptation disabled in active mode)"

    store.log_feedback_decision(event_id, outcome, gate, resulting_version)
    gate["resulting_version"] = resulting_version
    return gate


def _deliver_or_queue(payload: Dict[str, Any], gateway_online: bool) -> Dict[str, Any]:
    if gateway_online:
        saved = store.save_event_idempotent(payload)
        return {"queued": False, "deduplicated": saved["deduplicated"], "event": saved["event"]}
    queued_row = store.queue_gateway_event(payload)
    return {"queued": True, "deduplicated": False, "queue_entry": queued_row, "event": None}


@app.get("/api/health")
def health() -> Dict[str, Any]:
    events = store.list_events()
    queue = [q for q in store.list_gateway_queue() if q["status"] == "queued"]
    profile = store.get_profile()
    return {
        "status": "ok",
        "mode": "simulation_phase_1",
        "wearable_target": "Smart Glove (ESP32-S3 + 6-axis IMU)",
        "active_alerts": sum(1 for e in events if e["state"] == "active"),
        "total_events": len(events),
        "queued_gateway_events": len(queue),
        "deduplicated_retries": store.get_meta_int("deduplicated_retries", 0),
        "profile_version": profile["version"],
        "profile_calibrated": profile["calibrated"],
    }


@app.post("/api/events")
def create_event(e: EventIn) -> Dict[str, Any]:
    res = store.save_event_idempotent(e.model_dump())
    return res["event"]


@app.get("/api/events")
def list_events() -> List[Dict[str, Any]]:
    return store.list_events()


@app.post("/api/events/clear")
def clear_events() -> Dict[str, str]:
    store.clear_demo_history()
    return {"status": "cleared"}


@app.post("/api/events/{eid}/ack")
def ack_event(eid: str, body: Optional[AckRequest] = None) -> Dict[str, Any]:
    row = store.acknowledge_event(eid, note=body.note if body else None)
    if not row:
        raise HTTPException(404, "Event not found")
    return row


@app.post("/api/events/{eid}/replay")
def replay_event(eid: str) -> Dict[str, Any]:
    res = store.retry_stored_event_duplicate_test(eid)
    if not res:
        raise HTTPException(404, "Event not found")
    return {
        **res,
        "deduplicated_retries_total": store.get_meta_int("deduplicated_retries", 0),
    }


@app.post("/api/events/{eid}/review")
def review_event(eid: str, body: ReviewRequest) -> Dict[str, Any]:
    ev = store.get_event(eid)
    if not ev:
        raise HTTPException(404, "Event not found")
    if ev.get("outcome") in ("reviewed-fall", "reviewed-nonfall"):
        raise HTTPException(409, f"Event {eid} already reviewed as {ev['outcome']}")

    updated = store.update_event_outcome(eid, body.outcome, note=body.note)
    if body.outcome == "reviewed-fall" and ev.get("features"):
        store.add_confirmed_fall_template(f"caregiver:{eid}", ev["features"])

    gate = _apply_feedback_gate(
        event_id=eid,
        outcome=body.outcome,
        features=ev.get("features"),
        enable_update=body.enable_feedback_gate,
    )
    return {
        "event": updated,
        "gate_report": gate,
        "profile": store.get_profile(),
    }


@app.post("/api/glove/simulate")
def simulate_glove(req: SimulateGloveRequest) -> Dict[str, Any]:
    """Run a synthetic 6-axis smart-glove window through the verification pipeline."""
    event_id = f"trana-{str(uuid.uuid4())[:8]}"
    now = datetime.now(timezone.utc).isoformat()

    if req.scenario == "sos":
        loc = _build_location_payload(req.location_mode)
        payload = {
            "id": event_id,
            "time": now,
            "source": "sos",
            "score": None,
            "state": "active",
            "config_mode": req.config_mode,
            "outcome": "pending",
            **loc,
        }
        delivery = _deliver_or_queue(payload, req.gateway_online)
        return {
            "event_id": event_id,
            "timestamp": now,
            "scenario": "sos",
            "scenario_label": v.SCENARIO_LABELS["sos"],
            "config_mode": req.config_mode,
            "window": None,
            "pipeline": {
                "state_action": "ESCALATE",
                "verified": True,
                "candidate": True,
                "reason": "Manual red SOS button pressed on glove wrist module — bypasses verification and countdown",
            },
            "requires_countdown": False,
            "immediate_delivery": delivery,
        }

    profile = store.get_profile()
    params = v.VerificationParams(**profile["params"])
    window = v.generate_glove_imu_window(req.scenario, seed=req.seed)
    pipeline = v.verify_pipeline(
        window=window,
        mu=profile["mu"],
        cov=profile["cov"],
        params=params,
        config_mode=req.config_mode,
    )

    # C0 and C1 represent unverified immediate-alert baselines without a cancel window
    if req.config_mode in ("C0", "C1") and pipeline["verified"]:
        loc = _build_location_payload(req.location_mode)
        payload = {
            "id": event_id,
            "time": now,
            "source": "auto",
            "score": pipeline["S_t"],
            "p_t": pipeline["p_t"],
            "d_t": pipeline["d_t"],
            "inactivity": pipeline["inactivity"]["I_t"],
            "shock_peak_g": pipeline["shock_observer"]["peak_g"],
            "config_mode": req.config_mode,
            "state": "active",
            "outcome": "pending",
            "features": pipeline["feature_vector"],
            **loc,
        }
        delivery = _deliver_or_queue(payload, req.gateway_online)
        pipeline["state_action"] = "ESCALATE"
        return {
            "event_id": event_id,
            "timestamp": now,
            "scenario": req.scenario,
            "scenario_label": v.SCENARIO_LABELS[req.scenario],
            "config_mode": req.config_mode,
            "window": window,
            "pipeline": pipeline,
            "requires_countdown": False,
            "immediate_delivery": delivery,
        }

    return {
        "event_id": event_id,
        "timestamp": now,
        "scenario": req.scenario,
        "scenario_label": v.SCENARIO_LABELS[req.scenario],
        "config_mode": req.config_mode,
        "countdown_s": params.countdown_s,
        "window": window,
        "pipeline": pipeline,
        "requires_countdown": pipeline["state_action"] == "WARN",
        "immediate_delivery": None,
    }


@app.post("/api/glove/resolve")
def resolve_glove_warning(req: ResolveGloveRequest) -> Dict[str, Any]:
    """Resolve WARN state atomically on Cancel, Timer Expiry, or SOS near expiry."""
    existing = store.get_event(req.event_id)
    if existing:
        if req.action == "sos" and req.gateway_online:
            promoted = store.promote_to_sos(req.event_id, _build_location_payload(req.location_mode))
            return {"already_resolved": False, "queued": False, "event": promoted}
        return {"already_resolved": True, "event": existing, "queued": False}

    if req.action == "cancel":
        loc = _build_location_payload("unavailable")
        payload = {
            "id": req.event_id,
            "time": req.timestamp,
            "source": "auto",
            "score": req.score,
            "p_t": req.p_t,
            "d_t": req.d_t,
            "inactivity": req.inactivity,
            "shock_peak_g": req.shock_peak_g,
            "config_mode": req.config_mode,
            "state": "cancelled",
            "outcome": "cancelled",
            "features": req.features,
            **loc,
        }
        saved = store.save_event_idempotent(payload)
        gate = _apply_feedback_gate(
            event_id=req.event_id,
            outcome="cancelled",
            features=req.features,
            enable_update=(req.config_mode == "C5"),
        )
        return {
            "already_resolved": False,
            "queued": False,
            "event": saved["event"],
            "gate_report": gate,
            "profile": store.get_profile(),
        }

    # Escalate or SOS bypass
    loc = _build_location_payload(req.location_mode)
    payload = {
        "id": req.event_id,
        "time": req.timestamp,
        "source": "sos" if req.action == "sos" else req.source,
        "score": None if req.action == "sos" else req.score,
        "p_t": req.p_t,
        "d_t": req.d_t,
        "inactivity": req.inactivity,
        "shock_peak_g": req.shock_peak_g,
        "config_mode": req.config_mode,
        "state": "active",
        "outcome": "pending",
        "features": req.features,
        **loc,
    }
    delivery = _deliver_or_queue(payload, req.gateway_online)
    return {
        "already_resolved": False,
        **delivery,
    }


@app.get("/api/gateway/queue")
def get_gateway_queue() -> Dict[str, Any]:
    return {
        "items": store.list_gateway_queue(),
        "deduplicated_retries": store.get_meta_int("deduplicated_retries", 0),
    }


@app.post("/api/gateway/flush")
def flush_gateway(eid: Optional[str] = None) -> Dict[str, Any]:
    res = store.flush_gateway_queue(target_id=eid)
    return {
        **res,
        "deduplicated_retries": store.get_meta_int("deduplicated_retries", 0),
    }


@app.get("/api/profile")
def get_profile_bundle() -> Dict[str, Any]:
    return {
        "profile": store.get_profile(),
        "versions": store.get_profile_versions(),
        "feedback_logs": store.get_feedback_logs(),
        "confirmed_templates_count": len(store.get_confirmed_fall_templates()),
        "feature_names": v.FEATURE_NAMES,
    }


@app.post("/api/profile/calibrate")
def calibrate_profile(req: CalibrateRequest) -> Dict[str, Any]:
    cur = store.get_profile()
    cal = v.run_calibration_session(samples_per_activity=req.samples_per_activity)
    params = v.VerificationParams(**{**cur["params"], "delta_0": cal["delta_0"]})
    updated = store.save_new_profile_version(
        mu=cal["mu"],
        cov=cal["cov"],
        params=params,
        action="guided_calibration",
        calibrated=True,
        sample_count=cal["sample_count"],
        notes=f"Guided glove calibration ({cal['sample_count']} windows across 5 activities); delta_0={cal['delta_0']}",
        q_pass=True,
        q_reason="Guided baseline calibration session completed",
        g_pass=True,
        g_reason="Personal baseline initialized cleanly",
        sensitivity_after=1.0,
    )
    return {"calibration": cal, "profile": updated}


@app.post("/api/profile/params")
def update_params(req: ParamsUpdateRequest) -> Dict[str, Any]:
    cur = store.get_profile()
    new_params = v.VerificationParams(**req.model_dump())
    w1, w2, w3 = new_params.normalized_weights(include_personal=True)
    new_params.lambda_1 = round(w1, 3)
    new_params.lambda_2 = round(w2, 3)
    new_params.lambda_3 = round(w3, 3)

    templates = store.get_confirmed_fall_templates()
    est_sens = v._estimate_template_sensitivity(templates, cur["mu"], cur["cov"], new_params)
    updated = store.save_new_profile_version(
        mu=cur["mu"],
        cov=cur["cov"],
        params=new_params,
        action="manual_param_tuning",
        notes=f"Updated parameters: tau_c={new_params.tau_c}, tau_s={new_params.tau_s}, delta_0={new_params.delta_0}",
        q_pass=True,
        q_reason="Manual parameter adjustment",
        g_pass=est_sens >= new_params.sensitivity_floor,
        g_reason=f"Template sensitivity={est_sens:.2f} (floor={new_params.sensitivity_floor:.2f})",
        sensitivity_after=est_sens,
    )
    return {"profile": updated, "estimated_sensitivity": round(est_sens, 3)}


@app.post("/api/profile/revert/{version}")
def revert_profile(version: int) -> Dict[str, Any]:
    updated = store.revert_profile_to_version(version)
    if not updated:
        raise HTTPException(404, f"Profile version v{version} not found")
    return {"profile": updated, "versions": store.get_profile_versions()}


@app.post("/api/evaluate/synthetic")
def evaluate_synthetic(req: EvalRequest) -> Dict[str, Any]:
    profile = store.get_profile()
    params = v.VerificationParams(**profile["params"])
    return v.run_synthetic_evaluation(
        mu=profile["mu"],
        cov=profile["cov"],
        params=params,
        n_per_scenario=req.n_per_scenario,
        seed=req.seed,
    )


@app.post("/api/simulate/{kind}")
def legacy_simulate(kind: Literal["fall", "normal", "sos", "cancel"]) -> Dict[str, Any]:
    """Legacy convenience endpoint preserved for backward compatibility."""
    scenario_map = {"fall": "fall_hard", "normal": "walk", "sos": "sos", "cancel": "fall_hard"}
    sim = simulate_glove(SimulateGloveRequest(scenario=scenario_map[kind], config_mode="C4"))
    if kind == "sos":
        ev = sim["immediate_delivery"]["event"]
        return {"escalated": True, "event": ev}
    if kind == "normal":
        return {"escalated": False, "score": sim["pipeline"]["S_t"]}
    resolved = resolve_glove_warning(
        ResolveGloveRequest(
            event_id=sim["event_id"],
            timestamp=sim["timestamp"],
            action="cancel" if kind == "cancel" else "escalate",
            source="auto",
            score=sim["pipeline"]["S_t"],
            p_t=sim["pipeline"]["p_t"],
            d_t=sim["pipeline"]["d_t"],
            inactivity=sim["pipeline"]["inactivity"]["I_t"],
            shock_peak_g=sim["pipeline"]["shock_observer"]["peak_g"],
            config_mode="C4",
            features=sim["pipeline"]["feature_vector"],
        )
    )
    return {"escalated": kind == "fall", "event": resolved.get("event")}


app.mount("/", StaticFiles(directory="static", html=True), name="static")

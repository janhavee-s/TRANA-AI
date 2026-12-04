"""SQLite persistence, schema migration, profile versioning, and offline gateway queue."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import sqlite3
from typing import Any, Dict, Iterator, List, Optional
import verification as v

DEFAULT_DB_PATH = "events.db"

EVENT_EXTRA_COLUMNS = {
    "p_t": "REAL",
    "d_t": "REAL",
    "inactivity": "INTEGER",
    "shock_peak_g": "REAL",
    "config_mode": "TEXT DEFAULT 'C4'",
    "location_accuracy_m": "REAL",
    "location_age_s": "INTEGER",
    "outcome": "TEXT DEFAULT 'pending'",
    "delivery_attempts": "INTEGER DEFAULT 1",
    "acknowledged_at": "TEXT",
    "caregiver_note": "TEXT",
    "features_json": "TEXT",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Storage:
    """Thread-safe per-call SQLite manager for Trana AI."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS events(
                    id TEXT PRIMARY KEY,
                    time TEXT,
                    source TEXT,
                    score REAL,
                    location_status TEXT,
                    lat REAL,
                    lon REAL,
                    state TEXT
                )"""
            )
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(events)").fetchall()
            }
            for col, col_def in EVENT_EXTRA_COLUMNS.items():
                if col not in existing_cols:
                    conn.execute(f"ALTER TABLE events ADD COLUMN {col} {col_def}")

            conn.execute(
                """CREATE TABLE IF NOT EXISTS profiles(
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    wearer_name TEXT,
                    glove_hand TEXT,
                    version INTEGER,
                    mu_json TEXT,
                    cov_json TEXT,
                    params_json TEXT,
                    calibrated INTEGER,
                    sample_count INTEGER,
                    updated_at TEXT
                )"""
            )

            conn.execute(
                """CREATE TABLE IF NOT EXISTS profile_versions(
                    version INTEGER PRIMARY KEY,
                    created_at TEXT,
                    action TEXT,
                    trigger_event_id TEXT,
                    mu_json TEXT,
                    cov_json TEXT,
                    params_json TEXT,
                    q_pass INTEGER,
                    q_reason TEXT,
                    g_pass INTEGER,
                    g_reason TEXT,
                    sensitivity_after REAL,
                    notes TEXT
                )"""
            )

            conn.execute(
                """CREATE TABLE IF NOT EXISTS feedback_logs(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT,
                    outcome TEXT,
                    q_pass INTEGER,
                    q_reason TEXT,
                    g_pass INTEGER,
                    g_reason TEXT,
                    profile_updated INTEGER,
                    resulting_version INTEGER,
                    created_at TEXT
                )"""
            )

            conn.execute(
                """CREATE TABLE IF NOT EXISTS gateway_queue(
                    id TEXT PRIMARY KEY,
                    payload_json TEXT,
                    queued_at TEXT,
                    attempts INTEGER,
                    last_error TEXT,
                    status TEXT
                )"""
            )

            conn.execute(
                """CREATE TABLE IF NOT EXISTS confirmed_fall_templates(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT,
                    features_json TEXT,
                    created_at TEXT
                )"""
            )

            conn.execute(
                """CREATE TABLE IF NOT EXISTS system_meta(
                    key TEXT PRIMARY KEY,
                    value TEXT
                )"""
            )

            # Seed default profile if missing
            if not conn.execute("SELECT 1 FROM profiles WHERE id=1").fetchone():
                mu, cov, delta_0 = v.default_uncalibrated_baseline()
                params = v.VerificationParams(delta_0=delta_0)
                now = utc_now()
                conn.execute(
                    "INSERT INTO profiles VALUES(1,?,?,?,?,?,?,?,?,?)",
                    (
                        "Wearer 01 (Demo)",
                        "Right Hand Glove",
                        1,
                        json.dumps(mu),
                        json.dumps(cov),
                        json.dumps(params.to_dict()),
                        0,
                        0,
                        now,
                    ),
                )
                conn.execute(
                    "INSERT INTO profile_versions VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        1,
                        now,
                        "initial_default",
                        None,
                        json.dumps(mu),
                        json.dumps(cov),
                        json.dumps(params.to_dict()),
                        1,
                        "Initial generic baseline prior to guided calibration",
                        1,
                        "Default safety threshold verified",
                        1.0,
                        "Baseline v1 (uncalibrated generic fallback)",
                    ),
                )

            # Seed confirmed fall templates for Safety Gate G(e) if empty
            if conn.execute("SELECT COUNT(*) FROM confirmed_fall_templates").fetchone()[0] == 0:
                now = utc_now()
                for idx, sc in enumerate(["fall_hard", "fall_hard", "fall_hard", "fall_slow", "fall_slow"]):
                    win = v.generate_glove_imu_window(sc, seed=500 + idx)
                    feats = [round(float(x), 4) for x in v.extract_features(win)]
                    conn.execute(
                        "INSERT INTO confirmed_fall_templates(source, features_json, created_at) VALUES(?,?,?)",
                        (f"seed:{sc}", json.dumps(feats), now),
                    )

            if not conn.execute("SELECT 1 FROM system_meta WHERE key='deduplicated_retries'").fetchone():
                conn.execute("INSERT INTO system_meta VALUES('deduplicated_retries', '0')")

    def get_meta_int(self, key: str, default: int = 0) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM system_meta WHERE key=?", (key,)).fetchone()
            return int(row["value"]) if row else default

    def list_events(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM events ORDER BY time DESC").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                if d.get("features_json"):
                    try:
                        d["features"] = json.loads(d["features_json"])
                    except Exception:
                        d["features"] = None
                else:
                    d["features"] = None
                out.append(d)
            return out

    def get_event(self, eid: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM events WHERE id=?", (eid,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["features"] = json.loads(d["features_json"]) if d.get("features_json") else None
            return d

    def save_event_idempotent(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Insert event idempotently by event ID; track deduplicated retry hits."""
        with self._connect() as conn:
            existing = conn.execute("SELECT * FROM events WHERE id=?", (payload["id"],)).fetchone()
            if existing:
                conn.execute(
                    "UPDATE events SET delivery_attempts = COALESCE(delivery_attempts, 1) + 1 WHERE id=?",
                    (payload["id"],),
                )
                cur = conn.execute("SELECT value FROM system_meta WHERE key='deduplicated_retries'").fetchone()
                cnt = (int(cur["value"]) if cur else 0) + 1
                conn.execute(
                    "INSERT INTO system_meta(key, value) VALUES('deduplicated_retries', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (str(cnt),),
                )
                row = dict(conn.execute("SELECT * FROM events WHERE id=?", (payload["id"],)).fetchone())
                return {"event": row, "deduplicated": True}

            conn.execute(
                """INSERT INTO events(
                    id, time, source, score, location_status, lat, lon, state,
                    p_t, d_t, inactivity, shock_peak_g, config_mode,
                    location_accuracy_m, location_age_s, outcome,
                    delivery_attempts, acknowledged_at, caregiver_note, features_json
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    payload["id"],
                    payload["time"],
                    payload["source"],
                    payload.get("score"),
                    payload.get("location_status", "unavailable"),
                    payload.get("lat"),
                    payload.get("lon"),
                    payload.get("state", "active"),
                    payload.get("p_t"),
                    payload.get("d_t"),
                    payload.get("inactivity"),
                    payload.get("shock_peak_g"),
                    payload.get("config_mode", "C4"),
                    payload.get("location_accuracy_m"),
                    payload.get("location_age_s"),
                    payload.get("outcome", "pending"),
                    payload.get("delivery_attempts", 1),
                    payload.get("acknowledged_at"),
                    payload.get("caregiver_note"),
                    json.dumps(payload["features"]) if payload.get("features") else None,
                ),
            )
            row = dict(conn.execute("SELECT * FROM events WHERE id=?", (payload["id"],)).fetchone())
            return {"event": row, "deduplicated": False}

    def acknowledge_event(self, eid: str, note: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM events WHERE id=?", (eid,)).fetchone()
            if not row:
                return None
            now = utc_now()
            outcome = "confirmed" if row["outcome"] in (None, "pending") else row["outcome"]
            if row["state"] == "active":
                conn.execute(
                    "UPDATE events SET state='acknowledged', acknowledged_at=?, outcome=?, caregiver_note=COALESCE(?, caregiver_note) WHERE id=?",
                    (now, outcome, note, eid),
                )
            return dict(conn.execute("SELECT * FROM events WHERE id=?", (eid,)).fetchone())

    def update_event_outcome(self, eid: str, outcome: str, note: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM events WHERE id=?", (eid,)).fetchone()
            if not row:
                return None
            new_state = row["state"]
            ack_at = row["acknowledged_at"]
            if outcome in ("reviewed-fall", "reviewed-nonfall") and row["state"] == "active":
                new_state = "acknowledged"
                ack_at = utc_now()
            conn.execute(
                "UPDATE events SET outcome=?, state=?, acknowledged_at=?, caregiver_note=COALESCE(?, caregiver_note) WHERE id=?",
                (outcome, new_state, ack_at, note, eid),
            )
            return dict(conn.execute("SELECT * FROM events WHERE id=?", (eid,)).fetchone())

    def queue_gateway_event(self, payload: Dict[str, Any], error_msg: str = "Gateway offline / no internet") -> Dict[str, Any]:
        with self._connect() as conn:
            now = utc_now()
            existing = conn.execute("SELECT * FROM gateway_queue WHERE id=?", (payload["id"],)).fetchone()
            if existing:
                return dict(existing)
            conn.execute(
                "INSERT INTO gateway_queue(id, payload_json, queued_at, attempts, last_error, status) VALUES(?,?,?,?,?,?)",
                (payload["id"], json.dumps(payload), now, 1, error_msg, "queued"),
            )
            return dict(conn.execute("SELECT * FROM gateway_queue WHERE id=?", (payload["id"],)).fetchone())

    def list_gateway_queue(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM gateway_queue ORDER BY queued_at DESC").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["payload"] = json.loads(d["payload_json"])
                out.append(d)
            return out

    def flush_gateway_queue(self, target_id: Optional[str] = None) -> Dict[str, Any]:
        """Deliver queued events idempotently into the backend events table."""
        with self._connect() as conn:
            if target_id:
                rows = conn.execute(
                    "SELECT * FROM gateway_queue WHERE status='queued' AND id=?", (target_id,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM gateway_queue WHERE status='queued' ORDER BY queued_at ASC").fetchall()

        delivered = []
        deduplicated = 0
        for row in rows:
            payload = json.loads(row["payload_json"])
            attempts = int(row["attempts"]) + 1
            payload["delivery_attempts"] = attempts
            res = self.save_event_idempotent(payload)
            if res["deduplicated"]:
                deduplicated += 1
            with self._connect() as conn:
                conn.execute(
                    "UPDATE gateway_queue SET attempts=?, status='delivered', last_error=NULL WHERE id=?",
                    (attempts, row["id"]),
                )
            delivered.append(res["event"])

        return {"delivered_count": len(delivered), "deduplicated_count": deduplicated, "events": delivered}

    def retry_stored_event_duplicate_test(self, eid: str) -> Optional[Dict[str, Any]]:
        """Explicitly replay an already-saved event payload to demonstrate idempotent retry."""
        ev = self.get_event(eid)
        if not ev:
            return None
        return self.save_event_idempotent(ev)

    def get_profile(self) -> Dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM profiles WHERE id=1").fetchone()
            d = dict(row)
            d["mu"] = json.loads(d.pop("mu_json"))
            d["cov"] = json.loads(d.pop("cov_json"))
            d["params"] = json.loads(d.pop("params_json"))
            d["calibrated"] = bool(d["calibrated"])
            return d

    def get_profile_versions(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM profile_versions ORDER BY version DESC").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["params"] = json.loads(d.pop("params_json"))
                d.pop("mu_json", None)
                d.pop("cov_json", None)
                d["q_pass"] = bool(d["q_pass"])
                d["g_pass"] = bool(d["g_pass"])
                out.append(d)
            return out

    def get_feedback_logs(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM feedback_logs ORDER BY id DESC LIMIT 40").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["q_pass"] = bool(d["q_pass"])
                d["g_pass"] = bool(d["g_pass"])
                d["profile_updated"] = bool(d["profile_updated"])
                out.append(d)
            return out

    def get_confirmed_fall_templates(self) -> List[List[float]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT features_json FROM confirmed_fall_templates").fetchall()
            return [json.loads(r["features_json"]) for r in rows]

    def add_confirmed_fall_template(self, source: str, features: List[float]) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO confirmed_fall_templates(source, features_json, created_at) VALUES(?,?,?)",
                (source, json.dumps([round(float(x), 4) for x in features]), utc_now()),
            )

    def get_cancellation_feature_vectors(self) -> List[List[float]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT features_json FROM events WHERE outcome='cancelled' AND features_json IS NOT NULL"
            ).fetchall()
            return [json.loads(r["features_json"]) for r in rows]

    def save_new_profile_version(
        self,
        mu: List[float],
        cov: List[List[float]],
        params: v.VerificationParams,
        action: str,
        notes: str,
        trigger_event_id: Optional[str] = None,
        calibrated: Optional[bool] = None,
        sample_count: Optional[int] = None,
        q_pass: bool = True,
        q_reason: str = "",
        g_pass: bool = True,
        g_reason: str = "",
        sensitivity_after: float = 1.0,
    ) -> Dict[str, Any]:
        with self._connect() as conn:
            cur = conn.execute("SELECT * FROM profiles WHERE id=1").fetchone()
            new_ver = int(cur["version"]) + 1
            now = utc_now()
            cal_val = int(calibrated) if calibrated is not None else int(cur["calibrated"])
            samp_val = int(sample_count) if sample_count is not None else int(cur["sample_count"])

            conn.execute(
                """UPDATE profiles SET version=?, mu_json=?, cov_json=?, params_json=?,
                   calibrated=?, sample_count=?, updated_at=? WHERE id=1""",
                (
                    new_ver,
                    json.dumps(mu),
                    json.dumps(cov),
                    json.dumps(params.to_dict()),
                    cal_val,
                    samp_val,
                    now,
                ),
            )
            conn.execute(
                "INSERT INTO profile_versions VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    new_ver,
                    now,
                    action,
                    trigger_event_id,
                    json.dumps(mu),
                    json.dumps(cov),
                    json.dumps(params.to_dict()),
                    int(q_pass),
                    q_reason,
                    int(g_pass),
                    g_reason,
                    round(float(sensitivity_after), 3),
                    notes,
                ),
            )
        return self.get_profile()

    def log_feedback_decision(
        self,
        event_id: str,
        outcome: str,
        gate_report: Dict[str, Any],
        resulting_version: int,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO feedback_logs(
                    event_id, outcome, q_pass, q_reason, g_pass, g_reason,
                    profile_updated, resulting_version, created_at
                ) VALUES(?,?,?,?,?,?,?,?,?)""",
                (
                    event_id,
                    outcome,
                    int(gate_report["q_pass"]),
                    gate_report["q_reason"],
                    int(gate_report["g_pass"]),
                    gate_report["g_reason"],
                    int(gate_report["applied"]),
                    resulting_version,
                    utc_now(),
                ),
            )

    def promote_to_sos(self, eid: str, loc_payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Promote a recently cancelled/active event to Manual SOS if SOS was pressed near timer expiry."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM events WHERE id=?", (eid,)).fetchone()
            if not row:
                return None
            conn.execute(
                """UPDATE events SET source='sos', score=NULL, state='active', outcome='pending',
                   location_status=?, lat=?, lon=?, location_accuracy_m=?, location_age_s=?,
                   delivery_attempts = COALESCE(delivery_attempts, 1) + 1
                   WHERE id=?""",
                (
                    loc_payload.get("location_status", "unavailable"),
                    loc_payload.get("lat"),
                    loc_payload.get("lon"),
                    loc_payload.get("location_accuracy_m"),
                    loc_payload.get("location_age_s"),
                    eid,
                ),
            )
            return dict(conn.execute("SELECT * FROM events WHERE id=?", (eid,)).fetchone())

    def clear_demo_history(self) -> None:
        """Clear simulated events, gateway queue, and feedback logs while keeping profile calibration."""
        with self._connect() as conn:
            conn.execute("DELETE FROM events")
            conn.execute("DELETE FROM gateway_queue")
            conn.execute("DELETE FROM feedback_logs")
            conn.execute(
                "INSERT INTO system_meta(key, value) VALUES('deduplicated_retries', '0') "
                "ON CONFLICT(key) DO UPDATE SET value='0'"
            )

    def revert_profile_to_version(self, target_version: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            target = conn.execute(
                "SELECT * FROM profile_versions WHERE version=?", (target_version,)
            ).fetchone()
            if not target:
                return None
            mu = json.loads(target["mu_json"])
            cov = json.loads(target["cov_json"])
            params = v.VerificationParams(**json.loads(target["params_json"]))

        is_default = target["action"] == "initial_default"
        return self.save_new_profile_version(
            mu=mu,
            cov=cov,
            params=params,
            action=f"revert_to_v{target_version}",
            notes=f"Reverted personal profile parameters to v{target_version}",
            calibrated=False if is_default else None,
            sample_count=0 if is_default else None,
            q_pass=True,
            q_reason="Manual reversible rollback requested",
            g_pass=True,
            g_reason="Target snapshot previously validated",
            sensitivity_after=float(target["sensitivity_after"] or 1.0),
        )

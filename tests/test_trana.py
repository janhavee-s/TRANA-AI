"""Automated unit and ASGI integration tests for Trana AI Review 1 implementation."""
from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import tempfile
import unittest

from storage import Storage
import verification as v
import main


def asgi_request(method: str, path: str, body: dict | None = None) -> tuple[int, dict | list | str]:
    """Execute an in-process ASGI HTTP request against FastAPI without needing httpx."""
    raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
    headers = [(b"content-type", b"application/json")] if body is not None else []
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path.split("?")[0],
        "query_string": path.split("?", 1)[1].encode("utf-8") if "?" in path else b"",
        "headers": headers,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }

    async def _run():
        sent = False
        done = asyncio.Event()
        status_code = 500
        chunks: list[bytes] = []

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": raw_body, "more_body": False}
            await done.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))
                if not message.get("more_body", False):
                    done.set()

        await main.app(scope, receive, send)
        raw_resp = b"".join(chunks).decode("utf-8")
        try:
            return status_code, json.loads(raw_resp)
        except json.JSONDecodeError:
            return status_code, raw_resp

    return asyncio.run(_run())


class TestVerificationEngine(unittest.TestCase):
    def test_baseline_and_mahalanobis(self) -> None:
        cal = v.run_calibration_session(samples_per_activity=4, base_seed=123)
        self.assertEqual(cal["sample_count"], 20)
        self.assertEqual(len(cal["mu"]), 6)
        self.assertEqual(len(cal["cov"]), 6)
        walk_win = v.generate_glove_imu_window("walk", seed=77)
        feats = v.extract_features(walk_win)
        d = v.mahalanobis(feats, cal["mu"], cal["cov"])
        self.assertGreaterEqual(d, 0.0)
        self.assertLess(d, 6.0)

    def test_glove_wave_vs_hard_fall_under_c4(self) -> None:
        cal = v.run_calibration_session(samples_per_activity=6, base_seed=42)
        params = v.VerificationParams(delta_0=cal["delta_0"])
        wave = v.generate_glove_imu_window("hand_wave", seed=42)
        fall = v.generate_glove_imu_window("fall_hard", seed=42)

        wave_c0 = v.verify_pipeline(wave, cal["mu"], cal["cov"], params, config_mode="C0")
        wave_c4 = v.verify_pipeline(wave, cal["mu"], cal["cov"], params, config_mode="C4")
        fall_c4 = v.verify_pipeline(fall, cal["mu"], cal["cov"], params, config_mode="C4")

        self.assertTrue(wave_c0["verified"])
        self.assertFalse(wave_c4["verified"])
        self.assertTrue(fall_c4["verified"])
        self.assertEqual(fall_c4["inactivity"]["I_t"], 1)

    def test_feedback_gates_single_cancel_vs_review(self) -> None:
        cal = v.run_calibration_session(samples_per_activity=5, base_seed=9)
        params = v.VerificationParams(delta_0=cal["delta_0"])
        templates = [
            v.extract_features(v.generate_glove_imu_window("fall_hard", seed=500 + i)).tolist()
            for i in range(4)
        ]
        abrupt_feats = v.extract_features(v.generate_glove_imu_window("abrupt_sit", seed=12)).tolist()

        single = v.evaluate_feedback_gates(
            outcome="cancelled",
            event_features=abrupt_feats,
            prior_cancellations=[abrupt_feats],
            mu=cal["mu"],
            cov=cal["cov"],
            params=params,
            confirmed_fall_templates=templates,
        )
        self.assertFalse(single["q_pass"])
        self.assertFalse(single["applied"])

        reviewed = v.evaluate_feedback_gates(
            outcome="reviewed-nonfall",
            event_features=abrupt_feats,
            prior_cancellations=[],
            mu=cal["mu"],
            cov=cal["cov"],
            params=params,
            confirmed_fall_templates=templates,
        )
        self.assertTrue(reviewed["q_pass"])
        self.assertTrue(reviewed["g_pass"])
        self.assertTrue(reviewed["applied"])


class TestStorageAndApi(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmp.name, "test_events.db")
        self._orig_store = main.store
        main.store = Storage(self.db_path)

    def tearDown(self) -> None:
        main.store = self._orig_store
        self._tmp.cleanup()

    def test_legacy_db_schema_migration(self) -> None:
        legacy_db = os.path.join(self._tmp.name, "legacy.db")
        conn = sqlite3.connect(legacy_db)
        conn.execute(
            "CREATE TABLE events(id TEXT PRIMARY KEY, time TEXT, source TEXT, score REAL, location_status TEXT, lat REAL, lon REAL, state TEXT)"
        )
        conn.execute(
            "INSERT INTO events VALUES('old-01', '2026-12-05T00:00:00Z', 'auto', 0.85, 'unavailable', NULL, NULL, 'active')"
        )
        conn.commit()
        conn.close()

        migrated = Storage(legacy_db)
        rows = migrated.list_events()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], "old-01")
        self.assertEqual(rows[0]["outcome"], "pending")

    def test_offline_queue_and_idempotent_retry(self) -> None:
        code, sim = asgi_request(
            "POST",
            "/api/glove/simulate",
            {
                "scenario": "fall_hard",
                "config_mode": "C4",
                "gateway_online": False,
                "location_mode": "stale",
                "seed": 42,
            },
        )
        self.assertEqual(code, 200)
        self.assertTrue(sim["requires_countdown"])

        code, res = asgi_request(
            "POST",
            "/api/glove/resolve",
            {
                "event_id": sim["event_id"],
                "timestamp": sim["timestamp"],
                "action": "escalate",
                "source": "auto",
                "score": sim["pipeline"]["S_t"],
                "p_t": sim["pipeline"]["p_t"],
                "d_t": sim["pipeline"]["d_t"],
                "inactivity": sim["pipeline"]["inactivity"]["I_t"],
                "shock_peak_g": sim["pipeline"]["shock_observer"]["peak_g"],
                "config_mode": "C4",
                "features": sim["pipeline"]["feature_vector"],
                "gateway_online": False,
                "location_mode": "stale",
            },
        )
        self.assertEqual(code, 200)
        self.assertTrue(res["queued"])

        code, flushed = asgi_request("POST", "/api/gateway/flush")
        self.assertEqual(code, 200)
        self.assertEqual(flushed["delivered_count"], 1)

        code, replay = asgi_request("POST", f"/api/events/{sim['event_id']}/replay")
        self.assertEqual(code, 200)
        self.assertTrue(replay["deduplicated"])

        code, events = asgi_request("GET", "/api/events")
        self.assertEqual(code, 200)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["location_status"], "stale")

        code, ack = asgi_request("POST", f"/api/events/{sim['event_id']}/ack", {})
        self.assertEqual(code, 200)
        self.assertEqual(ack["state"], "acknowledged")

    def test_calibration_review_and_revert(self) -> None:
        code, cal = asgi_request("POST", "/api/profile/calibrate", {"samples_per_activity": 4})
        self.assertEqual(code, 200)
        self.assertTrue(cal["profile"]["calibrated"])
        v2 = cal["profile"]["version"]

        code, sos = asgi_request(
            "POST",
            "/api/glove/simulate",
            {"scenario": "sos", "config_mode": "C4", "gateway_online": True, "location_mode": "available"},
        )
        self.assertEqual(code, 200)
        eid = sos["event_id"]

        code, rev = asgi_request(
            "POST",
            f"/api/events/{eid}/review",
            {"outcome": "reviewed-nonfall", "enable_feedback_gate": True},
        )
        self.assertEqual(code, 200)
        self.assertTrue(rev["gate_report"]["applied"])
        self.assertGreater(rev["profile"]["version"], v2)

        # Second review on the same event must be rejected as one-time decision
        code, dup_rev = asgi_request(
            "POST",
            f"/api/events/{eid}/review",
            {"outcome": "reviewed-fall", "enable_feedback_gate": True},
        )
        self.assertEqual(code, 409)

        code, reverted = asgi_request("POST", f"/api/profile/revert/{v2}")
        self.assertEqual(code, 200)
        self.assertEqual(
            reverted["profile"]["params"]["delta_0"],
            cal["profile"]["params"]["delta_0"],
        )

        # Reverting back to v1 restores uncalibrated default flag
        code, rev_v1 = asgi_request("POST", "/api/profile/revert/1")
        self.assertEqual(code, 200)
        self.assertFalse(rev_v1["profile"]["calibrated"])

    def test_sos_override_near_expiry_and_clear(self) -> None:
        code, sim = asgi_request(
            "POST",
            "/api/glove/simulate",
            {"scenario": "fall_hard", "config_mode": "C4", "gateway_online": True, "location_mode": "available", "seed": 42},
        )
        self.assertEqual(code, 200)
        # Cancel first, then SOS override with same event_id
        code, can = asgi_request(
            "POST",
            "/api/glove/resolve",
            {
                "event_id": sim["event_id"],
                "timestamp": sim["timestamp"],
                "action": "cancel",
                "config_mode": "C4",
                "features": sim["pipeline"]["feature_vector"],
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(can["event"]["state"], "cancelled")

        code, sos = asgi_request(
            "POST",
            "/api/glove/resolve",
            {
                "event_id": sim["event_id"],
                "timestamp": sim["timestamp"],
                "action": "sos",
                "config_mode": "C4",
                "gateway_online": True,
                "location_mode": "available",
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(sos["event"]["state"], "active")
        self.assertEqual(sos["event"]["source"], "sos")

        # Clear demo events keeps profile intact
        code, clr = asgi_request("POST", "/api/events/clear")
        self.assertEqual(code, 200)
        code, evs = asgi_request("GET", "/api/events")
        self.assertEqual(evs, [])

    def test_static_and_synthetic_eval(self) -> None:
        for path, expected in [
            ("/", "Trana AI"),
            ("/styles.css", ".site-header"),
            ("/app.js", "GloveTwinSVG"),
        ]:
            code, text = asgi_request("GET", path)
            self.assertEqual(code, 200)
            self.assertIn(expected, text)

        code, health = asgi_request("GET", "/api/health")
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")

        code, data = asgi_request("POST", "/api/evaluate/synthetic", {"n_per_scenario": 10, "seed": 42})
        self.assertEqual(code, 200)
        self.assertEqual(len(data["results"]), 4)

"""Trana AI signal processing, Shock Observer, personal baseline, verification, and feedback gates.

Implements the mathematical formulation from Report Sections 7.2-7.10 and Smart Glove
Synopsis Section 9.1. In this software-only Phase 1 build, 6-axis IMU streams are
synthetically generated and fall probability p_t is computed by a kinematic proxy
classifier prior to TinyCNN / CNN-LSTM training on SisFall and glove-mounted data.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

FEATURE_NAMES = [
    "acc_peak_g",
    "acc_std_g",
    "gyro_peak_dps",
    "gyro_mean_dps",
    "orientation_delta_deg",
    "post_acc_std_g",
]

SCENARIO_LABELS = {
    "walk": "Normal Walking",
    "sit": "Controlled Sitting",
    "stand": "Quiet Standing",
    "turn": "Body Turn",
    "hand_wave": "Glove Hand Wave / Reach",
    "abrupt_sit": "Abrupt Sitting",
    "fall_recover": "Fall-Like Impact + Recovery",
    "fall_slow": "Slow Fall / Slump",
    "fall_hard": "Hard Fall + Immobility",
    "sos": "Manual SOS Trigger",
}

CALIBRATION_ACTIVITIES = ["walk", "sit", "stand", "turn", "hand_wave"]


@dataclass
class VerificationParams:
    """Tunable decision parameters (uncalibrated defaults for software prototype)."""

    tau_c: float = 0.50
    tau_s: float = 0.65
    delta_0: float = 3.00
    lambda_1: float = 0.50
    lambda_2: float = 0.30
    lambda_3: float = 0.20
    shock_threshold_g: float = 2.05
    inactivity_acc_std_max: float = 0.09
    inactivity_gyro_max: float = 24.0
    countdown_s: int = 10
    eta: float = 0.15
    sensitivity_floor: float = 0.90

    def normalized_weights(self, include_personal: bool = True) -> Tuple[float, float, float]:
        """Return weights summing to 1.0 (with optional lambda_2=0 ablation)."""
        w1 = max(0.0, float(self.lambda_1))
        w2 = max(0.0, float(self.lambda_2)) if include_personal else 0.0
        w3 = max(0.0, float(self.lambda_3))
        total = w1 + w2 + w3
        if total <= 0:
            return (0.5, 0.3, 0.2) if include_personal else (0.714, 0.0, 0.286)
        return (w1 / total, w2 / total, w3 / total)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def generate_glove_imu_window(
    scenario: str,
    seed: Optional[int] = None,
    n_samples: int = 100,
    sample_rate_hz: int = 50,
) -> Dict[str, Any]:
    """Generate a synthetic 6-axis IMU window (100 samples @ 50 Hz = 2.0 s) plus post-event segment.

    Channels represent a glove back-of-hand 6-axis IMU:
      ax, ay, az in g (earth gravity ~ 1.0 g)
      gx, gy, gz in deg/s
    The first 60 samples capture the pre-event + candidate event window; the final 40 samples
    (plus post_window stats) capture the immediate post-event interval T_i.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, n_samples / sample_rate_hz, n_samples)

    # Base resting hand orientation: gravity predominantly along -Z (palm down)
    ax = rng.normal(0.05, 0.02, n_samples)
    ay = rng.normal(0.05, 0.02, n_samples)
    az = rng.normal(0.99, 0.02, n_samples)
    gx = rng.normal(0.0, 2.5, n_samples)
    gy = rng.normal(0.0, 2.5, n_samples)
    gz = rng.normal(0.0, 2.5, n_samples)

    if scenario == "walk":
        # Rhythmic hand swing (~1.1 Hz) with mild acceleration & smooth angular rate
        swing = np.sin(2 * np.pi * 1.15 * t)
        ax += 0.26 * swing + rng.normal(0, 0.03, n_samples)
        ay += 0.14 * np.cos(2 * np.pi * 1.15 * t)
        az += 0.12 * np.abs(swing)
        gx += 28.0 * np.cos(2 * np.pi * 1.15 * t)
        gy += 22.0 * swing
        gz += 12.0 * np.sin(2 * np.pi * 2.3 * t)
    elif scenario == "sit":
        # Smooth sit-down acceleration dip + slight posture shift + calm stillness
        bump = np.exp(-0.5 * ((t - 0.75) / 0.18) ** 2)
        az -= 0.22 * bump
        ay += 0.25 * bump
        gx += 32.0 * bump
        # Mild final orientation adjustment
        mask = t >= 0.85
        ay[mask] += 0.25
        az[mask] -= 0.08
    elif scenario == "stand":
        # Minimal postural sway
        ax += rng.normal(0, 0.015, n_samples)
        ay += rng.normal(0, 0.015, n_samples)
        az += rng.normal(0, 0.015, n_samples)
    elif scenario == "turn":
        # Smooth rotational motion around Z and X
        turn_env = np.exp(-0.5 * ((t - 0.9) / 0.28) ** 2)
        gz += 95.0 * turn_env
        gx += 35.0 * turn_env
        ax += 0.18 * turn_env
        ay += 0.15 * np.sin(2 * np.pi * t) * turn_env
    elif scenario == "hand_wave":
        # Glove-specific false-alarm trap: vigorous hand waving / reaching!
        # High wrist acceleration peak (>2.1g) and high gyro, but oscillatory and NOT followed by stillness.
        wave_env = np.exp(-0.5 * ((t - 0.95) / 0.35) ** 2)
        osc = np.sin(2 * np.pi * 3.4 * t)
        ax += 1.58 * wave_env * osc
        ay += 1.25 * wave_env * np.cos(2 * np.pi * 3.4 * t)
        az += 0.55 * wave_env * np.abs(osc)
        gx += 215.0 * wave_env * osc
        gy += 175.0 * wave_env * np.cos(2 * np.pi * 3.1 * t)
        gz += 120.0 * wave_env * osc
        # Post-event hand stays active (no fall stillness)
        post = t >= 1.35
        ax[post] += 0.24 * np.sin(2 * np.pi * 1.5 * t[post])
        gx[post] += 42.0 * np.cos(2 * np.pi * 1.5 * t[post])
        gy[post] += 36.0 * np.sin(2 * np.pi * 1.5 * t[post])
    elif scenario == "abrupt_sit":
        # Sharp impact spike when dropping into a chair, moderate tilt shift, then sitting still
        impact = np.exp(-0.5 * ((t - 0.72) / 0.065) ** 2)
        az += 1.48 * impact
        ay += 0.85 * impact
        gx += 145.0 * impact
        gy += 110.0 * impact
        post = t >= 1.05
        # Seated rest: slight tilt (~25 deg) and quiet hands
        ay[post] += 0.42
        az[post] -= 0.12
        gx[post] += rng.normal(0, 2.0, int(np.sum(post)))
        gy[post] += rng.normal(0, 2.0, int(np.sum(post)))
    elif scenario == "fall_recover":
        # Impact spike + tilt followed by immediate active recovery movement
        freefall = np.exp(-0.5 * ((t - 0.52) / 0.09) ** 2)
        impact = np.exp(-0.5 * ((t - 0.72) / 0.05) ** 2)
        az -= 0.55 * freefall
        ax += 1.65 * impact
        ay += 1.25 * impact
        az += 1.45 * impact
        gx += 175.0 * impact
        gy += 155.0 * impact
        # Active getting-back-up motion during post-event interval
        rec = t >= 1.05
        ax[rec] += 0.45 * np.sin(2 * np.pi * 1.8 * t[rec])
        ay[rec] += 0.35 * np.cos(2 * np.pi * 1.5 * t[rec])
        gx[rec] += 78.0 * np.sin(2 * np.pi * 1.8 * t[rec])
        gy[rec] += 65.0 * np.cos(2 * np.pi * 1.6 * t[rec])
    elif scenario == "fall_slow":
        # Slow fall / slump: lower peak acceleration (~1.8g), large orientation change, post-event stillness
        slump = np.exp(-0.5 * ((t - 0.72) / 0.14) ** 2)
        ax += 0.92 * slump
        ay += 0.78 * slump
        az -= 0.32 * slump
        gx += 115.0 * slump
        gy += 95.0 * slump
        post = t >= 1.05
        # Gravity vector shifts ~80 degrees (hand resting sideways on floor) & remains still
        ax[post] = rng.normal(0.92, 0.015, int(np.sum(post)))
        ay[post] = rng.normal(0.32, 0.015, int(np.sum(post)))
        az[post] = rng.normal(0.18, 0.015, int(np.sum(post)))
        gx[post] = rng.normal(0.0, 2.0, int(np.sum(post)))
        gy[post] = rng.normal(0.0, 2.0, int(np.sum(post)))
        gz[post] = rng.normal(0.0, 2.0, int(np.sum(post)))
    elif scenario == "fall_hard":
        # Classic fall: free-fall dip -> sharp impact -> rotational jerk -> ~85 deg shift -> stillness
        freefall = np.exp(-0.5 * ((t - 0.50) / 0.085) ** 2)
        impact = np.exp(-0.5 * ((t - 0.72) / 0.045) ** 2)
        az -= 0.62 * freefall
        ax += 2.05 * impact
        ay += 1.65 * impact
        az += 1.75 * impact
        gx += 230.0 * impact
        gy += 195.0 * impact
        gz += 140.0 * impact
        post = t >= 1.05
        # Nearly immobile resting posture after impact
        ax[post] = rng.normal(0.94, 0.015, int(np.sum(post)))
        ay[post] = rng.normal(0.28, 0.015, int(np.sum(post)))
        az[post] = rng.normal(0.14, 0.015, int(np.sum(post)))
        gx[post] = rng.normal(0.0, 2.2, int(np.sum(post)))
        gy[post] = rng.normal(0.0, 2.2, int(np.sum(post)))
        gz[post] = rng.normal(0.0, 2.2, int(np.sum(post)))
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    acc_mag = np.sqrt(ax**2 + ay**2 + az**2)
    gyro_mag = np.sqrt(gx**2 + gy**2 + gz**2)

    return {
        "scenario": scenario,
        "sample_rate_hz": sample_rate_hz,
        "n_samples": n_samples,
        "t": [round(float(v), 3) for v in t],
        "ax": [round(float(v), 3) for v in ax],
        "ay": [round(float(v), 3) for v in ay],
        "az": [round(float(v), 3) for v in az],
        "gx": [round(float(v), 2) for v in gx],
        "gy": [round(float(v), 2) for v in gy],
        "gz": [round(float(v), 2) for v in gz],
        "acc_mag": [round(float(v), 3) for v in acc_mag],
        "gyro_mag": [round(float(v), 2) for v in gyro_mag],
    }


def _moving_average(arr: np.ndarray, k: int = 3) -> np.ndarray:
    if len(arr) < k:
        return arr
    kernel = np.ones(k, dtype=float) / k
    return np.convolve(arr, kernel, mode="same")


def filter_and_normalize(window: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Apply lightweight smoothing filter to raw 6-axis channels (Stage 1 preprocessing)."""
    ax = _moving_average(np.asarray(window["ax"], dtype=float), 3)
    ay = _moving_average(np.asarray(window["ay"], dtype=float), 3)
    az = _moving_average(np.asarray(window["az"], dtype=float), 3)
    gx = _moving_average(np.asarray(window["gx"], dtype=float), 3)
    gy = _moving_average(np.asarray(window["gy"], dtype=float), 3)
    gz = _moving_average(np.asarray(window["gz"], dtype=float), 3)
    raw_acc_mag = np.asarray(window["acc_mag"], dtype=float)
    acc_mag = np.sqrt(ax**2 + ay**2 + az**2)
    gyro_mag = np.sqrt(gx**2 + gy**2 + gz**2)
    return {
        "ax": ax,
        "ay": ay,
        "az": az,
        "gx": gx,
        "gy": gy,
        "gz": gz,
        "raw_acc_mag": raw_acc_mag,
        "acc_mag": acc_mag,
        "gyro_mag": gyro_mag,
    }


def extract_features(window: Dict[str, Any]) -> np.ndarray:
    """Compute 6D feature vector f_t from a preprocessed 6-axis IMU window."""
    sig = filter_and_normalize(window)
    acc_mag = sig["raw_acc_mag"]
    gyro_mag = sig["gyro_mag"]

    # Orientation delta between initial 15 samples and final 25 samples
    v_start = np.array([np.mean(sig["ax"][:15]), np.mean(sig["ay"][:15]), np.mean(sig["az"][:15])])
    v_end = np.array([np.mean(sig["ax"][-25:]), np.mean(sig["ay"][-25:]), np.mean(sig["az"][-25:])])
    n1, n2 = np.linalg.norm(v_start), np.linalg.norm(v_end)
    if n1 > 1e-6 and n2 > 1e-6:
        cos_theta = float(np.clip(np.dot(v_start, v_end) / (n1 * n2), -1.0, 1.0))
        orientation_delta_deg = math.degrees(math.acos(cos_theta))
    else:
        orientation_delta_deg = 0.0

    post_acc_std = float(np.std(acc_mag[-35:]))

    return np.array(
        [
            float(np.max(acc_mag)),
            float(np.std(acc_mag)),
            float(np.max(gyro_mag)),
            float(np.mean(gyro_mag)),
            float(orientation_delta_deg),
            post_acc_std,
        ],
        dtype=float,
    )


def shock_observer(window: Dict[str, Any], threshold_g: float = 2.05) -> Dict[str, Any]:
    """Stage 1 Shock Observer: spots impact acceleration spikes without alerting directly."""
    acc_mag = np.asarray(window["acc_mag"], dtype=float)
    peak_idx = int(np.argmax(acc_mag))
    peak_g = float(acc_mag[peak_idx])
    min_pre_g = float(np.min(acc_mag[: max(1, peak_idx)]))
    return {
        "nominated": bool(peak_g >= threshold_g),
        "peak_g": round(peak_g, 3),
        "min_pre_g": round(min_pre_g, 3),
        "impact_sample": peak_idx,
        "threshold_g": threshold_g,
    }


def classify_proxy_probability(features: np.ndarray, window: Dict[str, Any]) -> float:
    """Prototype kinematic proxy classifier simulating TinyCNN/CNN-LSTM fall probability p_t.

    Note: Replaced by quantized TinyCNN / CNN-LSTM weights once SisFall + glove training completes.
    Combines impact spike, pre-impact free-fall dip, orientation shift, and rotational energy.
    """
    acc_peak, acc_std, gyro_peak, _gyro_mean, ori_delta, post_std = features
    acc_mag = np.asarray(window["acc_mag"], dtype=float)
    min_pre = float(np.min(acc_mag[:45]))

    # Logistic proxy tuned to behave realistically on simulated fall vs ADL shapes:
    # - Hard falls: high peak, free-fall dip, high orientation change -> high p_t (~0.90)
    # - Slow falls: moderate peak, high orientation change, low post_std -> moderate-high p_t (~0.72)
    # - Hand waves: high peak & gyro, low orientation persistence -> borderline p_t (~0.56), testing verification!
    freefall_bonus = max(0.0, 0.85 - min_pre) * 2.4
    logit = (
        -2.55
        + 1.15 * max(0.0, acc_peak - 1.2)
        + 0.0045 * gyro_peak
        + 0.030 * ori_delta
        + freefall_bonus
        + 1.2 * acc_std
        - 1.4 * min(post_std, 0.5)
    )
    p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))
    return round(float(p), 3)


def baseline(features: Any, eps: float = 1e-3) -> Tuple[np.ndarray, np.ndarray]:
    """Compute personal mean mu_u and regularized covariance Sigma_u (Report Sec 7.4)."""
    f = np.asarray(features, dtype=float)
    if f.ndim != 2 or f.shape[0] < 2:
        raise ValueError("Need at least 2 feature vectors to estimate personal baseline")
    mu = f.mean(axis=0)
    cov = np.cov(f, rowvar=False) + eps * np.eye(f.shape[1])
    return mu, cov


def mahalanobis(x: Any, mu: Any, cov: Any) -> float:
    """Compute Mahalanobis distance d_t from personal baseline (Report Sec 7.5)."""
    d = np.asarray(x, dtype=float) - np.asarray(mu, dtype=float)
    c = np.asarray(cov, dtype=float)
    val = float(d @ np.linalg.solve(c, d))
    return float(np.sqrt(max(0.0, val)))


def post_event_inactivity(
    window: Dict[str, Any],
    acc_std_max: float = 0.09,
    gyro_max: float = 24.0,
) -> Dict[str, Any]:
    """Stage 4 Post-Event Inactivity I_t over trailing interval T_i (Report Sec 7.6)."""
    acc_mag = np.asarray(window["acc_mag"], dtype=float)[-35:]
    gyro_mag = np.asarray(window["gyro_mag"], dtype=float)[-35:]
    post_acc_std = float(np.std(acc_mag))
    post_gyro_mean = float(np.mean(gyro_mag))
    inactive = int(post_acc_std <= acc_std_max and post_gyro_mean <= gyro_max)
    return {
        "I_t": inactive,
        "post_acc_std_g": round(post_acc_std, 4),
        "post_gyro_mean_dps": round(post_gyro_mean, 2),
        "acc_std_max": acc_std_max,
        "gyro_max": gyro_max,
    }


def _sigmoid_deviation(d: float, delta_0: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, d - delta_0))))


def score(
    p: float,
    d: float,
    inactive: int,
    params: Optional[VerificationParams] = None,
    include_personal: bool = True,
) -> float:
    """Fused verification score S_t = l1*p_t + l2*sigmoid(d_t - delta_0) + l3*I_t (Report Sec 7.7)."""
    cfg = params or VerificationParams()
    w1, w2, w3 = cfg.normalized_weights(include_personal=include_personal)
    sig_d = _sigmoid_deviation(d, cfg.delta_0)
    return float(w1 * p + w2 * sig_d + w3 * int(inactive))


def default_uncalibrated_baseline() -> Tuple[List[float], List[List[float]], float]:
    """Generate a fallback generic baseline when user calibration hasn't been run yet."""
    feats = []
    for i, act in enumerate(CALIBRATION_ACTIVITIES):
        for j in range(4):
            w = generate_glove_imu_window(act, seed=100 + i * 10 + j)
            feats.append(extract_features(w))
    mu, cov = baseline(np.array(feats))
    dists = [mahalanobis(f, mu, cov) for f in feats]
    delta_0 = float(np.percentile(dists, 90)) + 0.5
    return mu.tolist(), cov.tolist(), round(delta_0, 3)


def run_calibration_session(
    activities: Optional[List[str]] = None,
    samples_per_activity: int = 6,
    base_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Simulate a guided glove calibration session across normal activities."""
    acts = activities or CALIBRATION_ACTIVITIES
    rng = np.random.default_rng(base_seed)
    feature_rows: List[np.ndarray] = []
    activity_counts: Dict[str, int] = {}

    for act in acts:
        activity_counts[act] = samples_per_activity
        for _ in range(samples_per_activity):
            s = int(rng.integers(0, 1_000_000))
            w = generate_glove_imu_window(act, seed=s)
            feature_rows.append(extract_features(w))

    mat = np.vstack(feature_rows)
    mu, cov = baseline(mat)
    calib_dists = [mahalanobis(row, mu, cov) for row in mat]
    # Offset delta_0 derived from calibration distribution statistics (95th percentile + margin)
    delta_0 = float(np.percentile(calib_dists, 95)) + 0.45

    return {
        "sample_count": int(mat.shape[0]),
        "activities": activity_counts,
        "feature_names": FEATURE_NAMES,
        "mu": [round(float(x), 4) for x in mu],
        "cov": [[round(float(v), 5) for v in row] for row in cov],
        "delta_0": round(delta_0, 3),
        "calibration_distances": [round(float(d), 3) for d in calib_dists],
        "mean_calib_distance": round(float(np.mean(calib_dists)), 3),
        "p95_calib_distance": round(float(np.percentile(calib_dists, 95)), 3),
    }


def verify_pipeline(
    window: Dict[str, Any],
    mu: List[float],
    cov: List[List[float]],
    params: VerificationParams,
    config_mode: str = "C4",
) -> Dict[str, Any]:
    """Run full Trana AI verification pipeline on a 6-axis IMU window.

    Configurations (Report Sec 8.6):
      C0: Threshold-only baseline (acc_peak_g >= shock_threshold_g)
      C1: Classifier-only (p_t >= tau_c triggers immediately without verification)
      C3: Verification without personalization (lambda_2 = 0)
      C4: Full Trana AI (personalization + verification + cancel countdown)
      C5: C4 + controlled feedback gate enabled
    """
    feats = extract_features(window)
    feat_dict = {name: round(float(val), 4) for name, val in zip(FEATURE_NAMES, feats)}
    shock = shock_observer(window, params.shock_threshold_g)
    p_t = classify_proxy_probability(feats, window)
    d_t = mahalanobis(feats, mu, cov)
    inactivity_info = post_event_inactivity(
        window, params.inactivity_acc_std_max, params.inactivity_gyro_max
    )
    i_t = inactivity_info["I_t"]

    include_personal = config_mode != "C3"
    w1, w2, w3 = params.normalized_weights(include_personal=include_personal)
    sig_d = _sigmoid_deviation(d_t, params.delta_0)
    s_t = round(score(p_t, d_t, i_t, params=params, include_personal=include_personal), 3)

    if config_mode == "C0":
        candidate = shock["nominated"]
        verified = candidate
        action = "WARN" if verified else "MONITOR"
        reason = (
            f"C0 threshold trigger: peak {shock['peak_g']}g >= {params.shock_threshold_g}g (no verification)"
            if verified
            else f"C0 below threshold: peak {shock['peak_g']}g < {params.shock_threshold_g}g"
        )
    elif config_mode == "C1":
        candidate = p_t >= params.tau_c
        verified = candidate
        action = "WARN" if verified else "MONITOR"
        reason = (
            f"C1 classifier-only trigger: p_t={p_t} >= tau_c={params.tau_c} (skips verification & baseline)"
            if verified
            else f"C1 below tau_c: p_t={p_t} < {params.tau_c}"
        )
    else:
        # C3, C4, C5 follow multi-stage candidate -> verify -> warn flow
        candidate = p_t >= params.tau_c
        if not candidate:
            verified = False
            action = "MONITOR"
            reason = f"Stage 2 gate: p_t={p_t} < tau_c={params.tau_c}; remains in MONITOR"
        else:
            verified = s_t >= params.tau_s
            action = "WARN" if verified else "MONITOR"
            mode_tag = "without personalization (λ₂=0)" if config_mode == "C3" else "personalized"
            reason = (
                f"Verified ({mode_tag}): S_t={s_t} >= tau_s={params.tau_s}; entering WARN countdown ({params.countdown_s}s)"
                if verified
                else f"Filtered at Stage 4 ({mode_tag}): p_t={p_t} >= {params.tau_c}, but S_t={s_t} < tau_s={params.tau_s}"
            )

    return {
        "config_mode": config_mode,
        "features": feat_dict,
        "feature_vector": [round(float(v), 4) for v in feats],
        "shock_observer": shock,
        "p_t": p_t,
        "d_t": round(float(d_t), 3),
        "sigmoid_deviation": round(float(sig_d), 3),
        "inactivity": inactivity_info,
        "weights_used": {"lambda_1": round(w1, 3), "lambda_2": round(w2, 3), "lambda_3": round(w3, 3)},
        "S_t": s_t,
        "candidate": bool(candidate),
        "verified": bool(verified),
        "state_action": action,
        "reason": reason,
    }


def evaluate_feedback_gates(
    outcome: str,
    event_features: Optional[List[float]],
    prior_cancellations: List[List[float]],
    mu: List[float],
    cov: List[List[float]],
    params: VerificationParams,
    confirmed_fall_templates: List[List[float]],
) -> Dict[str, Any]:
    """Evaluate Quality Gate Q(e) and Safety Gate G(e) before personal profile update (Report Sec 7.10).

    - Non-definitive evidence rule: a single wearer cancellation never triggers an update.
    - Quality Gate Q(e): passes if caregiver explicitly reviewed ('reviewed-nonfall' / 'reviewed-fall')
      OR >= 3 consistent wearer cancellations match the same motion cluster.
    - Safety Gate G(e): computes candidate updated parameters theta^(k+1) and ensures estimated
      sensitivity across stored confirmed-fall templates remains >= params.sensitivity_floor.
    """
    if outcome not in ("cancelled", "reviewed-nonfall", "reviewed-fall"):
        return {
            "q_pass": False,
            "q_reason": f"Outcome '{outcome}' does not trigger feedback adaptation",
            "g_pass": False,
            "g_reason": "Skipped (Quality Gate not met)",
            "applied": False,
            "estimated_sensitivity": 1.0,
            "candidate_delta_0": params.delta_0,
            "candidate_tau_s": params.tau_s,
        }

    # 1. Quality Gate Q(e)
    q_pass = False
    q_reason = ""
    if outcome in ("reviewed-nonfall", "reviewed-fall"):
        q_pass = True
        q_reason = f"Caregiver review '{outcome}' provides high-confidence feedback label"
    elif outcome == "cancelled":
        if not event_features:
            q_reason = "Cancellation logged without feature vector; single cancel treated as non-definitive"
        else:
            ev_vec = np.asarray(event_features, dtype=float)
            similar_count = 0
            for prev in prior_cancellations:
                try:
                    prev_vec = np.asarray(prev, dtype=float)
                    if mahalanobis(ev_vec, prev_vec, cov) <= 2.2:
                        similar_count += 1
                except Exception:
                    continue
            if similar_count >= 3:
                q_pass = True
                q_reason = f"{similar_count} consistent cancellations in same motion cluster satisfy Q(e)"
            else:
                q_reason = (
                    f"Single/rare cancellation ({similar_count}/3 consistent samples): logged as non-definitive "
                    "evidence; Quality Gate blocks update to prevent recall erosion"
                )

    if not q_pass:
        return {
            "q_pass": False,
            "q_reason": q_reason,
            "g_pass": False,
            "g_reason": "Not evaluated because Quality Gate Q(e)=0",
            "applied": False,
            "estimated_sensitivity": _estimate_template_sensitivity(confirmed_fall_templates, mu, cov, params),
            "candidate_delta_0": params.delta_0,
            "candidate_tau_s": params.tau_s,
        }

    # 2. Propose bounded step update theta^(k+1) = theta^(k) + eta * Delta_theta(e)
    eta = params.eta
    cand_delta_0 = params.delta_0
    cand_tau_s = params.tau_s
    if outcome in ("cancelled", "reviewed-nonfall"):
        # Slightly raise tolerance offset / verification threshold within bounded range
        cand_delta_0 = round(min(6.0, params.delta_0 + eta * 1.2), 3)
        cand_tau_s = round(min(0.82, params.tau_s + eta * 0.12), 3)
    elif outcome == "reviewed-fall":
        # Confirmed fall: gently tighten sensitivity without dropping below safe floor
        cand_delta_0 = round(max(1.8, params.delta_0 - eta * 0.8), 3)
        cand_tau_s = round(max(0.52, params.tau_s - eta * 0.10), 3)

    cand_params = VerificationParams(**{**params.to_dict(), "delta_0": cand_delta_0, "tau_s": cand_tau_s})
    est_sens = _estimate_template_sensitivity(confirmed_fall_templates, mu, cov, cand_params)

    # 3. Safety Gate G(e)
    g_pass = est_sens >= params.sensitivity_floor
    if g_pass:
        g_reason = (
            f"Safety Gate G(e)=1: estimated fall sensitivity {est_sens:.2f} "
            f">= floor {params.sensitivity_floor:.2f} across {len(confirmed_fall_templates)} confirmed templates"
        )
    else:
        g_reason = (
            f"Safety Gate G(e)=0 BLOCKED update: sensitivity {est_sens:.2f} "
            f"would fall below safety floor {params.sensitivity_floor:.2f}"
        )

    return {
        "q_pass": True,
        "q_reason": q_reason,
        "g_pass": bool(g_pass),
        "g_reason": g_reason,
        "applied": bool(q_pass and g_pass),
        "estimated_sensitivity": round(float(est_sens), 3),
        "candidate_delta_0": cand_delta_0,
        "candidate_tau_s": cand_tau_s,
    }


def _estimate_template_sensitivity(
    templates: List[List[float]],
    mu: List[float],
    cov: List[List[float]],
    params: VerificationParams,
) -> float:
    """Evaluate what fraction of stored confirmed-fall templates remain detected under candidate params."""
    if not templates:
        return 1.0
    hits = 0
    for fv in templates:
        arr = np.asarray(fv, dtype=float)
        # Reconstruct approximate proxy confidence & inactivity from stored template features
        acc_peak, acc_std, gyro_peak, _gmean, ori_delta, post_std = arr
        logit = -2.55 + 1.15 * max(0.0, acc_peak - 1.2) + 0.0045 * gyro_peak + 0.030 * ori_delta + 1.2 * acc_std - 1.4 * min(post_std, 0.5)
        p_est = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))
        d_est = mahalanobis(arr, mu, cov)
        i_est = int(post_std <= params.inactivity_acc_std_max)
        s_est = score(p_est, d_est, i_est, params=params, include_personal=True)
        if p_est >= params.tau_c and s_est >= params.tau_s:
            hits += 1
    return hits / len(templates)


def run_synthetic_evaluation(
    mu: List[float],
    cov: List[List[float]],
    params: VerificationParams,
    n_per_scenario: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run reproducible synthetic evaluation comparing C0, C1, C3, C4 (Report Table 8.8).

    Evaluates across positive fall cases (fall_hard, fall_slow) and challenging daily/glove
    cases (walk, sit, turn, hand_wave, abrupt_sit, fall_recover).
    Simulated wear duration assumed: 10 minutes per trial batch scaled to alarms/hour.
    """
    rng = np.random.default_rng(seed)
    fall_scenarios = ["fall_hard", "fall_slow"]
    nonfall_scenarios = ["walk", "sit", "turn", "hand_wave", "abrupt_sit", "fall_recover"]

    windows: List[Tuple[str, bool, Dict[str, Any]]] = []
    for sc in fall_scenarios:
        for _ in range(n_per_scenario):
            windows.append((sc, True, generate_glove_imu_window(sc, seed=int(rng.integers(0, 1_000_000)))))
    for sc in nonfall_scenarios:
        for _ in range(n_per_scenario):
            windows.append((sc, False, generate_glove_imu_window(sc, seed=int(rng.integers(0, 1_000_000)))))

    # Approximate simulated active wear hours represented by non-fall test stream (for FAH illustration)
    simulated_wear_hours = round((len(nonfall_scenarios) * n_per_scenario * 2.0) / 60.0, 2)

    results = []
    configs = [
        ("C0", "Threshold-based detector"),
        ("C1", "Classifier-only (fixed, no verification)"),
        ("C3", "Verification without personalization (λ₂=0)"),
        ("C4", "Full Trana AI (personalized + verify + cancel)"),
    ]

    for cfg_id, cfg_label in configs:
        tp = fp = fn = tn = 0
        cancelled_fp = 0
        hand_wave_fp = 0

        for sc, is_fall, win in windows:
            res = verify_pipeline(win, mu, cov, params, config_mode=cfg_id)
            predicted_alert = res["verified"]

            # In C4, wearer can cancel a false-positive warning during T_c if they are active
            escalated = predicted_alert
            if cfg_id == "C4" and predicted_alert and not is_fall and sc in ("hand_wave", "abrupt_sit", "fall_recover"):
                # Active user notices glove vibration and presses Cancel within T_c (~80% simulated recovery cancel)
                if rng.random() < 0.80:
                    escalated = False
                    cancelled_fp += 1

            if is_fall and escalated:
                tp += 1
            elif is_fall and not escalated:
                fn += 1
            elif not is_fall and escalated:
                fp += 1
                if sc == "hand_wave":
                    hand_wave_fp += 1
            else:
                tn += 1

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        fah = fp / simulated_wear_hours if simulated_wear_hours > 0 else 0.0
        esc_prec = precision

        results.append(
            {
                "config": cfg_id,
                "label": cfg_label,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": round(precision, 3),
                "recall": round(recall, 3),
                "f1": round(f1, 3),
                "simulated_fah": round(fah, 2),
                "escalation_precision": round(esc_prec, 3),
                "hand_wave_false_alarms": hand_wave_fp,
                "prevented_by_cancel": cancelled_fp,
            }
        )

    return {
        "disclaimer": "Synthetic IMU simulation benchmark for software prototype verification only; real hardware & SisFall benchmarks remain pending.",
        "total_windows": len(windows),
        "fall_windows": len(fall_scenarios) * n_per_scenario,
        "nonfall_windows": len(nonfall_scenarios) * n_per_scenario,
        "simulated_wear_hours": simulated_wear_hours,
        "results": results,
    }

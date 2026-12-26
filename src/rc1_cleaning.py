"""
Research Content 1 (RC1) Module 2:
Two-Step Multi-Channel Quality Tagging & Task-Driven Four-Level Data Cleaning (L0 / L1 / L2 / L3)
Aligned with Technical Scheme Section 2.2 & Midterm Defense PPT Slides P8 & P10:
  - Step 1: Causal Hampel + Cross-Channel Motion Corroboration (`HIGH_DYNAMICS_VALID` anti-false-kill!)
  - Step 2: L0 Keep / L1 Short Causal Correction / L2 Local Channel Hard-Masking / L3 Explicit Task Reject
  - Supports multi-channel faults across wheel speeds (rpm), IMU lateral/yaw signals, and drivetrain torque!
"""
import math
import numpy as np


def inject_realistic_chassis_faults(
    obs_8ch: np.ndarray,     # (T, 8): [Steer_SW_deg, AVz_degps, Ax_g, Ay_g, AVy_FL..RR_rpm]
    torque_raw: np.ndarray,  # (T, C_t)
    seed: int = 2026,
) -> dict:
    """
    Inject 4 realistic heterogeneous onboard CAN sensor anomalies into a trajectory:
      1) Single-wheel speed transient spike burst (20-30 ms electromagnetic interference spike, +350 rpm)
      2) Single-wheel speed communication dropout (80 ms NaN/missing packet burst)
      3) Single-wheel speed sensor freeze / stale counter (1.20 s frozen reading during active maneuver!)
      4) Drivetrain torque / second-wheel sustained bias (+420 rpm wheel encoder offset for 1.00 s)
    Returns damaged arrays + exact ground-truth fault mask & metadata for recall/FPR auditing.
    """
    rng = np.random.default_rng(seed)
    T = obs_8ch.shape[0]
    obs_dmg = obs_8ch.astype(np.float64).copy()
    trq_dmg = torque_raw.astype(np.float64).copy()

    gt_fault_8 = np.zeros((T, 8), dtype=bool)
    gt_fault_trq = np.zeros(T, dtype=bool)
    events = []

    # Place 4 well-separated realistic fault segments across [12% .. 88%] of trajectory
    anchors = np.linspace(int(0.14 * T), int(0.82 * T), 4, dtype=int)

    # Event 1: Short transient spike (2 ticks = 20 ms -> target for L1 Causal Correction!)
    s1 = int(anchors[0])
    obs_dmg[s1:s1 + 2, 4] += 380.0  # FL wheel speed spike +380 rpm (~11.2 m/s jump!)
    gt_fault_8[s1:s1 + 2, 4] = True
    events.append({"type": "spike_short", "channel": "AVy_FL", "start": s1, "end": s1 + 2, "expected_level": "L1"})

    # Event 2: Short packet dropout (3 ticks = 30 ms NaN -> target for L1 Causal Correction!)
    s2 = int(anchors[1])
    obs_dmg[s2:s2 + 3, 5] = np.nan  # FR wheel speed packet loss
    gt_fault_8[s2:s2 + 3, 5] = True
    events.append({"type": "dropout_short", "channel": "AVy_FR", "start": s2, "end": s2 + 3, "expected_level": "L1"})

    # Event 3: Sustained wheel sensor freeze/stale (90 ticks = 0.90 s -> target for L2 Local Hard Mask!)
    s3 = int(anchors[2])
    dur3 = min(90, T - s3 - 10)
    obs_dmg[s3:s3 + dur3, 4] = obs_dmg[max(0, s3 - 1), 4] * 0.45  # Counter stuck at wrong low value!
    gt_fault_8[s3:s3 + dur3, 4] = True
    events.append({"type": "freeze_sustained", "channel": "AVy_FL", "start": s3, "end": s3 + dur3, "expected_level": "L2"})

    # Event 4: Sustained encoder bias on RL wheel (80 ticks = 0.80 s, +320 rpm -> target for L2 Local Hard Mask!)
    s4 = int(anchors[3])
    dur4 = min(80, T - s4 - 10)
    obs_dmg[s4:s4 + dur4, 6] += 320.0
    gt_fault_8[s4:s4 + dur4, 6] = True
    events.append({"type": "bias_sustained", "channel": "AVy_RL", "start": s4, "end": s4 + dur4, "expected_level": "L2"})

    return {
        "obs_damaged": obs_dmg,
        "torque_damaged": trq_dmg,
        "gt_fault_8": gt_fault_8,
        "gt_fault_trq": gt_fault_trq,
        "events": events,
    }


def causal_four_level_clean(
    obs_8ch: np.ndarray,
    torque_raw: np.ndarray,
    mode: str = "S2",
    re: float = 0.283,
    tf: float = 1.356,
    tr: float = 1.398,
    dt: float = 0.01,
    tau_short_steps: int = 4,
    jump_mps_thr: float = 3.2,
    peer_mps_thr: float = 3.8,
) -> dict:
    """
    Strictly causal (<= t) cleaning state machine implementing Technical Scheme Section 2.2:
      - 'S0' : Raw / naive causal forward-fill only (no anomaly detection).
      - 'S1' : Whole-sample rejection (`valid_sample[t] = False`) whenever any channel is anomalous.
      - 'S2' : Proposed Task-Driven Four-Level Graded Disposition:
                 * L0 (code=0): Healthy OR corroborated `HIGH_DYNAMICS_VALID` (0 false kills on limit slip!)
                 * L1 (code=1): Short confirmed anomaly (<= tau_short_steps) -> causal kinematic hold correction
                 * L2 (code=2): Sustained single-channel fault -> local hard mask (`chan_valid[t, c] = False`),
                                remaining healthy channels keep estimating seamlessly!
                 * L3 (code=3): Task-essential channels simultaneously lost (<2 healthy wheels or core IMU lost)
    """
    T = obs_8ch.shape[0]
    obs_in = obs_8ch.astype(np.float64)
    trq_in = np.asarray(torque_raw, dtype=np.float64)
    if trq_in.ndim == 1:
        trq_in = trq_in[:, None]

    obs_out = obs_in.copy()
    trq_out = trq_in.copy()
    chan_valid_8 = np.ones((T, 8), dtype=bool)
    torque_valid = np.ones(T, dtype=bool)
    valid_sample = np.ones(T, dtype=bool)
    level_code = np.zeros(T, dtype=np.int8)  # 0=L0, 1=L1, 2=L2, 3=L3
    high_dyn_valid_flag = np.zeros(T, dtype=bool)

    if mode == "S0":
        # Naive forward fill for NaNs only; spikes/freezes/biases pass straight into estimator!
        for c in range(8):
            last = 0.0
            for t in range(T):
                if np.isfinite(obs_out[t, c]):
                    last = obs_out[t, c]
                else:
                    obs_out[t, c] = last
        for c in range(trq_out.shape[1]):
            last = 0.0
            for t in range(T):
                if np.isfinite(trq_out[t, c]):
                    last = trq_out[t, c]
                else:
                    trq_out[t, c] = last
        return {
            "obs_clean": obs_out,
            "torque_clean": trq_out,
            "chan_valid_8": chan_valid_8,
            "torque_valid": torque_valid,
            "valid_sample": valid_sample,
            "level_code": level_code,
            "high_dyn_valid": high_dyn_valid_flag,
        }

    rpm2mps = (np.pi / 30.0) * re
    y_off = np.array([0.5 * tf, -0.5 * tf, 0.5 * tr, -0.5 * tr])

    last_good_8 = np.array([obs_in[0, c] if np.isfinite(obs_in[0, c]) else 0.0 for c in range(8)], dtype=np.float64)
    last_good_trq = np.where(np.isfinite(trq_in[0]), trq_in[0], 0.0)
    consec_w_fault = np.zeros(4, dtype=np.int32)
    freeze_w_cnt = np.zeros(4, dtype=np.int32)

    for t in range(T):
        row = obs_in[t].copy()
        t_row = trq_in[t].copy()

        # Check core planar channels [0:Steer_SW, 1:AVz, 2:Ax, 3:Ay]
        core_finite = [bool(np.isfinite(row[c])) for c in range(4)]
        n_core_bad = sum(not f for f in core_finite)
        for c in range(4):
            if not core_finite[c]:
                row[c] = last_good_8[c]

        r_rad = math.radians(row[1])
        ax_mps2 = row[2] * 9.80665
        ay_mps2 = row[3] * 9.80665
        t_tot_abs = float(np.sum(np.abs(np.where(np.isfinite(t_row), t_row, 0.0))))

        # Cross-channel high-dynamics motion indicator (strong torque, strong braking, or limit lateral accel)
        strong_long_torque = (t_tot_abs > 160.0) or (abs(ax_mps2) > 2.8)
        strong_lat_motion = (abs(ay_mps2) > 3.2) or (abs(r_rad) > 0.22)

        # Yaw-compensated wheel rim speeds in m/s: v_cg_cand_i = omega_i * R_e + y_i * r
        w_fin = [bool(np.isfinite(row[4 + i])) for i in range(4)]
        v_rim = np.array([row[4 + i] * rpm2mps + y_off[i] * r_rad if w_fin[i] else np.nan for i in range(4)])
        last_v_rim = np.array([last_good_8[4 + i] * rpm2mps + y_off[i] * r_rad for i in range(4)])

        fault_w = [False, False, False, False]
        short_fix_w = [False, False, False, False]

        for i in range(4):
            if not w_fin[i]:
                fault_w[i] = True
                consec_w_fault[i] += 1
                freeze_w_cnt[i] = 0
                if consec_w_fault[i] <= tau_short_steps:
                    short_fix_w[i] = True
                continue

            # Peer wheels (excluding wheel i)
            peers = [v_rim[j] for j in range(4) if j != i and w_fin[j]]
            peer_med = float(np.median(peers)) if len(peers) >= 2 else last_v_rim[i]
            peer_spread = float(np.max(peers) - np.min(peers)) if len(peers) >= 2 else 0.0

            dv_step = abs(v_rim[i] - (last_v_rim[i] + ax_mps2 * dt))
            peer_diff = abs(v_rim[i] - peer_med)

            # Freeze check: exact identical float value across steps while vehicle is accelerating/turning
            if t > 0 and np.isfinite(obs_in[t - 1, 4 + i]) and abs(row[4 + i] - obs_in[t - 1, 4 + i]) < 1e-8:
                if (abs(ax_mps2) > 0.45 or abs(ay_mps2) > 1.0) and peer_med > 3.0:
                    freeze_w_cnt[i] += 1
                else:
                    freeze_w_cnt[i] = 0
            else:
                freeze_w_cnt[i] = 0

            is_frozen = (freeze_w_cnt[i] >= 12) and (peer_diff > 1.2)
            raw_anomaly = (dv_step > jump_mps_thr and peer_diff > peer_mps_thr) or (peer_diff > 1.45 * peer_mps_thr and peer_spread < 2.2) or is_frozen

            # Cross-channel physical motion corroboration (`SUPPORTS_MOTION` -> L0 HIGH_DYNAMICS_VALID!):
            # Under strong 4WD/axle drive torque on ice (e.g. 5.1.4 0.20 ice), multiple driven wheels spin up
            # together (peer_spread >= 1.5 or strong_long_torque with dv_step < 7.5 m/s in 10 ms)!
            # Note: A true +380 rpm single-tick spike jumps +11.2 m/s in 10 ms (>1100 m/s^2 -> physically impossible for I_w=2.4!)
            max_phys_wheel_acc = (t_tot_abs + 450.0) / 2.40 * re  # physical rotational upper bound (m/s^2)
            physically_possible_spin = (dv_step <= max(2.2, max_phys_wheel_acc * dt * 2.5)) and (peer_diff <= 6.5)

            if raw_anomaly and (strong_long_torque or strong_lat_motion) and physically_possible_spin and not is_frozen:
                # Corroborated high-dynamics slip/cornering peak -> protect as L0!
                high_dyn_valid_flag[t] = True
                consec_w_fault[i] = 0
            elif raw_anomaly:
                fault_w[i] = True
                consec_w_fault[i] += 1
                if consec_w_fault[i] <= tau_short_steps and not is_frozen:
                    short_fix_w[i] = True
            else:
                consec_w_fault[i] = 0

        # Torque channel check
        trq_fin = bool(np.all(np.isfinite(t_row)))
        if not trq_fin:
            t_row = last_good_trq.copy()

        n_w_bad = sum(fault_w)
        any_fault = (n_w_bad > 0) or (n_core_bad > 0) or (not trq_fin)

        if mode == "S1":
            # Whole-sample rejection on any fault!
            if any_fault:
                valid_sample[t] = False
                level_code[t] = 3
                chan_valid_8[t, :] = False
                torque_valid[t] = False
                obs_out[t, :] = np.nan
            else:
                obs_out[t] = row
                trq_out[t] = t_row
                last_good_8 = row.copy()
                last_good_trq = t_row.copy()
            continue

        # === Mode 'S2': Task-Driven Four-Level Disposition (L0 / L1 / L2 / L3) ===
        if n_core_bad >= 2 or n_w_bad >= 3:
            # L3: Explicit task rejection when essential redundancy is exhausted
            valid_sample[t] = False
            level_code[t] = 3
            chan_valid_8[t, :] = False
            torque_valid[t] = False
            obs_out[t, :] = np.nan
            continue

        step_lvl = 0
        for i in range(4):
            ch = 4 + i
            if not fault_w[i]:
                last_good_8[ch] = row[ch]
            elif short_fix_w[i]:
                # L1: Short transient spike/dropout -> causal kinematic propagation hold!
                v_pred = (last_good_8[ch] * rpm2mps + ax_mps2 * dt)
                row[ch] = max(0.0, v_pred / rpm2mps)
                chan_valid_8[t, ch] = True
                step_lvl = max(step_lvl, 1)
            else:
                # L2: Sustained single-channel fault -> hard-mask ONLY this wheel channel!
                row[ch] = 0.0
                chan_valid_8[t, ch] = False
                step_lvl = max(step_lvl, 2)

        for c in range(4):
            if core_finite[c]:
                last_good_8[c] = row[c]
            else:
                step_lvl = max(step_lvl, 1)

        if trq_fin:
            last_good_trq = t_row.copy()
        else:
            torque_valid[t] = False
            t_row[:] = 0.0
            step_lvl = max(step_lvl, 2)

        obs_out[t] = row
        trq_out[t] = t_row
        level_code[t] = step_lvl

    return {
        "obs_clean": obs_out,
        "torque_clean": trq_out,
        "chan_valid_8": chan_valid_8,
        "torque_valid": torque_valid,
        "valid_sample": valid_sample,
        "level_code": level_code,
        "high_dyn_valid": high_dyn_valid_flag,
    }

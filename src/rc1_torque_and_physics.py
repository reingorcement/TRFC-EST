"""
Research Content 1 (RC1): Universal Drivetrain-Agnostic Torque Adapter & Mask-Aware Causal Physics Frontend
Supports arbitrary real-vehicle torque sensor topologies:
  - '1_total' : Single-motor / total powertrain+brake wheel-end torque [T_tot] (1 channel)
  - '2_axle'  : Dual-motor front & rear axle wheel-end torques [T_front, T_rear] (2 channels)
  - '4_wheel' : Distributed 4-wheel torques [T_fl, T_fr, T_rl, T_rr] (4 channels)
  - '0_none'  : Fallback when all torque channels are L2-masked due to sensor fault

Strictly respects channel validity masks `chan_valid` produced by RC1 L0-L3 Task-Driven Cleaning!
"""
from dataclasses import dataclass
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


@dataclass
class VehicleNominalParams:
    mass: float = 1359.08
    iz: float = 1805.08
    lf: float = 1.11687
    lr: float = 1.18813
    wheelbase: float = 2.3050
    tf: float = 1.3560
    tr: float = 1.3980
    hg: float = 0.5250
    re: float = 0.2830
    iw: float = 2.4000
    steer_ratio: float = 15.955
    c_rr: float = 0.0231
    g: float = 9.80665
    dt: float = 0.01
    mu_ref: float = 1.0


class ReferenceTireSurface:
    """
    Fast NumPy & PyTorch compatible 2D tabular reference tire surface at mu_ref = 1.0
    with CarSim Similarity Scaling and analytical observability S_{mu,i} = |d f / d mu|_{mu_ref} / Fz.
    """
    def __init__(self, fx_csv_path: str, fy_csv_path: str):
        df_fx = pd.read_csv(fx_csv_path)
        df_fy = pd.read_csv(fy_csv_path)

        self.fz_grid = np.array([float(c.split("_")[-1].replace("N", "")) for c in df_fx.columns[1:]], dtype=np.float64)
        self.k_grid = np.concatenate([[0.0], df_fx.iloc[:, 0].values.astype(np.float64)])
        self.fx_table = np.vstack([np.zeros((1, len(self.fz_grid))), df_fx.iloc[:, 1:].values.astype(np.float64)])

        self.a_grid = np.concatenate([[0.0], np.deg2rad(df_fy.iloc[:, 0].values.astype(np.float64))])
        self.fy_table = np.vstack([np.zeros((1, len(self.fz_grid))), df_fy.iloc[:, 1:].values.astype(np.float64)])

        self.dfx_dk = np.gradient(self.fx_table, self.k_grid, axis=0)
        self.dfy_da = np.gradient(self.fy_table, self.a_grid, axis=0)
        self.c_kappa = self.fx_table[1, :] / max(float(self.k_grid[1]), 1e-4)

        self.k_step = float(self.k_grid[1] - self.k_grid[0])
        self.k_max = float(self.k_grid[-1])
        self.a_step = float(self.a_grid[1] - self.a_grid[0])
        self.a_max = float(self.a_grid[-1])
        self.fz_min = float(self.fz_grid[0])
        self.fz_max = float(self.fz_grid[-1])
        self.fz_step = float(self.fz_grid[1] - self.fz_grid[0])

    def interp2d_np(self, table: np.ndarray, u: np.ndarray, u_step: float, u_max: float, fz: np.ndarray) -> np.ndarray:
        u_c = np.clip(u, 0.0, u_max - 1e-6)
        fz_c = np.clip(fz, self.fz_min, self.fz_max - 1e-3)
        iu_f = u_c / u_step
        ifz_f = (fz_c - self.fz_min) / self.fz_step
        iu0 = np.clip(iu_f.astype(np.int64), 0, table.shape[0] - 2)
        ifz0 = np.clip(ifz_f.astype(np.int64), 0, table.shape[1] - 2)
        wu = iu_f - iu0
        wfz = ifz_f - ifz0
        iu1 = iu0 + 1
        ifz1 = ifz0 + 1
        val = (1.0 - wu) * ((1.0 - wfz) * table[iu0, ifz0] + wfz * table[iu0, ifz1]) + wu * (
            (1.0 - wfz) * table[iu1, ifz0] + wfz * table[iu1, ifz1]
        )
        return np.where(fz < self.fz_min, val * np.clip(fz / self.fz_min, 0.05, 1.0), val)

    def eval_ref_and_obs_np(self, kappa: np.ndarray, alpha_iso: np.ndarray, fz: np.ndarray):
        ux = np.abs(kappa)
        uy = np.abs(alpha_iso)
        tfx = self.interp2d_np(self.fx_table, ux, self.k_step, self.k_max, fz)
        dtfx = self.interp2d_np(self.dfx_dk, ux, self.k_step, self.k_max, fz)
        tfy = self.interp2d_np(self.fy_table, uy, self.a_step, self.a_max, fz)
        dtfy = self.interp2d_np(self.dfy_da, uy, self.a_step, self.a_max, fz)

        fx_ref = np.tanh(kappa / 1e-3) * tfx
        fy_ref = -np.tanh(alpha_iso / 1e-3) * tfy
        fz_safe = np.maximum(fz, 400.0)
        sx = np.clip(np.abs(tfx - ux * dtfx) / fz_safe, 0.0, 1.15)
        sy = np.clip(np.abs(tfy - uy * dtfy) / fz_safe, 0.0, 1.15)
        s_tot = np.clip(sx + sy, 0.0, 1.20)
        return fx_ref, fy_ref, sx, sy, s_tot


def adapt_torque_topology(torque_raw: np.ndarray, torque_mode: str = "1_total", fz: np.ndarray = None):
    """
    Convert 4-wheel, 2-axle, or 1-total raw torque into unified representation:
      - t_tot      : (T,) total wheel-end torque
      - t_axle     : (T, 2) [T_front, T_rear] (exact if 2_axle/4_wheel, load/layout split if 1_total)
      - t_wheel_nom: (T, 4) nominal per-wheel torque
      - topo_mask  : (3,) [has_total, has_axle_split, has_wheel_split]
    Notice: Even if input is already (T, 1) or (T, 2) on a real single/dual-motor vehicle, it works directly!
    """
    arr = np.asarray(torque_raw, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    T = arr.shape[0]

    if torque_mode == "0_none" or arr.shape[1] == 0:
        return np.zeros(T), np.zeros((T, 2)), np.zeros((T, 4)), np.array([0.0, 0.0, 0.0], dtype=np.float32)

    if torque_mode == "4_wheel" and arr.shape[1] == 4:
        t_w = arr
        t_ax = np.column_stack([t_w[:, 0] + t_w[:, 1], t_w[:, 2] + t_w[:, 3]])
        t_tot = np.sum(t_w, axis=1)
        return t_tot, t_ax, t_w, np.array([1.0, 1.0, 1.0], dtype=np.float32)

    if torque_mode == "2_axle" or arr.shape[1] == 2:
        if arr.shape[1] == 4:
            t_ax = np.column_stack([arr[:, 0] + arr[:, 1], arr[:, 2] + arr[:, 3]])
        else:
            t_ax = arr[:, :2]
        t_w = np.column_stack([0.5 * t_ax[:, 0], 0.5 * t_ax[:, 0], 0.5 * t_ax[:, 1], 0.5 * t_ax[:, 1]])
        t_tot = t_ax[:, 0] + t_ax[:, 1]
        return t_tot, t_ax, t_w, np.array([1.0, 1.0, 0.0], dtype=np.float32)

    # Default universal '1_total' mode (single-motor / total drivetrain+brake torque!)
    t_tot = np.sum(arr, axis=1) if arr.shape[1] > 1 else arr[:, 0]
    if fz is not None:
        w_fz = fz / np.maximum(np.sum(fz, axis=1, keepdims=True), 1000.0)
    else:
        w_fz = np.full((T, 4), 0.25)
    t_w = t_tot[:, None] * w_fz
    t_ax = np.column_stack([t_w[:, 0] + t_w[:, 1], t_w[:, 2] + t_w[:, 3]])
    return t_tot, t_ax, t_w, np.array([1.0, 0.0, 0.0], dtype=np.float32)


class MaskAwareCausalPhysicsFrontend:
    """
    Strictly causal 100 Hz Physics & Condition-Summary Frontend supporting:
      - Arbitrary torque topology ('1_total', '2_axle', '4_wheel', '0_none')
      - Per-channel L2 validity masks `chan_valid` (T, 12) from RC1 Four-Level Cleaning:
          cols 0..3: [Steer_SW, AVz, Ax, Ay]
          cols 4..7: [AVy_FL, AVy_FR, AVy_RL, AVy_RR]
          cols 8..11: torque channels
      - Exact Technical Scheme Section 2.3.3 causal condition summary g_t (including Excitation Age A_exc(t)
        and Short-vs-Long Force Residual Jump D_jump(t) for online window selection!).
    """
    def __init__(self, tire: ReferenceTireSurface, params: VehicleNominalParams = None):
        self.tire = tire
        self.p = params or VehicleNominalParams()

    def process_episode(
        self,
        obs_8ch: np.ndarray,            # (T, 8): [Steer_SW_deg, AVz_degps, Ax_g, Ay_g, AVy_FL..RR_rpm]
        torque_raw: np.ndarray,         # (T, 1|2|4) N*m
        torque_mode: str = "1_total",
        chan_valid_8: np.ndarray = None,  # (T, 8) bool from RC1 Cleaning (True=healthy/L1, False=L2 masked)
        torque_valid: np.ndarray = None,  # (T,) bool: True if torque signal is healthy, False if L2 masked
    ) -> dict:
        p = self.p
        T = obs_8ch.shape[0]
        dt = p.dt

        if chan_valid_8 is None:
            chan_valid_8 = np.ones((T, 8), dtype=bool)
        if torque_valid is None:
            torque_valid = np.ones(T, dtype=bool)

        # Safe causal hold on core planar motion channels [0..3] ONLY if masked, while flagging mask bit!
        safe_core = obs_8ch[:, :4].astype(np.float64).copy()
        for c in range(4):
            last_v = safe_core[0, c] if (chan_valid_8[0, c] and np.isfinite(safe_core[0, c])) else 0.0
            for t in range(T):
                if chan_valid_8[t, c] and np.isfinite(safe_core[t, c]):
                    last_v = safe_core[t, c]
                else:
                    safe_core[t, c] = last_v

        delta_sw = np.deg2rad(safe_core[:, 0])
        r = np.deg2rad(safe_core[:, 1])
        ax = safe_core[:, 2] * p.g
        ay = safe_core[:, 3] * p.g
        delta_f = delta_sw / p.steer_ratio
        deltas = np.stack([delta_f, delta_f, np.zeros(T), np.zeros(T)], axis=1)

        # Causal low-pass derivatives
        d_delta_sw = np.zeros(T, dtype=np.float64)
        dr = np.zeros(T, dtype=np.float64)
        for t in range(1, T):
            d_delta_sw[t] = 0.65 * d_delta_sw[t - 1] + 0.35 * ((delta_sw[t] - delta_sw[t - 1]) / dt)
            dr[t] = 0.75 * dr[t - 1] + 0.25 * ((r[t] - r[t - 1]) / dt)

        # Wheel angular speeds & mask-aware causal derivatives
        w_valid = chan_valid_8[:, 4:8] & np.isfinite(obs_8ch[:, 4:8])
        omega = np.where(w_valid, obs_8ch[:, 4:8].astype(np.float64) * (np.pi / 30.0), 0.0)
        d_omega = np.zeros((T, 4), dtype=np.float64)
        prev_om = omega[0].copy()
        for t in range(1, T):
            for i in range(4):
                if w_valid[t, i] and w_valid[t - 1, i]:
                    raw_dw = (omega[t, i] - prev_om[i]) / dt
                    d_omega[t, i] = 0.70 * d_omega[t - 1, i] + 0.30 * raw_dw
                    prev_om[i] = omega[t, i]
                else:
                    d_omega[t, i] = ax[t] / p.re
                    if w_valid[t, i]:
                        prev_om[i] = omega[t, i]

        # Quasi-static dynamic wheel loads F_{z,i}
        fz_fl = p.mass * p.g * (p.lr / (2.0 * p.wheelbase)) - p.mass * ax * (p.hg / (2.0 * p.wheelbase)) - p.mass * ay * (p.hg * p.lr / (p.wheelbase * p.tf))
        fz_fr = p.mass * p.g * (p.lr / (2.0 * p.wheelbase)) - p.mass * ax * (p.hg / (2.0 * p.wheelbase)) + p.mass * ay * (p.hg * p.lr / (p.wheelbase * p.tf))
        fz_rl = p.mass * p.g * (p.lf / (2.0 * p.wheelbase)) + p.mass * ax * (p.hg / (2.0 * p.wheelbase)) - p.mass * ay * (p.hg * p.lf / (p.wheelbase * p.tr))
        fz_rr = p.mass * p.g * (p.lf / (2.0 * p.wheelbase)) + p.mass * ax * (p.hg / (2.0 * p.wheelbase)) + p.mass * ay * (p.hg * p.lf / (p.wheelbase * p.tr))
        fz = np.clip(np.stack([fz_fl, fz_fr, fz_rl, fz_rr], axis=1), 250.0, 9500.0)
        fz_tot = np.sum(fz, axis=1)

        # Drivetrain-agnostic torque adaptation!
        t_tot, t_ax, t_w_nom, topo_bits = adapt_torque_topology(torque_raw, torque_mode=torque_mode, fz=fz)
        t_tot = np.where(torque_valid & np.isfinite(t_tot), t_tot, 0.0)
        t_ax = np.where((torque_valid[:, None]) & np.isfinite(t_ax), t_ax, 0.0)
        t_w_nom = np.where((torque_valid[:, None]) & np.isfinite(t_w_nom), t_w_nom, 0.0)

        # Whole-vehicle longitudinal force inversion (100% exact even for 1_total single-motor torque!)
        sum_dw = np.sum(np.where(w_valid, d_omega, ax[:, None] / p.re), axis=1)
        fx_tot_inv = np.where(
            torque_valid & (topo_bits[0] > 0.5),
            (t_tot - p.iw * sum_dw - p.c_rr * p.re * fz_tot) / p.re,
            p.mass * ax,  # Fallback when torque sensor is masked
        )
        fx_w_nom = (t_w_nom - p.iw * d_omega - p.c_rr * p.re * fz) / p.re
        fx_w_nom = np.where(torque_valid[:, None] & (topo_bits[0] > 0.5), fx_w_nom, (fz / fz_tot[:, None]) * (p.mass * ax)[:, None])

        # Planar rigid-body axle lateral force inversion
        fxf_est = fx_w_nom[:, 0] + fx_w_nom[:, 1]
        cos_df = np.maximum(np.cos(delta_f), 0.85)
        fy_f_inv = (p.lr * (p.mass * ay - fxf_est * np.sin(delta_f)) + p.iz * dr) / (p.wheelbase * cos_df)
        fy_r_inv = (p.lf * (p.mass * ay - fxf_est * np.sin(delta_f)) - p.iz * dr) / p.wheelbase

        # Mask-aware causal longitudinal speed \hat{v}_x & kinematic lateral speed prior \hat{v}_{y,kin}
        vx_hat = np.zeros(T, dtype=np.float64)
        vy_kin = np.zeros(T, dtype=np.float64)
        y_off = np.array([0.5 * p.tf, -0.5 * p.tf, 0.5 * p.tr, -0.5 * p.tr])
        x_off = np.array([p.lf, p.lf, -p.lr, -p.lr])

        valid0 = w_valid[0]
        if np.any(valid0):
            vx_hat[0] = max(float(np.median(p.re * omega[0, valid0] + y_off[valid0] * r[0])), 1.0)
        else:
            vx_hat[0] = 10.0

        for t in range(1, T):
            vx_pred = vx_hat[t - 1] + (ax[t] + vy_kin[t - 1] * r[t]) * dt
            wt = w_valid[t]
            if np.any(wt):
                ck_t = np.interp(fz[t], self.tire.fz_grid, self.tire.c_kappa)
                kap_nom = np.clip(fx_w_nom[t] / np.maximum(ck_t, 2e4), -0.05, 0.05)
                v_cand = (p.re * omega[t] / (1.0 + kap_nom)) * np.cos(deltas[t]) + y_off * r[t]

                util_x = np.abs(fx_w_nom[t]) / fz[t]
                spin_p = np.abs(p.re * d_omega[t] - ax[t]) / 3.0
                w_anc = np.where(wt, np.exp(-4.5 * util_x - 1.8 * spin_p), 0.0)
                w_sum = float(np.sum(w_anc))
                if w_sum > 1e-8:
                    vx_anc = float(np.sum(w_anc * v_cand) / w_sum)
                    min_u = float(np.min(util_x[wt]))
                    min_s = float(np.min(spin_p[wt]))
                    alpha_v = float(np.clip(0.18 * math.exp(-5.0 * max(0.0, min_u - 0.08) - 2.0 * max(0.0, min_s - 0.25)), 0.008, 0.18))
                    vx_hat[t] = max(1.0, (1.0 - alpha_v) * vx_pred + alpha_v * vx_anc)
                else:
                    vx_hat[t] = max(1.0, vx_pred)
            else:
                vx_hat[t] = max(1.0, vx_pred)

            sf = math.exp(-((ay[t] / 0.6) ** 2 + (r[t] / 0.05) ** 2))
            leak = 0.12 + 2.20 * sf
            vy_kin[t] = float(np.clip((1.0 - leak * dt) * vy_kin[t - 1] + (ay[t] - vx_hat[t] * r[t]) * dt, -0.45 * vx_hat[t], 0.45 * vx_hat[t]))

        beta_kin = np.arctan2(vy_kin, np.maximum(vx_hat, 1.5))

        # Wheel slip ratios & slip angles (masked wheels strictly zeroed out so faulty wheel never pollutes features!)
        vx_w = vx_hat[:, None] - y_off[None, :] * r[:, None]
        vy_w = vy_kin[:, None] + x_off[None, :] * r[:, None]
        v_long_w = np.maximum(vx_w * np.cos(deltas) + vy_w * np.sin(deltas), 1.0)
        v_lat_w = -vx_w * np.sin(deltas) + vy_w * np.cos(deltas)

        lam_raw = np.clip((p.re * omega - v_long_w) / v_long_w, -0.65, 0.65)
        lam = np.where(w_valid, lam_raw, 0.0)
        alp0 = np.clip(np.arctan2(v_lat_w, v_long_w), -math.radians(24.0), math.radians(24.0))

        fx_ref, fy_ref, sx, sy, s_mu = self.tire.eval_ref_and_obs_np(lam, alp0, fz)
        # Mask out longitudinal observability & reference force on L2-masked wheel speed sensors
        fx_ref = np.where(w_valid, fx_ref, 0.0)
        sx = np.where(w_valid, sx, 0.0)
        s_mu = np.clip(sx + sy, 0.0, 1.20)

        # Universal Total & Axle Force Residuals (exact for 1_total single-motor, 2_axle dual-motor, AND 4_wheel!)
        valid_fz_sum = np.maximum(np.sum(np.where(w_valid, fz, 0.0), axis=1), 800.0)
        fx_tot_scaled = fx_tot_inv * (valid_fz_sum / fz_tot)
        fx_ref_tot = np.sum(fx_ref, axis=1)
        dfx_tot_norm = np.clip((fx_tot_scaled - fx_ref_tot) / valid_fz_sum, -1.5, 1.5)
        imp_mux_tot = np.clip(np.abs(fx_tot_scaled) / (np.abs(fx_ref_tot) + 180.0), 0.0, 1.35)

        dfx_w_norm = np.where(w_valid, np.clip((fx_w_nom - fx_ref) / fz, -1.5, 1.5), dfx_tot_norm[:, None])
        fy_f_ref = fy_ref[:, 0] + fy_ref[:, 1]
        fy_r_ref = fy_ref[:, 2] + fy_ref[:, 3]
        fz_f_sum = fz[:, 0] + fz[:, 1]
        fz_r_sum = fz[:, 2] + fz[:, 3]
        dfy_fn = np.clip((fy_f_inv - fy_f_ref) / fz_f_sum, -1.5, 1.5)
        dfy_rn = np.clip((fy_r_inv - fy_r_ref) / fz_r_sum, -1.5, 1.5)
        imp_muy_f = np.clip(np.abs(fy_f_inv) / (np.abs(fy_f_ref) + 160.0), 0.0, 1.35)
        imp_muy_r = np.clip(np.abs(fy_r_inv) / (np.abs(fy_r_ref) + 160.0), 0.0, 1.35)

        mu_util_x = np.abs(fx_tot_inv) / fz_tot
        mu_util_y = np.abs(p.mass * ay) / fz_tot
        mu_util_veh = np.clip(np.hypot(mu_util_x, mu_util_y), 0.0, 1.35)

        # === Construct Exact Technical Scheme Section 2.3.3 Causal Condition Vector g_t (10 dims) ===
        # Includes Excitation Age A_exc(t) in [0, 2.0]s and Short(0.25s)-vs-Long(1.50s) Force Residual Jump D_jump(t)!
        s_bar = np.mean(s_mu, axis=1)
        res_vec = np.column_stack([dfx_tot_norm, dfy_fn, dfy_rn])
        age_exc = np.full(T, 2.0, dtype=np.float64)
        d_jump = np.zeros(T, dtype=np.float64)
        s_short_mean = np.zeros(T, dtype=np.float64)
        s_long_max = np.zeros(T, dtype=np.float64)
        last_exc_t = -999

        for t in range(T):
            if s_bar[t] >= 0.08:
                last_exc_t = t
            age_s = (t - last_exc_t) * dt if last_exc_t >= 0 else 2.0
            age_exc[t] = min(2.0, age_s)

            i_s = max(0, t - 24)   # 0.25 s
            i_l = max(0, t - 149)  # 1.50 s
            i_2 = max(0, t - 199)  # 2.00 s
            s_short_mean[t] = float(np.mean(s_bar[i_s:t + 1]))
            s_long_max[t] = float(np.max(s_bar[i_2:t + 1]))

            # Weighted residual mean over excited frames in short (0.25s) vs earlier long (0.25s..1.75s) window!
            ws_sh = s_bar[i_s:t + 1] + 0.01
            r_sh = np.sum(res_vec[i_s:t + 1] * ws_sh[:, None], axis=0) / np.sum(ws_sh)
            if i_s > i_2:
                ws_old = s_bar[i_2:i_s] + 0.01
                r_old = np.sum(res_vec[i_2:i_s] * ws_old[:, None], axis=0) / np.sum(ws_old)
                # Only trigger jump score when BOTH recent and older history actually have meaningful excitation!
                exc_gate = min(1.0, float(np.max(s_bar[i_s:t + 1])) / 0.10) * min(1.0, float(np.max(s_bar[i_2:i_s])) / 0.10)
                d_jump[t] = float(np.linalg.norm(r_sh - r_old)) * exc_gate
            else:
                d_jump[t] = 0.0

        valid_wheel_ratio = np.mean(w_valid.astype(np.float64), axis=1)
        g_cond = np.column_stack([
            vx_hat / 25.0,                       # 0: speed
            np.abs(ay) / p.g,                    # 1: |ay|/g
            np.abs(ax) / p.g,                    # 2: |ax|/g
            np.abs(r),                           # 3: |yaw_rate|
            np.abs(d_delta_sw),                  # 4: |steer_rate|
            s_short_mean,                        # 5: current 0.25s mean observability S_mu
            s_long_max,                          # 6: 2.0s max observability S_mu
            age_exc / 2.0,                       # 7: Scheme Eq 2.3.3 Excitation Age A_exc(t) / 2s
            d_jump,                              # 8: Short-vs-Old Tire Force Residual Discrepancy D_jump(t)
            valid_wheel_ratio,                   # 9: Active healthy wheel channel ratio from RC1 Cleaning
        ]).astype(np.float32)

        # Step-level feature vector x_step (38 dims, strictly single-frame + causal frontend + mask bits!)
        topo_rep = np.repeat(topo_bits[None, :], T, axis=0)
        x_step = np.column_stack([
            delta_sw,                            # 0
            d_delta_sw,                          # 1
            r,                                   # 2
            dr / 5.0,                            # 3
            ax / p.g,                            # 4
            ay / p.g,                            # 5
            vx_hat / 25.0,                       # 6
            beta_kin * 5.0,                      # 7
            (ay - vx_hat * r) / p.g,             # 8
            np.where(w_valid, omega * p.re / 20.0, vx_hat[:, None] / 20.0),  # 9..12 (4)
            t_tot / 400.0,                       # 13: total torque (1)
            t_ax / 300.0,                        # 14..15: axle torques (2)
            fz / 4000.0,                         # 16..19: dynamic wheel loads (4)
            lam * 5.0,                           # 20..23: masked wheel slips (4)
            dfx_tot_norm,                        # 24: universal total longitudinal force residual (1)
            dfx_w_norm,                          # 25..28: per-wheel longitudinal force residual (4)
            dfy_fn, dfy_rn,                      # 29..30: front/rear axle lateral force residual (2)
            imp_mux_tot,                         # 31: implied longitudinal mu ratio (1)
            imp_muy_f, imp_muy_r,                # 32..33: implied front/rear lateral mu ratio (2)
            mu_util_veh,                         # 34: whole-vehicle utilized adhesion (1)
            s_mu,                                # 35..38: 4-wheel observability S_{mu,i} (4)
            w_valid.astype(np.float32),          # 39..42: 4-wheel cleaning health mask (4)
            torque_valid.astype(np.float32),     # 43: torque cleaning health mask (1)
            topo_rep,                            # 44..46: drivetrain torque topology bits (3)
        ]).astype(np.float32)  # Total = 47 dims

        return {
            "x_step": x_step,       # (T, 47)
            "g_cond": g_cond,       # (T, 10)
            "s_mu": s_mu.astype(np.float32),  # (T, 4)
            "vx_hat": vx_hat.astype(np.float32),
            "beta_kin": beta_kin.astype(np.float32),
        }

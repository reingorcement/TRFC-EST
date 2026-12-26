"""
Research Content 1 (RC1): True Stateful Step-by-Step 100 Hz Causal Online Engine
Executes:
  1) Real-time L0-L3 Task-Driven Causal Data Cleaning (S0 / S1 / S2)
  2) Universal Drivetrain-Agnostic Torque Adaptation ('1_total' single-motor, '2_axle' dual-motor, '4_wheel')
  3) Single-Pass O(1) Step Encoding + Live Multi-Window Comparison (0.25s, 0.50s, 1.00s, 2.00s, and Adaptive Window!)
"""
import os
import sys
import math
import pickle
import numpy as np
import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from rc1_torque_and_physics import ReferenceTireSurface, VehicleNominalParams
from rc1_window_model import WINDOW_SECONDS, WINDOW_STEPS, MultiWindowJointEstimator


class OnlineRC1Estimator:
    """True stateful 100 Hz (dt = 0.01 s) causal online RC1 estimator with 2.0 s ring buffer."""
    def __init__(
        self,
        ckpt_path: str,
        selector_pkl_path: str,
        fx_csv_path: str,
        fy_csv_path: str,
        torque_mode: str = "1_total",
        clean_mode: str = "S2",
        device: str = "cpu",
    ):
        self.device = torch.device(device)
        self.torque_mode = torque_mode
        self.clean_mode = clean_mode
        self.p = VehicleNominalParams()
        self.tire = ReferenceTireSurface(fx_csv_path, fy_csv_path)

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model = MultiWindowJointEstimator(in_dim=47, d_model=64).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        with open(selector_pkl_path, "rb") as f:
            sels = pickle.load(f)
        # Clone independent online state machines for beta and mu window selectors
        self.sel_beta = pickle.loads(pickle.dumps(sels["sel_beta"]))
        self.sel_mu = pickle.loads(pickle.dumps(sels["sel_mu"]))

        self.win_max = 200
        self.reset()

    def reset(self):
        self._initialized = False
        self.step_idx = 0
        self.sel_beta.reset_state(init_idx=2)
        self.sel_mu.reset_state(init_idx=2)
        self.mu_hold_by_pol = {}
        self.seen_obs = False

    def _clean_single_tick(self, obs8_raw: np.ndarray, trq_raw: np.ndarray, first_step: bool):
        """Strictly causal single-tick L0-L3 cleaning state machine (exact step parity with rc1_cleaning.py)."""
        p = self.p
        row = obs8_raw.astype(np.float64).copy()
        t_row = np.atleast_1d(np.asarray(trq_raw, dtype=np.float64)).copy()

        chan_v8 = np.ones(8, dtype=bool)
        trq_v = True
        valid_sample = True
        lvl = 0

        if first_step:
            self.last_good_8 = np.where(np.isfinite(row), row, 0.0)
            self.last_good_trq = np.where(np.isfinite(t_row), t_row, 0.0)
            self.prev_raw_w = self.last_good_8[4:8].copy()
            self.consec_w_fault = np.zeros(4, dtype=np.int32)
            self.freeze_w_cnt = np.zeros(4, dtype=np.int32)

        if self.clean_mode == "S0":
            for c in range(8):
                if np.isfinite(row[c]):
                    self.last_good_8[c] = row[c]
                else:
                    row[c] = self.last_good_8[c]
            for c in range(len(t_row)):
                if np.isfinite(t_row[c]):
                    self.last_good_trq[c] = t_row[c]
                else:
                    t_row[c] = self.last_good_trq[c]
            return row, t_row, chan_v8, trq_v, True, 0

        rpm2mps = (math.pi / 30.0) * p.re
        y_off = np.array([0.5 * p.tf, -0.5 * p.tf, 0.5 * p.tr, -0.5 * p.tr])

        core_fin = [bool(np.isfinite(row[c])) for c in range(4)]
        n_core_bad = sum(not f for f in core_fin)
        for c in range(4):
            if not core_fin[c]:
                row[c] = self.last_good_8[c]

        r_rad = math.radians(row[1])
        ax_mps2 = row[2] * p.g
        ay_mps2 = row[3] * p.g
        t_tot_abs = float(np.sum(np.abs(np.where(np.isfinite(t_row), t_row, 0.0))))
        strong_long = (t_tot_abs > 160.0) or (abs(ax_mps2) > 2.8)
        strong_lat = (abs(ay_mps2) > 3.2) or (abs(r_rad) > 0.22)

        w_fin = [bool(np.isfinite(row[4 + i])) for i in range(4)]
        v_rim = np.array([row[4 + i] * rpm2mps + y_off[i] * r_rad if w_fin[i] else np.nan for i in range(4)])
        last_v_rim = np.array([self.last_good_8[4 + i] * rpm2mps + y_off[i] * r_rad for i in range(4)])

        fault_w = [False, False, False, False]
        short_fix_w = [False, False, False, False]

        for i in range(4):
            if not w_fin[i]:
                fault_w[i] = True
                self.consec_w_fault[i] += 1
                self.freeze_w_cnt[i] = 0
                if self.consec_w_fault[i] <= 4:
                    short_fix_w[i] = True
                continue

            peers = [v_rim[j] for j in range(4) if j != i and w_fin[j]]
            peer_med = float(np.median(peers)) if len(peers) >= 2 else last_v_rim[i]
            peer_spread = float(np.max(peers) - np.min(peers)) if len(peers) >= 2 else 0.0

            dv_step = 0.0 if first_step else abs(v_rim[i] - (last_v_rim[i] + ax_mps2 * p.dt))
            peer_diff = abs(v_rim[i] - peer_med)

            if (not first_step) and np.isfinite(self.prev_raw_w[i]) and abs(row[4 + i] - self.prev_raw_w[i]) < 1e-8:
                if (abs(ax_mps2) > 0.45 or abs(ay_mps2) > 1.0) and peer_med > 3.0:
                    self.freeze_w_cnt[i] += 1
                else:
                    self.freeze_w_cnt[i] = 0
            else:
                self.freeze_w_cnt[i] = 0

            is_frozen = (self.freeze_w_cnt[i] >= 12) and (peer_diff > 1.2)
            raw_anom = (dv_step > 3.2 and peer_diff > 3.8) or (peer_diff > 1.45 * 3.8 and peer_spread < 2.2) or is_frozen

            max_acc = (t_tot_abs + 450.0) / p.iw * p.re
            phys_ok = (dv_step <= max(2.2, max_acc * p.dt * 2.5)) and (peer_diff <= 6.5)

            if raw_anom and (strong_long or strong_lat) and phys_ok and not is_frozen:
                self.consec_w_fault[i] = 0
            elif raw_anom:
                fault_w[i] = True
                self.consec_w_fault[i] += 1
                if self.consec_w_fault[i] <= 4 and not is_frozen:
                    short_fix_w[i] = True
            else:
                self.consec_w_fault[i] = 0

        self.prev_raw_w = np.array([obs8_raw[4 + i] if w_fin[i] else np.nan for i in range(4)])
        trq_fin = bool(np.all(np.isfinite(t_row)))
        if not trq_fin:
            t_row = self.last_good_trq.copy()

        n_w_bad = sum(fault_w)
        any_fault = (n_w_bad > 0) or (n_core_bad > 0) or (not trq_fin)

        if self.clean_mode == "S1":
            if any_fault:
                return np.zeros(8), np.zeros_like(t_row), np.zeros(8, dtype=bool), False, False, 3
            self.last_good_8 = row.copy()
            self.last_good_trq = t_row.copy()
            return row, t_row, chan_v8, True, True, 0

        # S2: L0 / L1 / L2 / L3
        if n_core_bad >= 2 or n_w_bad >= 3:
            return np.zeros(8), np.zeros_like(t_row), np.zeros(8, dtype=bool), False, False, 3

        for i in range(4):
            ch = 4 + i
            if not fault_w[i]:
                self.last_good_8[ch] = row[ch]
            elif short_fix_w[i]:
                v_pred = self.last_good_8[ch] * rpm2mps + ax_mps2 * p.dt
                row[ch] = max(0.0, v_pred / rpm2mps)
                chan_v8[ch] = True
                lvl = max(lvl, 1)
            else:
                row[ch] = 0.0
                chan_v8[ch] = False
                lvl = max(lvl, 2)

        for c in range(4):
            if core_fin[c]:
                self.last_good_8[c] = row[c]
            else:
                lvl = max(lvl, 1)

        if trq_fin:
            self.last_good_trq = t_row.copy()
        else:
            trq_v = False
            t_row[:] = 0.0
            lvl = max(lvl, 2)

        return row, t_row, chan_v8, trq_v, valid_sample, lvl

    def _physics_single_tick(self, row8: np.ndarray, t_row: np.ndarray, cv8: np.ndarray, trq_v: bool, first_step: bool):
        p = self.p
        dt = p.dt

        delta_sw = math.radians(row8[0])
        r = math.radians(row8[1])
        ax = row8[2] * p.g
        ay = row8[3] * p.g
        delta_f = delta_sw / p.steer_ratio
        deltas = np.array([delta_f, delta_f, 0.0, 0.0])

        w_val = cv8[4:8]
        omega = np.where(w_val, row8[4:8] * (math.pi / 30.0), 0.0)

        if first_step:
            self.prev_dsw = delta_sw
            self.d_dsw = 0.0
            self.prev_r = r
            self.dr = 0.0
            self.prev_om = omega.copy()
            self.prev_wv = w_val.copy()
            self.d_om = np.zeros(4, dtype=np.float64)
            y_off = np.array([0.5 * p.tf, -0.5 * p.tf, 0.5 * p.tr, -0.5 * p.tr])
            self.vx_hat = max(float(np.median(p.re * omega[w_val] + y_off[w_val] * r)) if np.any(w_val) else 10.0, 1.0)
            self.vy_kin = 0.0
            self.last_exc_step = -999
        else:
            self.d_dsw = 0.65 * self.d_dsw + 0.35 * ((delta_sw - self.prev_dsw) / dt)
            self.prev_dsw = delta_sw
            self.dr = 0.75 * self.dr + 0.25 * ((r - self.prev_r) / dt)
            self.prev_r = r
            for i in range(4):
                if w_val[i] and self.prev_wv[i]:
                    self.d_om[i] = 0.70 * self.d_om[i] + 0.30 * ((omega[i] - self.prev_om[i]) / dt)
                    self.prev_om[i] = omega[i]
                else:
                    self.d_om[i] = ax / p.re
                    if w_val[i]:
                        self.prev_om[i] = omega[i]
            self.prev_wv = w_val.copy()

        fz_fl = p.mass * p.g * (p.lr / (2 * p.wheelbase)) - p.mass * ax * (p.hg / (2 * p.wheelbase)) - p.mass * ay * (p.hg * p.lr / (p.wheelbase * p.tf))
        fz_fr = p.mass * p.g * (p.lr / (2 * p.wheelbase)) - p.mass * ax * (p.hg / (2 * p.wheelbase)) + p.mass * ay * (p.hg * p.lr / (p.wheelbase * p.tf))
        fz_rl = p.mass * p.g * (p.lf / (2 * p.wheelbase)) + p.mass * ax * (p.hg / (2 * p.wheelbase)) - p.mass * ay * (p.hg * p.lf / (p.wheelbase * p.tr))
        fz_rr = p.mass * p.g * (p.lf / (2 * p.wheelbase)) + p.mass * ax * (p.hg / (2 * p.wheelbase)) + p.mass * ay * (p.hg * p.lf / (p.wheelbase * p.tr))
        fz = np.clip(np.array([fz_fl, fz_fr, fz_rl, fz_rr]), 250.0, 9500.0)
        fz_tot = float(np.sum(fz))

        # Universal torque adaptation
        if not trq_v or self.torque_mode == "0_none":
            t_tot, t_ax, t_w = 0.0, np.zeros(2), np.zeros(4)
            topo = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        elif self.torque_mode == "4_wheel" and len(t_row) == 4:
            t_w = t_row
            t_ax = np.array([t_w[0] + t_w[1], t_w[2] + t_w[3]])
            t_tot = float(np.sum(t_w))
            topo = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        elif self.torque_mode == "2_axle":
            t_ax = np.array([t_row[0] + t_row[1], t_row[2] + t_row[3]]) if len(t_row) == 4 else t_row[:2]
            t_w = np.array([0.5 * t_ax[0], 0.5 * t_ax[0], 0.5 * t_ax[1], 0.5 * t_ax[1]])
            t_tot = float(t_ax[0] + t_ax[1])
            topo = np.array([1.0, 1.0, 0.0], dtype=np.float32)
        else:
            # '1_total' single-motor / total torque!
            t_tot = float(np.sum(t_row))
            t_w = t_tot * (fz / fz_tot)
            t_ax = np.array([t_w[0] + t_w[1], t_w[2] + t_w[3]])
            topo = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        sum_dw = float(np.sum(np.where(w_val, self.d_om, ax / p.re)))
        fx_tot_inv = (t_tot - p.iw * sum_dw - p.c_rr * p.re * fz_tot) / p.re if (trq_v and topo[0] > 0.5) else (p.mass * ax)
        fx_w_nom = (t_w - p.iw * self.d_om - p.c_rr * p.re * fz) / p.re if (trq_v and topo[0] > 0.5) else ((fz / fz_tot) * p.mass * ax)

        fxf_est = fx_w_nom[0] + fx_w_nom[1]
        cos_df = max(math.cos(delta_f), 0.85)
        fy_f_inv = (p.lr * (p.mass * ay - fxf_est * math.sin(delta_f)) + p.iz * self.dr) / (p.wheelbase * cos_df)
        fy_r_inv = (p.lf * (p.mass * ay - fxf_est * math.sin(delta_f)) - p.iz * self.dr) / p.wheelbase

        y_off = np.array([0.5 * p.tf, -0.5 * p.tf, 0.5 * p.tr, -0.5 * p.tr])
        x_off = np.array([p.lf, p.lf, -p.lr, -p.lr])

        if not first_step:
            vx_pred = self.vx_hat + (ax + self.vy_kin * r) * dt
            if np.any(w_val):
                ck_t = np.interp(fz, self.tire.fz_grid, self.tire.c_kappa)
                kap_nom = np.clip(fx_w_nom / np.maximum(ck_t, 2e4), -0.05, 0.05)
                v_cand = (p.re * omega / (1.0 + kap_nom)) * np.cos(deltas) + y_off * r
                util_x = np.abs(fx_w_nom) / fz
                spin_p = np.abs(p.re * self.d_om - ax) / 3.0
                w_anc = np.where(w_val, np.exp(-4.5 * util_x - 1.8 * spin_p), 0.0)
                ws = float(np.sum(w_anc))
                if ws > 1e-8:
                    vx_anc = float(np.sum(w_anc * v_cand) / ws)
                    av = float(np.clip(0.18 * math.exp(-5.0 * max(0.0, float(np.min(util_x[w_val])) - 0.08) - 2.0 * max(0.0, float(np.min(spin_p[w_val])) - 0.25)), 0.008, 0.18))
                    self.vx_hat = max(1.0, (1.0 - av) * vx_pred + av * vx_anc)
                else:
                    self.vx_hat = max(1.0, vx_pred)
            else:
                self.vx_hat = max(1.0, vx_pred)
            sf = math.exp(-((ay / 0.6) ** 2 + (r / 0.05) ** 2))
            leak = 0.12 + 2.20 * sf
            self.vy_kin = float(np.clip((1.0 - leak * dt) * self.vy_kin + (ay - self.vx_hat * r) * dt, -0.45 * self.vx_hat, 0.45 * self.vx_hat))

        beta_kin = math.atan2(self.vy_kin, max(self.vx_hat, 1.5))
        vx_w = self.vx_hat - y_off * r
        vy_w = self.vy_kin + x_off * r
        v_long_w = np.maximum(vx_w * np.cos(deltas) + vy_w * np.sin(deltas), 1.0)
        v_lat_w = -vx_w * np.sin(deltas) + vy_w * np.cos(deltas)

        lam = np.where(w_val, np.clip((p.re * omega - v_long_w) / v_long_w, -0.65, 0.65), 0.0)
        alp0 = np.clip(np.arctan2(v_lat_w, v_long_w), -math.radians(24.0), math.radians(24.0))

        fx_ref, fy_ref, sx, sy, s_mu = self.tire.eval_ref_and_obs_np(lam[None, :], alp0[None, :], fz[None, :])
        fx_ref, fy_ref, sx, sy, s_mu = fx_ref[0], fy_ref[0], sx[0], sy[0], s_mu[0]
        fx_ref = np.where(w_val, fx_ref, 0.0)
        sx = np.where(w_val, sx, 0.0)
        s_mu = np.clip(sx + sy, 0.0, 1.20)

        valid_fz_sum = max(float(np.sum(np.where(w_val, fz, 0.0))), 800.0)
        fx_tot_sc = fx_tot_inv * (valid_fz_sum / fz_tot)
        fx_ref_tot = float(np.sum(fx_ref))
        dfx_tot_n = float(np.clip((fx_tot_sc - fx_ref_tot) / valid_fz_sum, -1.5, 1.5))
        imp_mux_tot = float(np.clip(abs(fx_tot_sc) / (abs(fx_ref_tot) + 180.0), 0.0, 1.35))

        dfx_w_n = np.where(w_val, np.clip((fx_w_nom - fx_ref) / fz, -1.5, 1.5), dfx_tot_n)
        fy_f_ref, fy_r_ref = fy_ref[0] + fy_ref[1], fy_ref[2] + fy_ref[3]
        fz_f_sum, fz_r_sum = fz[0] + fz[1], fz[2] + fz[3]
        dfy_fn = float(np.clip((fy_f_inv - fy_f_ref) / fz_f_sum, -1.5, 1.5))
        dfy_rn = float(np.clip((fy_r_inv - fy_r_ref) / fz_r_sum, -1.5, 1.5))
        imp_muy_f = float(np.clip(abs(fy_f_inv) / (abs(fy_f_ref) + 160.0), 0.0, 1.35))
        imp_muy_r = float(np.clip(abs(fy_r_inv) / (abs(fy_r_ref) + 160.0), 0.0, 1.35))
        mu_util_veh = float(np.clip(math.hypot(abs(fx_tot_inv) / fz_tot, abs(p.mass * ay) / fz_tot), 0.0, 1.35))

        s_bar_t = float(np.mean(s_mu))
        res_t = np.array([dfx_tot_n, dfy_fn, dfy_rn], dtype=np.float64)
        if s_bar_t >= 0.08:
            self.last_exc_step = self.step_idx
        age_s = min(2.0, (self.step_idx - self.last_exc_step) * dt) if self.last_exc_step >= 0 else 2.0

        if first_step:
            self.buf_sbar = np.full(self.win_max, s_bar_t, dtype=np.float64)
            self.buf_res = np.repeat(res_t[None, :], self.win_max, axis=0)
        else:
            self.buf_sbar[:-1] = self.buf_sbar[1:]
            self.buf_sbar[-1] = s_bar_t
            self.buf_res[:-1] = self.buf_res[1:]
            self.buf_res[-1] = res_t

        s_sh_mean = float(np.mean(self.buf_sbar[-25:]))
        s_lg_max = float(np.max(self.buf_sbar))
        ws_sh = self.buf_sbar[-25:] + 0.01
        r_sh = np.sum(self.buf_res[-25:] * ws_sh[:, None], axis=0) / np.sum(ws_sh)
        ws_old = self.buf_sbar[:-25] + 0.01
        r_old = np.sum(self.buf_res[:-25] * ws_old[:, None], axis=0) / np.sum(ws_old)
        exc_gate = min(1.0, float(np.max(self.buf_sbar[-25:])) / 0.10) * min(1.0, float(np.max(self.buf_sbar[:-25])) / 0.10)
        d_jump = float(np.linalg.norm(r_sh - r_old)) * exc_gate if self.step_idx >= 25 else 0.0

        g_t = np.array([
            self.vx_hat / 25.0, abs(ay) / p.g, abs(ax) / p.g, abs(r), abs(self.d_dsw),
            s_sh_mean, s_lg_max, age_s / 2.0, d_jump, float(np.mean(w_val.astype(np.float64))),
        ], dtype=np.float32)

        x_t = np.concatenate([
            [delta_sw, self.d_dsw, r, self.dr / 5.0, ax / p.g, ay / p.g, self.vx_hat / 25.0, beta_kin * 5.0, (ay - self.vx_hat * r) / p.g],
            np.where(w_val, omega * p.re / 20.0, self.vx_hat / 20.0),
            [t_tot / 400.0],
            t_ax / 300.0,
            fz / 4000.0,
            lam * 5.0,
            [dfx_tot_n],
            dfx_w_n,
            [dfy_fn, dfy_rn, imp_mux_tot, imp_muy_f, imp_muy_r, mu_util_veh],
            s_mu,
            w_val.astype(np.float32),
            [float(trq_v)],
            topo,
        ]).astype(np.float32)

        return x_t, g_t, s_mu

    @torch.no_grad()
    def step(self, obs8_raw, torque_raw) -> dict:
        """Execute ONE 10 ms (100 Hz) causal step returning fixed 0.25s, 2.00s, AND Condition-Adaptive outputs!"""
        first = not self._initialized
        obs8_arr = np.asarray(obs8_raw, dtype=np.float64)
        trq_arr = np.asarray(torque_raw, dtype=np.float64)

        row_c, trq_c, cv8, trq_v, valid_out, lvl = self._clean_single_tick(obs8_arr, trq_arr, first_step=first)

        if not valid_out:
            # S1 whole-sample rejection or L3 rejection: output explicit NaN / invalid flag!
            self.step_idx += 1
            return {
                "valid_output": False,
                "clean_level": int(lvl),
                "beta_025_deg": float("nan"), "mu_025": [float("nan")] * 4,
                "beta_200_deg": float("nan"), "mu_200": [float("nan")] * 4,
                "beta_adap_deg": float("nan"), "mu_adap": [float("nan")] * 4,
                "win_beta_s": 0.0, "win_mu_s": 0.0,
            }

        x_t, g_t, s_mu = self._physics_single_tick(row_c, trq_c, cv8, trq_v, first_step=first)
        if first:
            self.buf_x = np.repeat(x_t[None, :], self.win_max, axis=0)
            self._initialized = True
        else:
            self.buf_x[:-1] = self.buf_x[1:]
            self.buf_x[-1] = x_t

        x_gpu = torch.from_numpy(self.buf_x[None, :, :]).to(self.device)
        b_all, m_all = self.model.forward_all_four_windows(x_gpu)
        b4 = np.rad2deg(b_all[0].cpu().numpy())  # (4,)
        m4 = m_all[0].cpu().numpy()              # (4, 4)

        diff_sl = float(np.mean(np.abs(m4[0] - m4[3])))
        kb = self.sel_beta.step_online(g_t)
        km = self.sel_mu.step_online(g_t, mu_short_long_diff=diff_sl)

        self.step_idx += 1
        return {
            "valid_output": True,
            "clean_level": int(lvl),
            "beta_025_deg": float(b4[0]),
            "mu_025": m4[0].tolist(),
            "beta_050_deg": float(b4[1]),
            "mu_050": m4[1].tolist(),
            "beta_100_deg": float(b4[2]),
            "mu_100": m4[2].tolist(),
            "beta_200_deg": float(b4[3]),
            "mu_200": m4[3].tolist(),
            "beta_adap_deg": float(b4[kb]),
            "mu_adap": m4[km].tolist(),
            "win_beta_s": float(WINDOW_SECONDS[kb]),
            "win_mu_s": float(WINDOW_SECONDS[km]),
            "d_jump": float(g_t[8]),
            "age_exc_s": float(g_t[7] * 2.0),
        }

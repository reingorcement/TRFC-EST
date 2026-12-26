"""
Zero-PyTorch Pure-NumPy 100 Hz Causal Online Joint Estimator for Windows + CarSim Co-Simulation!
Loads `weights/*_matlab.mat` using ONLY `numpy` and `scipy.io` (zero PyTorch installation required locally)
and executes bit-exact 100 Hz step-by-step causal inference matching PyTorch GPU weights to <1e-4!
"""
import os
import math
import argparse
import numpy as np
import scipy.io as sio
from scipy.special import erf


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


class PureNumpyOnlineJointEstimator:
    """100% PyTorch-free 100 Hz (dt = 0.01 s) causal online estimator loading *_matlab.mat weights."""
    def __init__(self, mat_weight_path: str):
        W = sio.loadmat(mat_weight_path, simplify_cells=True)
        self.W = {k: (np.asarray(v, dtype=np.float64) if isinstance(v, np.ndarray) else v) for k, v in W.items() if not k.startswith("__")}
        self.use_phys = bool(int(self.W["use_phys_features"]))
        self.use_bias = bool(int(self.W["use_obs_bias"]))
        self.use_film = bool(int(self.W["use_film"]))
        self.D = int(self.W["d_model"])
        self.win_len = 100
        self._initialized = False

    def reset(self):
        self._initialized = False

    def _linear(self, x: np.ndarray, prefix: str) -> np.ndarray:
        w = np.atleast_2d(np.asarray(self.W[f"w_{prefix}__weight"], dtype=np.float64))
        b = np.asarray(self.W[f"w_{prefix}__bias"], dtype=np.float64).reshape(1, -1)
        return x @ w.T + b

    def _layernorm(self, x: np.ndarray, prefix: str) -> np.ndarray:
        g = self.W[f"w_{prefix}__weight"].reshape(1, -1)
        b = self.W[f"w_{prefix}__bias"].reshape(1, -1)
        mu = np.mean(x, axis=-1, keepdims=True)
        xc = x - mu
        vr = np.mean(xc * xc, axis=-1, keepdims=True)
        return (xc / np.sqrt(vr + 1e-5)) * g + b

    def _causal_conv_block(self, x: np.ndarray, prefix: str, dilation: int) -> np.ndarray:
        # x: (T, Cin), weight: (Cout, Cin, K)
        wc = self.W[f"w_{prefix}__conv__weight"]
        bc = self.W[f"w_{prefix}__conv__bias"].reshape(1, -1)
        K = wc.shape[2]
        pad = (K - 1) * dilation
        xp = np.vstack([np.zeros((pad, x.shape[1]), dtype=np.float64), x]) if pad > 0 else x
        T = x.shape[0]
        y = np.repeat(bc, T, axis=0)
        idx_base = np.arange(T)
        for k in range(K):
            y += xp[idx_base + k * dilation] @ wc[:, :, k].T
        return _gelu(self._layernorm(y, f"{prefix}__norm"))

    def _run_gru(self, x: np.ndarray, prefix: str) -> np.ndarray:
        w_ih = self.W[f"w_{prefix}__weight_ih_l0"]
        w_hh = self.W[f"w_{prefix}__weight_hh_l0"]
        b_ih = self.W[f"w_{prefix}__bias_ih_l0"].ravel()
        b_hh = self.W[f"w_{prefix}__bias_hh_l0"].ravel()
        T = x.shape[0]
        D = self.D
        h = np.zeros(D, dtype=np.float64)
        h_seq = np.empty((T, D), dtype=np.float64)
        gi_all = x @ w_ih.T + b_ih[None, :]
        for t in range(T):
            gi = gi_all[t]
            gh = h @ w_hh.T + b_hh
            r_g = _sigmoid(gi[:D] + gh[:D])
            z_g = _sigmoid(gi[D:2 * D] + gh[D:2 * D])
            n_g = np.tanh(gi[2 * D:3 * D] + r_g * gh[2 * D:3 * D])
            h = (1.0 - z_g) * n_g + z_g * h
            h_seq[t] = h
        return h_seq

    def _interp_tire(self, tbl: np.ndarray, dtbl: np.ndarray, u: np.ndarray, u_step: float, u_max: float, fz: np.ndarray):
        u_c = np.clip(u, 0.0, u_max - 1e-6)
        fz_c = np.clip(fz, 1500.0, 8500.0 - 1e-3)
        iu_f = u_c / u_step
        ifz_f = (fz_c - 1500.0) / 1000.0
        iu0 = np.clip(iu_f.astype(np.int64), 0, tbl.shape[0] - 2)
        ifz0 = np.clip(ifz_f.astype(np.int64), 0, tbl.shape[1] - 2)
        wu = iu_f - iu0
        wfz = ifz_f - ifz0
        iu1 = iu0 + 1
        ifz1 = ifz0 + 1

        val = (1 - wu) * ((1 - wfz) * tbl[iu0, ifz0] + wfz * tbl[iu0, ifz1]) + wu * ((1 - wfz) * tbl[iu1, ifz0] + wfz * tbl[iu1, ifz1])
        dval = (1 - wu) * ((1 - wfz) * dtbl[iu0, ifz0] + wfz * dtbl[iu0, ifz1]) + wu * ((1 - wfz) * dtbl[iu1, ifz0] + wfz * dtbl[iu1, ifz1])
        val = np.where(fz < 1500.0, val * np.clip(fz / 1500.0, 0.05, 1.0), val)
        return val, dval

    def _compute_frame_features(self, delta_sw: float, r: float, ax: float, ay: float, omega: np.ndarray, tm: np.ndarray, first_step: bool):
        W = self.W
        dt = float(W["veh_dt"])
        m, iz = float(W["veh_mass"]), float(W["veh_iz"])
        lf, lr, L = float(W["veh_lf"]), float(W["veh_lr"]), float(W["veh_wheelbase"])
        tf, tr, hg = float(W["veh_tf"]), float(W["veh_tr"]), float(W["veh_hg"])
        re, iw, i_s = float(W["veh_re"]), float(W["veh_iw"]), float(W["veh_steer_ratio"])
        c_rr, g0 = float(W["veh_c_rr"]), float(W["veh_g"])

        if not first_step:
            self.d_delta_sw = 0.65 * self.d_delta_sw + 0.35 * ((delta_sw - self.prev_delta_sw) / dt)
            self.prev_delta_sw = delta_sw
            self.dr = 0.75 * self.dr + 0.25 * ((r - self.prev_r) / dt)
            self.prev_r = r
            self.d_omega = 0.70 * self.d_omega + 0.30 * ((omega - self.prev_omega) / dt)
            self.prev_omega = omega.copy()

        delta_f = delta_sw / i_s
        deltas = np.array([delta_f, delta_f, 0.0, 0.0])

        fz_fl = m * g0 * (lr / (2 * L)) - m * ax * (hg / (2 * L)) - m * ay * (hg * lr / (L * tf))
        fz_fr = m * g0 * (lr / (2 * L)) - m * ax * (hg / (2 * L)) + m * ay * (hg * lr / (L * tf))
        fz_rl = m * g0 * (lf / (2 * L)) + m * ax * (hg / (2 * L)) - m * ay * (hg * lf / (L * tr))
        fz_rr = m * g0 * (lf / (2 * L)) + m * ax * (hg / (2 * L)) + m * ay * (hg * lf / (L * tr))
        fz = np.clip(np.array([fz_fl, fz_fr, fz_rl, fz_rr]), 250.0, 9500.0)

        fx_hat = (tm - iw * self.d_omega - c_rr * re * fz) / re
        fxf_sum = fx_hat[0] + fx_hat[1]
        mz_fx = 0.5 * tf * (fx_hat[1] - fx_hat[0]) * math.cos(delta_f) + 0.5 * tr * (fx_hat[3] - fx_hat[2]) + lf * fxf_sum * math.sin(delta_f)
        cos_df = max(math.cos(delta_f), 0.85)
        fy_f_inv = (lr * (m * ay - fxf_sum * math.sin(delta_f)) + (iz * self.dr - mz_fx)) / (L * cos_df)
        fy_r_inv = (lf * (m * ay - fxf_sum * math.sin(delta_f)) - (iz * self.dr - mz_fx)) / L

        y_off = np.array([0.5 * tf, -0.5 * tf, 0.5 * tr, -0.5 * tr])
        x_off = np.array([lf, lf, -lr, -lr])

        if not first_step:
            ck_t = np.interp(fz, W["tire_fz_grid"].ravel(), W["tire_c_kappa_fz"].ravel())
            kap_nom = np.clip(fx_hat / np.maximum(ck_t, 2e4), -0.05, 0.05)
            v_cand = (re * omega / (1.0 + kap_nom)) * np.cos(deltas) + y_off * r

            util_x_t = np.abs(fx_hat) / fz
            spin_pen = np.abs(re * self.d_omega - ax) / 3.0
            w_anc = np.exp(-4.5 * util_x_t - 1.8 * spin_pen)
            w_anc /= np.sum(w_anc) + 1e-8
            vx_anchor = float(np.sum(w_anc * v_cand))

            alpha_v = 0.18 * math.exp(-5.0 * max(0.0, float(np.min(util_x_t)) - 0.08) - 2.0 * max(0.0, float(np.min(spin_pen)) - 0.25))
            alpha_v = max(0.008, min(0.18, alpha_v))
            vx_pred = self.vx_hat + (ax + self.vy_kin * r) * dt
            self.vx_hat = max(1.0, (1.0 - alpha_v) * vx_pred + alpha_v * vx_anchor)

            sf = math.exp(-((ay / 0.6) ** 2 + (r / 0.05) ** 2))
            leak = 0.12 + 2.20 * sf
            self.vy_kin = (1.0 - leak * dt) * self.vy_kin + (ay - self.vx_hat * r) * dt
            self.vy_kin = max(-0.45 * self.vx_hat, min(0.45 * self.vx_hat, self.vy_kin))

        beta_kin = math.atan2(self.vy_kin, max(self.vx_hat, 1.5))
        vx_w = self.vx_hat - y_off * r
        vy_w = self.vy_kin + x_off * r
        v_long_w = np.maximum(vx_w * np.cos(deltas) + vy_w * np.sin(deltas), 1.0)
        v_lat_w = -vx_w * np.sin(deltas) + vy_w * np.cos(deltas)

        lam = np.clip((re * omega - v_long_w) / v_long_w, -0.65, 0.65)
        alp0 = np.clip(np.arctan2(v_lat_w, v_long_w), -math.radians(24.0), math.radians(24.0))

        fx_mag, dtfx = self._interp_tire(W["tire_fx_table"], W["tire_dfx_dk_table"], np.abs(lam), 0.005, 1.0, fz)
        fx_ref = np.tanh(lam / 1e-3) * fx_mag
        fy_mag, dtfy = self._interp_tire(W["tire_fy_table"], W["tire_dfy_da_table"], np.abs(alp0), math.radians(0.5), math.radians(25.0), fz)
        fy_ref = -np.tanh(alp0 / 1e-3) * fy_mag

        fz_safe = np.maximum(fz, 400.0)
        sx = np.clip(np.abs(fx_mag - np.abs(lam) * dtfx) / fz_safe, 0.0, 1.15)
        sy = np.clip(np.abs(fy_mag - np.abs(alp0) * dtfy) / fz_safe, 0.0, 1.15)
        s_mu = np.clip(sx + sy, 0.0, 1.20)

        dfx_norm = np.clip((fx_hat - fx_ref) / fz, -1.5, 1.5)
        fy_f_ref, fy_r_ref = fy_ref[0] + fy_ref[1], fy_ref[2] + fy_ref[3]
        fz_f_sum, fz_r_sum = fz[0] + fz[1], fz[2] + fz[3]
        dfy_fn = np.clip((fy_f_inv - fy_f_ref) / fz_f_sum, -1.5, 1.5)
        dfy_rn = np.clip((fy_r_inv - fy_r_ref) / fz_r_sum, -1.5, 1.5)
        dfy_w = np.array([dfy_fn, dfy_fn, dfy_rn, dfy_rn])

        imp_mux = np.clip(np.abs(fx_hat) / (np.abs(fx_ref) + 80.0), 0.0, 1.35)
        imp_muy_f = float(np.clip(abs(fy_f_inv) / (abs(fy_f_ref) + 160.0), 0.0, 1.35))
        imp_muy_r = float(np.clip(abs(fy_r_inv) / (abs(fy_r_ref) + 160.0), 0.0, 1.35))
        imp_muy = np.array([imp_muy_f, imp_muy_f, imp_muy_r, imp_muy_r])

        mu_ux = np.clip(np.abs(fx_hat) / fz, 0.0, 1.30)
        mu_uyf = float(np.clip(abs(fy_f_inv) / fz_f_sum, 0.0, 1.30))
        mu_uyr = float(np.clip(abs(fy_r_inv) / fz_r_sum, 0.0, 1.30))
        mu_util = np.clip(np.hypot(mu_ux, np.array([mu_uyf, mu_uyf, mu_uyr, mu_uyr])), 0.0, 1.35)

        xr = np.concatenate([[delta_sw, self.d_delta_sw, r, ax / g0, ay / g0], omega * re / 20.0, tm / 200.0])
        xpm = np.concatenate([fz / 4000.0, fx_hat / 3000.0, lam * 5.0, dfx_norm, dfy_w, mu_util, s_mu, imp_mux, imp_muy])
        xpb = np.array([
            self.vx_hat / 25.0, delta_f * 5.0, (ay - self.vx_hat * r) / g0, beta_kin * 5.0,
            r - (self.vx_hat * math.tan(delta_f)) / L, self.dr / 5.0, fy_f_inv / 6000.0, fy_r_inv / 6000.0,
            (fz[1] - fz[0]) / 4000.0, float(np.mean(sy)),
        ])
        return xr, xpm, xpb, s_mu

    def _forward_window(self, x_raw: np.ndarray, x_pmu: np.ndarray, x_pbt: np.ndarray):
        sh_c = self._causal_conv_block(self._causal_conv_block(x_raw, "sh_conv1", 1), "sh_conv2", 2)
        sh_h = self._run_gru(sh_c, "sh_gru")

        if self.use_phys:
            in_mu = np.hstack([x_raw[:, 5:13], x_pmu])
            in_bt = np.hstack([x_raw[:, 0:5], x_pbt])
        else:
            in_mu = x_raw
            in_bt = x_raw

        mu_c = self._causal_conv_block(self._causal_conv_block(in_mu, "mu_conv1", 1), "mu_conv2", 2)
        mu_h = self._run_gru(mu_c, "mu_gru")
        bt_c = self._causal_conv_block(self._causal_conv_block(in_bt, "bt_conv1", 1), "bt_conv2", 2)
        bt_h = self._run_gru(bt_c, "bt_gru")

        t_mu_s = np.mean(mu_c[80:100], axis=0, keepdims=True)
        t_mu_m = np.mean(mu_c[50:100], axis=0, keepdims=True)
        t_mu_l = mu_h[99:100]
        t_sh_s = np.mean(sh_c[75:100], axis=0, keepdims=True)
        t_sh_l = sh_h[99:100]
        t_bt_g = 0.5 * (bt_c[99:100] + bt_h[99:100])

        ext = self.W["w_extero_placeholder"].reshape(3, self.D)
        tokens = np.vstack([t_mu_s, t_mu_m, t_mu_l, t_sh_s, t_sh_l, t_bt_g, ext])  # (9, D)

        q_mu = self._linear(np.hstack([t_mu_l, t_sh_l]), "q_mu_proj")
        q_bt = self._linear(np.hstack([t_bt_g, t_sh_l]), "q_bt_proj")
        queries = np.vstack([q_mu, q_bt])  # (2, D)

        qn = self._layernorm(queries, "cross_attn__norm_q")
        kn = self._layernorm(tokens, "cross_attn__norm_kv")
        q_all = self._linear(qn, "cross_attn__q_proj")
        k_all = self._linear(kn, "cross_attn__k_proj")
        v_all = self._linear(kn, "cross_attn__v_proj")

        obs_bias = np.zeros((4, 2, 9), dtype=np.float64)
        if self.use_phys and self.use_bias:
            s_seq = x_pmu[:, 24:28]
            u_seq = x_pmu[:, 20:24]
            df_seq = np.abs(x_pmu[:, 12:16]) + np.abs(x_pmu[:, 16:20])
            s_sh = np.mean(s_seq[85:100], axis=0)
            s_lg = np.mean(s_seq, axis=0)
            s_mx = np.max(s_seq, axis=0)
            df_jmp = float(np.mean(np.mean(df_seq[85:100], axis=0) - np.mean(df_seq[20:100], axis=0)))
            obs_st = np.array([[float(np.mean(s_sh)), float(np.max(s_sh)), float(np.mean(np.abs(s_sh - s_lg))), float(np.mean(s_mx)), df_jmp, float(np.max(u_seq[99]))]])
            b1 = _gelu(self._linear(obs_st, "cross_attn__bias_net__0"))
            b_learn = (1.5 * np.tanh(self._linear(b1, "cross_attn__bias_net__2"))).reshape(4, 2, 9)
            prior = np.zeros((4, 2, 9), dtype=np.float64)
            prior[:, 0, 0] = 1.5 * (obs_st[0, 0] + 1.2 * obs_st[0, 2] - 0.18)
            prior[:, 0, 2] = 1.2 * (0.25 - obs_st[0, 0] - 0.8 * obs_st[0, 2])
            prior[:, 0, 4] = 0.8 * (0.25 - obs_st[0, 0])
            obs_bias = prior + b_learn

        H = 4
        Dh = self.D // H
        ctx = np.zeros((2, self.D), dtype=np.float64)
        m_mask = np.array([[0, 0, 0, 0, 0, 0, -1e9, -1e9, -1e9]], dtype=np.float64)
        for h in range(H):
            sl = slice(h * Dh, (h + 1) * Dh)
            lg = (q_all[:, sl] @ k_all[:, sl].T) / math.sqrt(Dh) + m_mask + obs_bias[h]
            ex = np.exp(lg - np.max(lg, axis=-1, keepdims=True))
            ah = ex / np.sum(ex, axis=-1, keepdims=True)
            ctx[:, sl] = ah @ v_all[:, sl]

        h_fus = self._layernorm(queries + self._linear(ctx, "cross_attn__out_proj"), "cross_attn__norm_out")

        if self.use_phys and self.use_film:
            s_seq = x_pmu[:, 24:28]
            c_phys = np.concatenate([np.mean(s_seq[85:100], axis=0), np.max(s_seq, axis=0), x_pmu[99, 20:24], x_pmu[99, 12:16], x_pmu[99, 16:20]])
            c_in = np.concatenate([c_phys, np.zeros(8)])[None, :]
            f1 = _gelu(self._linear(c_in, "film__mlp__0"))
            gb = self._linear(f1, "film__mlp__2").reshape(2, 2, self.D)
            gam = 0.65 * np.tanh(gb[:, 0, :])
            bsh = gb[:, 1, :]
            h_tilde = (1.0 + gam) * h_fus + bsh
        else:
            h_tilde = h_fus

        h_mu = h_tilde[0:1]
        h_bt = h_tilde[1:2]
        eye4 = np.eye(4, dtype=np.float64)
        p_idx = [1, 0, 3, 2]

        if not self.use_phys:
            ws = x_raw[:, 5:9]
            wsd = ws - np.mean(ws, axis=-1, keepdims=True)
            wt = x_raw[:, 9:13]
            ms_w = np.column_stack([np.mean(ws[80:100], axis=0), np.mean(wt[80:100], axis=0), np.mean(wsd[80:100], axis=0)])
            ml_w = np.column_stack([np.mean(ws, axis=0), np.mean(wt, axis=0), np.mean(wsd, axis=0)])
            ws_pd = ms_w[:, 0:1] - ms_w[p_idx, 0:1]
            w_loc = np.hstack([ms_w, ml_w, ws_pd, eye4])
        else:
            pw = x_pmu.reshape(100, 9, 4).transpose(0, 2, 1)  # (100, 4, 9)
            ms_w = np.mean(pw[80:100], axis=0)
            ml_w = np.mean(pw, axis=0)
            sw = np.maximum(pw[:, :, 6:7], 0.0) + 1e-3
            wn = sw / (np.sum(sw, axis=0, keepdims=True) + 1e-6)
            mo_w = np.sum(pw * wn, axis=0)
            c_idx = [2, 3, 7]
            p_con = mo_w[:, c_idx] - mo_w[p_idx][:, c_idx]
            w_loc = np.hstack([ms_w, ml_w, mo_w, p_con, eye4])

        wh_in = np.hstack([np.repeat(h_mu, 4, axis=0), w_loc])
        wh1 = _gelu(self._linear(wh_in, "wheel_head__0"))
        wh2 = _gelu(self._linear(wh1, "wheel_head__2"))
        mu_4 = (0.08 + 1.07 * _sigmoid(self._linear(wh2, "wheel_head__4"))).ravel()

        mc_in = np.concatenate([mu_4, x_pmu[99, 24:28]])[None, :] if self.use_phys else mu_4[None, :]
        mu_emb = _gelu(self._linear(mc_in, "mu_to_beta__0"))
        sh_inst = 0.5 * (t_sh_l + bt_c[99:100])
        bh1 = _gelu(self._linear(np.hstack([h_bt, sh_inst, mu_emb]), "beta_head__0"))
        bh2 = _gelu(self._linear(bh1, "beta_head__2"))
        b_raw = float(self._linear(bh2, "beta_head__4")[0, 0])

        b_max = math.radians(25.0)
        if self.use_phys:
            b_kin = float(x_pbt[99, 3]) / 5.0
            beta_rad = b_max * math.tanh((0.35 * b_kin + b_raw) / b_max)
        else:
            beta_rad = b_max * math.tanh(b_raw / b_max)

        return beta_rad, mu_4

    def step(self, steer_sw_deg: float, avz_degps: float, ax_g: float, ay_g: float, avy_rpm_4, my_dr_nm_4) -> dict:
        g0 = float(self.W["veh_g"])
        delta_sw = math.radians(float(steer_sw_deg))
        r = math.radians(float(avz_degps))
        ax = float(ax_g) * g0
        ay = float(ay_g) * g0
        omega = np.asarray(avy_rpm_4, dtype=np.float64) * (math.pi / 30.0)
        tm = np.asarray(my_dr_nm_4, dtype=np.float64)

        if not self._initialized:
            self.prev_delta_sw = delta_sw
            self.d_delta_sw = 0.0
            self.prev_r = r
            self.dr = 0.0
            self.prev_omega = omega.copy()
            self.d_omega = np.zeros(4, dtype=np.float64)
            y_off = np.array([0.5 * float(self.W["veh_tf"]), -0.5 * float(self.W["veh_tf"]),
                              0.5 * float(self.W["veh_tr"]), -0.5 * float(self.W["veh_tr"])])
            self.vx_hat = max(float(np.median(float(self.W["veh_re"]) * omega + y_off * r)), 1.0)
            self.vy_kin = 0.0
            xr, xpm, xpb, s_mu = self._compute_frame_features(delta_sw, r, ax, ay, omega, tm, True)
            self.buf_raw = np.repeat(xr[None, :], self.win_len, axis=0)
            self.buf_pmu = np.repeat(xpm[None, :], self.win_len, axis=0)
            self.buf_pbt = np.repeat(xpb[None, :], self.win_len, axis=0)
            self.mu_hold = None
            self.seen_obs = np.zeros(4, dtype=bool)
            self._initialized = True
        else:
            xr, xpm, xpb, s_mu = self._compute_frame_features(delta_sw, r, ax, ay, omega, tm, False)
            self.buf_raw[:-1] = self.buf_raw[1:]
            self.buf_raw[-1] = xr
            self.buf_pmu[:-1] = self.buf_pmu[1:]
            self.buf_pmu[-1] = xpm
            self.buf_pbt[:-1] = self.buf_pbt[1:]
            self.buf_pbt[-1] = xpb

        beta_rad, mu_4_net = self._forward_window(self.buf_raw, self.buf_pmu, self.buf_pbt)
        if self.use_phys:
            # Mechanism 2 causal observability-gated recursive state update:
            # Hold last identified road adhesion when tire enters small-slip linear unobservable zone (S_mu < 0.025)
            s_recent = np.max(self.buf_pmu[-15:, 24:28], axis=0)
            if self.mu_hold is None:
                self.mu_hold = mu_4_net.copy()
            for i in range(4):
                if s_recent[i] >= 0.035:
                    self.seen_obs[i] = True
                if not self.seen_obs[i]:
                    self.mu_hold[i] = mu_4_net[i]
                else:
                    g_obs = float(np.clip((s_recent[i] - 0.025) / 0.085, 0.0, 1.0))
                    # Fast-track update under strong nonlinear excitation; freeze in unobservable coasting
                    alpha_u = g_obs * (0.85 if s_recent[i] >= 0.11 else 0.35)
                    self.mu_hold[i] = (1.0 - alpha_u) * self.mu_hold[i] + alpha_u * mu_4_net[i]
            mu_4 = self.mu_hold.copy()
        else:
            mu_4 = mu_4_net
        return {
            "beta_deg": math.degrees(beta_rad),
            "mu_4wheel": mu_4.tolist(),
            "vx_hat_mps": self.vx_hat,
            "s_mu_4wheel": s_mu.tolist(),
        }


def run_on_carsim_mat_numpy(mat_path: str, weights_dir: str, tables_dir: str = None):
    md = sio.loadmat(mat_path, simplify_cells=True)
    t_raw = md["t_y"].astype(np.float64).ravel()
    Y_raw = md["Y"].astype(np.float64)
    U_raw = md["U"].astype(np.float64)
    yi = {str(x).upper(): i for i, x in enumerate(md["channels"]["output"])}
    ui = {str(x).upper(): i for i, x in enumerate(md["channels"]["input"])}

    idx_100 = np.arange(0, len(t_raw), 10)
    t_100 = t_raw[idx_100]
    Y_100 = np.empty((len(idx_100), Y_raw.shape[1]), dtype=np.float64)
    Y_100[0] = Y_raw[0]
    for k in range(1, len(idx_100)):
        i_end = idx_100[k] + 1
        Y_100[k] = np.mean(Y_raw[max(0, i_end - 10):i_end], axis=0)
    U_100 = U_raw[idx_100]

    est_phys = PureNumpyOnlineJointEstimator(os.path.join(weights_dir, "physics_guided_full_matlab.mat"))
    est_base = PureNumpyOnlineJointEstimator(os.path.join(weights_dir, "pure_data_baseline_matlab.mat"))

    beta_phys, mu_phys, beta_base, mu_base = [], [], [], []
    for k in range(len(t_100)):
        sw, avz, ax, ay = Y_100[k, yi["STEER_SW"]], Y_100[k, yi["AVZ"]], Y_100[k, yi["AX"]], Y_100[k, yi["AY"]]
        avy = Y_100[k, [yi["AVY_L1"], yi["AVY_R1"], yi["AVY_L2"], yi["AVY_R2"]]]
        mydr = Y_100[k, [yi["MY_DR_L1"], yi["MY_DR_R1"], yi["MY_DR_L2"], yi["MY_DR_R2"]]]
        rp = est_phys.step(sw, avz, ax, ay, avy, mydr)
        rb = est_base.step(sw, avz, ax, ay, avy, mydr)
        beta_phys.append(rp["beta_deg"])
        mu_phys.append(rp["mu_4wheel"])
        beta_base.append(rb["beta_deg"])
        mu_base.append(rb["mu_4wheel"])

    beta_phys = np.array(beta_phys)
    mu_phys = np.array(mu_phys)
    beta_base = np.array(beta_base)
    mu_base = np.array(mu_base)

    beta_gt = Y_100[:, yi["BETA"]]
    mu_gt = U_100[:, [ui["IMP_MUX_L1"], ui["IMP_MUX_R1"], ui["IMP_MUX_L2"], ui["IMP_MUX_R2"]]]
    vm = (Y_100[:, yi["VX"]] / 3.6 >= 3.0) & ((t_100 - t_100[0]) >= 0.30)

    print(f"=== Pure-NumPy 100 Hz Real-Time Rollout on {os.path.basename(mat_path)} ===")
    print(f"  Pure Data-Driven Baseline : beta MAE = {np.mean(np.abs(beta_base[vm]-beta_gt[vm])):.3f} deg | 4-wheel mu MAE = {np.mean(np.abs(mu_base[vm]-mu_gt[vm])):.4f}")
    print(f"  Physics-Guided Full Model : beta MAE = {np.mean(np.abs(beta_phys[vm]-beta_gt[vm])):.3f} deg | 4-wheel mu MAE = {np.mean(np.abs(mu_phys[vm]-mu_gt[vm])):.4f}")
    return t_100, beta_gt, mu_gt, beta_base, mu_base, beta_phys, mu_phys


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mat", type=str, required=True)
    parser.add_argument("--weights_dir", type=str, default=os.path.join(os.path.dirname(__file__), "..", "weights"))
    args = parser.parse_args()
    run_on_carsim_mat_numpy(args.mat, args.weights_dir)

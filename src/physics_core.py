"""
Physics Knowledge Guidance Core Module (Mechanisms 1 & 2 + Differentiable E50 Tire Model)
Strictly aligned with Midterm Defense PPT (Slides P13-P15) & Midterm Report:
  - Strictly uses ONLY 12 onboard chassis CAN channels at 100 Hz:
      [Steer_SW_deg, AVz_degps, Ax_g, Ay_g, AVy_FL..RR_rpm, MY_DR_FL..RR_Nm]
  - Zero ground-truth leakage (Vx, Vy, Beta, Kappa, Alpha, Fz, Fx, Fy, Mu never used as inputs).
  - Exact CarSim E50 2D tabular tire surface (tables/FX.csv & tables/FY.csv) with
    CarSim Similarity Scaling and analytical observability partial derivatives S_{mu,i}.
"""
from dataclasses import dataclass
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class E50VehicleParams:
    mass: float = 1359.08          # Total vehicle mass m (kg)
    iz: float = 1805.08            # Yaw inertia I_z (kg*m^2)
    lf: float = 1.11687            # Front axle to CG l_f (m)
    lr: float = 1.18813            # CG to rear axle l_r (m)
    wheelbase: float = 2.3050      # L = l_f + l_r (m)
    tf: float = 1.3560             # Front track width t_f (m)
    tr: float = 1.3980             # Rear track width t_r (m)
    hg: float = 0.5250             # Total CG height h_g (m)
    re: float = 0.2830             # Effective tire rolling radius R_e (m)
    iw: float = 2.4000             # Wheel spin inertia I_omega (kg*m^2)
    steer_ratio: float = 15.955    # Effective steering wheel to road wheel ratio i_s
    c_rr: float = 0.0231           # Verified CarSim rolling resistance coeff
    g: float = 9.80665             # Gravity acceleration (m/s^2)
    dt: float = 0.01               # Online estimator sampling period (100 Hz)
    mu_ref: float = 1.0            # Reference tire table nominal friction coeff


class DifferentiableE50TireModel(nn.Module):
    """
    Differentiable 2D E50 Reference Tire Model based on exact CarSim FX.csv & FY.csv
    with CarSim Similarity Scaling:
        f_x0(kappa, Fz, mu) = sign(kappa) * mu * T_Fx(|kappa| / mu, Fz)
        f_y0(alpha, Fz, mu) = -sign(alpha) * mu * T_Fy(|alpha| / mu, Fz)
    and Nicholas-Comstock friction-ellipse combined slip + analytical observability S_mu:
        d|f_0|/d(mu) = T(u, Fz) - u * dT/du(u, Fz),  u = |slip| / mu
    which is identically ~0 in the small-slip linear unobservable zone and rises
    monotonically to F_z in the strong-excitation nonlinear zone!
    """
    def __init__(self, fx_csv_path: str, fy_csv_path: str):
        super().__init__()
        df_fx = pd.read_csv(fx_csv_path)
        df_fy = pd.read_csv(fy_csv_path)

        fz_vals = np.array([float(c.split("_")[-1].replace("N", "")) for c in df_fx.columns[1:]], dtype=np.float32)
        k_vals = np.concatenate([[0.0], df_fx.iloc[:, 0].values.astype(np.float32)])
        fx_grid = np.vstack([np.zeros((1, len(fz_vals)), dtype=np.float32), df_fx.iloc[:, 1:].values.astype(np.float32)])

        a_vals = np.concatenate([[0.0], np.deg2rad(df_fy.iloc[:, 0].values.astype(np.float32))])
        fy_grid = np.vstack([np.zeros((1, len(fz_vals)), dtype=np.float32), df_fy.iloc[:, 1:].values.astype(np.float32)])

        # Precompute partial derivatives dT/du along slip axis for exact analytical S_mu!
        dfx_dk = np.gradient(fx_grid, k_vals, axis=0).astype(np.float32)
        dfy_da = np.gradient(fy_grid, a_vals, axis=0).astype(np.float32)

        # Linear longitudinal stiffness C_kappa(Fz) at small slip (row 1: k=0.005)
        c_kappa = (fx_grid[1, :] / max(float(k_vals[1]), 1e-4)).astype(np.float32)
        c_alpha = (fy_grid[1, :] / max(float(a_vals[1]), 1e-4)).astype(np.float32)

        self.register_buffer("fz_grid", torch.from_numpy(fz_vals))
        self.register_buffer("k_grid", torch.from_numpy(k_vals))
        self.register_buffer("a_grid", torch.from_numpy(a_vals))
        self.register_buffer("fx_table", torch.from_numpy(fx_grid))
        self.register_buffer("fy_table", torch.from_numpy(fy_grid))
        self.register_buffer("dfx_dk_table", torch.from_numpy(dfx_dk))
        self.register_buffer("dfy_da_table", torch.from_numpy(dfy_da))
        self.register_buffer("c_kappa_fz", torch.from_numpy(c_kappa))
        self.register_buffer("c_alpha_fz", torch.from_numpy(c_alpha))

        self.k_max = float(k_vals[-1])
        self.k_step = float(k_vals[1] - k_vals[0])
        self.a_max = float(a_vals[-1])
        self.a_step = float(a_vals[1] - a_vals[0])
        self.fz_min = float(fz_vals[0])
        self.fz_max = float(fz_vals[-1])
        self.fz_step = float(fz_vals[1] - fz_vals[0])

    def _interp2d(self, table: torch.Tensor, u: torch.Tensor, u_step: float, u_max: float, fz: torch.Tensor) -> torch.Tensor:
        """Exact differentiable 2D bilinear interpolation on uniform (u, Fz) grid (PyTorch & MATLAB identical!)."""
        u_c = torch.clamp(u, 0.0, u_max - 1e-6)
        fz_c = torch.clamp(fz, self.fz_min, self.fz_max - 1e-3)

        iu_f = u_c / u_step
        ifz_f = (fz_c - self.fz_min) / self.fz_step

        iu0 = torch.clamp(iu_f.long(), 0, table.shape[0] - 2)
        ifz0 = torch.clamp(ifz_f.long(), 0, table.shape[1] - 2)
        iu1 = iu0 + 1
        ifz1 = ifz0 + 1

        wu = iu_f - iu0.float()
        wfz = ifz_f - ifz0.float()

        v00 = table[iu0, ifz0]
        v01 = table[iu0, ifz1]
        v10 = table[iu1, ifz0]
        v11 = table[iu1, ifz1]

        val = (1.0 - wu) * ((1.0 - wfz) * v00 + wfz * v01) + wu * ((1.0 - wfz) * v10 + wfz * v11)
        # Scale linearly if Fz < fz_min (unloaded inner wheel during extreme roll)
        fz_scale = torch.clamp(fz / self.fz_min, 0.05, 1.0)
        return torch.where(fz < self.fz_min, val * fz_scale, val)

    def pure_fx(self, kappa: torch.Tensor, fz: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        mu_c = torch.clamp(mu, 0.08, 1.30)
        u = torch.abs(kappa) / mu_c
        mag = mu_c * self._interp2d(self.fx_table, u, self.k_step, self.k_max, fz)
        # Smooth sign around 0 for clean autograd
        sgn = torch.tanh(kappa / 1e-3)
        return sgn * mag

    def pure_fy(self, alpha_iso: torch.Tensor, fz: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        """Note: CarSim ISO convention: alpha_iso > 0 produces negative restoring force Fy < 0."""
        mu_c = torch.clamp(mu, 0.08, 1.30)
        u = torch.abs(alpha_iso) / mu_c
        mag = mu_c * self._interp2d(self.fy_table, u, self.a_step, self.a_max, fz)
        sgn = torch.tanh(alpha_iso / 1e-3)
        return -sgn * mag

    def combined_fy(self, alpha_iso: torch.Tensor, fx_known: torch.Tensor, fz: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        """
        Lateral tire force accounting for friction-ellipse reduction from longitudinal force fx_known:
            Fy = Fy0(alpha, Fz, mu) * sqrt(max(1 - (Fx / (mu * Fz_peak))^2, 0.04))
        Used in whole-vehicle lateral dynamics consistency loss L_dyn!
        """
        fy0 = self.pure_fy(alpha_iso, fz, mu)
        mu_c = torch.clamp(mu, 0.08, 1.30)
        f_max = torch.clamp(mu_c * torch.clamp(fz, min=300.0) * 1.03, min=100.0)
        ratio_sq = torch.clamp((fx_known / f_max) ** 2, 0.0, 0.94)
        derate = torch.sqrt(1.0 - ratio_sq)
        return fy0 * derate

    def observability(self, kappa: torch.Tensor, alpha_iso: torch.Tensor, fz: torch.Tensor, mu_ref: float = 1.0):
        """
        Exact Mechanism 2: Tire operating-point excitation observability S_{mu,i}:
            S_{mu,x} = |d f_x / d mu|_{mu_ref} = |T_Fx(u_x, Fz) - u_x * dT_Fx/du(u_x, Fz)|
            S_{mu,y} = |d f_y / d mu|_{mu_ref} = |T_Fy(u_y, Fz) - u_y * dT_Fy/du(u_y, Fz)|
        Normalized by F_z into dimensionless [0, 1] range.
        """
        ux = torch.abs(kappa) / mu_ref
        uy = torch.abs(alpha_iso) / mu_ref
        tfx = self._interp2d(self.fx_table, ux, self.k_step, self.k_max, fz)
        dtfx = self._interp2d(self.dfx_dk_table, ux, self.k_step, self.k_max, fz)
        tfy = self._interp2d(self.fy_table, uy, self.a_step, self.a_max, fz)
        dtfy = self._interp2d(self.dfy_da_table, uy, self.a_step, self.a_max, fz)

        fz_safe = torch.clamp(fz, min=400.0)
        sx = torch.clamp(torch.abs(tfx - ux * dtfx) / fz_safe, 0.0, 1.15)
        sy = torch.clamp(torch.abs(tfy - uy * dtfy) / fz_safe, 0.0, 1.15)
        s_tot = torch.clamp(sx + sy, 0.0, 1.20)
        return sx, sy, s_tot


def causal_ema_1d(x: np.ndarray, alpha: float) -> np.ndarray:
    """1st-order causal low-pass filter y[t] = (1-alpha)*y[t-1] + alpha*x[t] for real-time step parity."""
    y = np.empty_like(x, dtype=np.float64)
    y[0] = x[0]
    one_m = 1.0 - alpha
    for t in range(1, len(x)):
        y[t] = one_m * y[t - 1] + alpha * x[t]
    return y


def causal_diff_1d(x: np.ndarray, dt: float, alpha_lp: float = 0.28) -> np.ndarray:
    """Strictly causal low-pass derivative (zero future lookahead, exact step-by-step online parity!)."""
    raw_d = np.zeros_like(x, dtype=np.float64)
    raw_d[1:] = (x[1:] - x[:-1]) / dt
    raw_d[0] = raw_d[1] if len(x) > 1 else 0.0
    return causal_ema_1d(raw_d, alpha_lp)


class CausalPhysicsFrontend:
    """
    Strictly causal 100 Hz Physics Frontend (Mechanisms 1 & 2).
    Input per trial: 12 strictly onboard CAN signals:
      steer_sw_deg (T,)
      avz_degps    (T,)
      ax_g         (T,)
      ay_g         (T,)
      avy_rpm      (T, 4)  [FL, FR, RL, RR]
      my_dr_nm     (T, 4)  [FL, FR, RL, RR]
    Computes exact step-by-step causal features without ANY ground-truth signals!
    """
    def __init__(self, tire_model: DifferentiableE50TireModel, params: E50VehicleParams = None):
        self.tire = tire_model
        self.p = params or E50VehicleParams()
        # Extract numpy lookup for fast preprocessing & pure-MATLAB export parity
        self.fz_grid = tire_model.fz_grid.cpu().numpy()
        self.c_kappa = tire_model.c_kappa_fz.cpu().numpy()

    def process_sequence(
        self,
        steer_sw_deg: np.ndarray,
        avz_degps: np.ndarray,
        ax_g: np.ndarray,
        ay_g: np.ndarray,
        avy_rpm: np.ndarray,
        my_dr_nm: np.ndarray,
    ) -> dict:
        p = self.p
        T = len(steer_sw_deg)
        dt = p.dt

        # 1. Basic unit conversions & causal derivatives
        delta_sw = np.deg2rad(steer_sw_deg.astype(np.float64))
        d_delta_sw = causal_diff_1d(delta_sw, dt, alpha_lp=0.35)
        delta_f = delta_sw / p.steer_ratio  # Front road wheel angle (rad)
        deltas = np.stack([delta_f, delta_f, np.zeros(T), np.zeros(T)], axis=1)  # [FL, FR, RL, RR]

        r = np.deg2rad(avz_degps.astype(np.float64))
        dr = causal_diff_1d(r, dt, alpha_lp=0.25)  # Causal yaw acceleration (rad/s^2)
        ax = ax_g.astype(np.float64) * p.g
        ay = ay_g.astype(np.float64) * p.g

        omega = avy_rpm.astype(np.float64) * (np.pi / 30.0)  # (T, 4) rad/s
        d_omega = np.stack([causal_diff_1d(omega[:, i], dt, alpha_lp=0.30) for i in range(4)], axis=1)
        tm = my_dr_nm.astype(np.float64)  # (T, 4) N*m

        # 2. Quasi-static 4-wheel dynamic normal loads F_{z,i} (Mechanism 1)
        fz_fl = p.mass * p.g * (p.lr / (2.0 * p.wheelbase)) - p.mass * ax * (p.hg / (2.0 * p.wheelbase)) - p.mass * ay * (p.hg * p.lr / (p.wheelbase * p.tf))
        fz_fr = p.mass * p.g * (p.lr / (2.0 * p.wheelbase)) - p.mass * ax * (p.hg / (2.0 * p.wheelbase)) + p.mass * ay * (p.hg * p.lr / (p.wheelbase * p.tf))
        fz_rl = p.mass * p.g * (p.lf / (2.0 * p.wheelbase)) + p.mass * ax * (p.hg / (2.0 * p.wheelbase)) - p.mass * ay * (p.hg * p.lf / (p.wheelbase * p.tr))
        fz_rr = p.mass * p.g * (p.lf / (2.0 * p.wheelbase)) + p.mass * ax * (p.hg / (2.0 * p.wheelbase)) + p.mass * ay * (p.hg * p.lf / (p.wheelbase * p.tr))
        fz = np.clip(np.stack([fz_fl, fz_fr, fz_rl, fz_rr], axis=1), 250.0, 9500.0)

        # 3. Wheel rotational dynamics longitudinal tire force inversion (4.4 N accuracy!)
        fx_hat = (tm - p.iw * d_omega - p.c_rr * p.re * fz) / p.re  # (T, 4) N

        # 4. Planar rigid-body axle lateral force inversion from IMU (a_y, dr) & fx_hat
        fxf_sum = fx_hat[:, 0] + fx_hat[:, 1]
        mz_fx = (
            0.5 * p.tf * (fx_hat[:, 1] - fx_hat[:, 0]) * np.cos(delta_f)
            + 0.5 * p.tr * (fx_hat[:, 3] - fx_hat[:, 2])
            + p.lf * fxf_sum * np.sin(delta_f)
        )
        cos_df = np.maximum(np.cos(delta_f), 0.85)
        fy_f_inv = (p.lr * (p.mass * ay - fxf_sum * np.sin(delta_f)) + (p.iz * dr - mz_fx)) / (p.wheelbase * cos_df)
        fy_r_inv = (p.lf * (p.mass * ay - fxf_sum * np.sin(delta_f)) - (p.iz * dr - mz_fx)) / p.wheelbase

        # 5. Strictly causal IMU + Stiffness-Compensated Wheel-Anchor Longitudinal Velocity \hat{v}_x
        #    and Yaw-Gated Leaky Kinematic Lateral Velocity Prior \hat{v}_{y,kin}
        vx_hat = np.zeros(T, dtype=np.float64)
        vy_kin = np.zeros(T, dtype=np.float64)
        y_offsets = np.array([0.5 * p.tf, -0.5 * p.tf, 0.5 * p.tr, -0.5 * p.tr])  # FL(+y), FR(-y), RL(+y), RR(-y) -> vx_w = vx - y_i * r

        # Initial speed at t=0 from wheel rim speeds compensated for yaw
        v_rim0 = p.re * omega[0] + y_offsets * r[0]
        vx_hat[0] = max(float(np.median(v_rim0)), 1.0)
        vy_kin[0] = 0.0

        for t in range(1, T):
            # Nominal linear slip compensation kappa_nom = fx_hat / C_kappa(Fz)
            ck_t = np.interp(fz[t], self.fz_grid, self.c_kappa)
            kap_nom = np.clip(fx_hat[t] / np.maximum(ck_t, 2e4), -0.05, 0.05)
            # Wheel-implied CG longitudinal speed candidates
            v_cand = (p.re * omega[t] / (1.0 + kap_nom)) * np.cos(deltas[t]) + y_offsets * r[t]

            # Per-wheel anchor reliability weight: downweight wheels with high |fx_hat|/fz or rapid spin |d_omega|
            util_x_t = np.abs(fx_hat[t]) / fz[t]
            spin_pen = np.abs(p.re * d_omega[t] - ax[t]) / 3.0
            w_anchor = np.exp(-4.5 * util_x_t - 1.8 * spin_pen)
            w_anchor = w_anchor / (np.sum(w_anchor) + 1e-8)
            vx_wheel_anchor = float(np.sum(w_anchor * v_cand))

            # Adaptive complementary gain alpha_v: trust IMU propagation during high 4WD slip/spin!
            min_util = float(np.min(util_x_t))
            min_spin = float(np.min(spin_pen))
            alpha_v = 0.18 * float(np.exp(-5.0 * max(0.0, min_util - 0.08) - 2.0 * max(0.0, min_spin - 0.25)))
            alpha_v = np.clip(alpha_v, 0.008, 0.18)

            vx_pred = vx_hat[t - 1] + (ax[t] + vy_kin[t - 1] * r[t]) * dt
            vx_hat[t] = max(1.0, (1.0 - alpha_v) * vx_pred + alpha_v * vx_wheel_anchor)

            # Leaky kinematic lateral velocity prior: integrates (ay - vx*r) during active turning,
            # decays gently when straight (|ay| < 0.35 m/s^2 and |r| < 0.03 rad/s) to prevent IMU bias drift
            straight_factor = np.exp(-((ay[t] / 0.6) ** 2 + (r[t] / 0.05) ** 2))
            leak = 0.12 + 2.20 * straight_factor  # 1/s decay rate
            vy_kin[t] = (1.0 - leak * dt) * vy_kin[t - 1] + (ay[t] - vx_hat[t] * r[t]) * dt
            vy_kin[t] = np.clip(vy_kin[t], -0.45 * vx_hat[t], 0.45 * vx_hat[t])

        beta_kin = np.arctan2(vy_kin, np.maximum(vx_hat, 1.5))

        # 6. Wheel-center longitudinal slip \hat{\lambda}_i & initial slip angle \hat{\alpha}_{0,i}
        x_offsets = np.array([p.lf, p.lf, -p.lr, -p.lr])
        vx_w = vx_hat[:, None] - y_offsets[None, :] * r[:, None]
        vy_w = vy_kin[:, None] + x_offsets[None, :] * r[:, None]
        v_long_w = np.maximum(vx_w * np.cos(deltas) + vy_w * np.sin(deltas), 1.0)
        v_lat_w = -vx_w * np.sin(deltas) + vy_w * np.cos(deltas)

        lambda_hat = np.clip((p.re * omega - v_long_w) / v_long_w, -0.65, 0.65)
        alpha0_hat = np.clip(np.arctan2(v_lat_w, v_long_w), -np.deg2rad(24.0), np.deg2rad(24.0))

        # 7. Evaluate Reference Tire Model at mu_ref = 1.0 for Force Residuals & Observability S_mu
        with torch.no_grad():
            dev = self.tire.fz_grid.device
            lam_t = torch.from_numpy(lambda_hat.astype(np.float32)).to(dev)
            alp_t = torch.from_numpy(alpha0_hat.astype(np.float32)).to(dev)
            fz_t = torch.from_numpy(fz.astype(np.float32)).to(dev)
            mu_ref_t = torch.full_like(fz_t, p.mu_ref)

            fx_ref = self.tire.pure_fx(lam_t, fz_t, mu_ref_t).cpu().numpy()
            fy_ref = self.tire.pure_fy(alp_t, fz_t, mu_ref_t).cpu().numpy()
            sx_t, sy_t, stot_t = self.tire.observability(lam_t, alp_t, fz_t, mu_ref=p.mu_ref)
            s_mux = sx_t.cpu().numpy()
            s_muy = sy_t.cpu().numpy()
            s_mu = stot_t.cpu().numpy()

        # Force residuals normalized by normal load F_{z,i}
        dfx_norm = np.clip((fx_hat - fx_ref) / fz, -1.5, 1.5)
        fy_f_ref = fy_ref[:, 0] + fy_ref[:, 1]
        fy_r_ref = fy_ref[:, 2] + fy_ref[:, 3]
        fz_f_sum = fz[:, 0] + fz[:, 1]
        fz_r_sum = fz[:, 2] + fz[:, 3]
        dfy_f_norm = np.clip((fy_f_inv - fy_f_ref) / fz_f_sum, -1.5, 1.5)
        dfy_r_norm = np.clip((fy_r_inv - fy_r_ref) / fz_r_sum, -1.5, 1.5)
        dfy_wheel_norm = np.stack([dfy_f_norm, dfy_f_norm, dfy_r_norm, dfy_r_norm], axis=1)

        # Direct implied friction ratio when observable: |F_meas| / (|F_ref| + eps)
        implied_mux = np.clip(np.abs(fx_hat) / (np.abs(fx_ref) + 80.0), 0.0, 1.35)
        implied_muy_f = np.clip(np.abs(fy_f_inv) / (np.abs(fy_f_ref) + 160.0), 0.0, 1.35)
        implied_muy_r = np.clip(np.abs(fy_r_inv) / (np.abs(fy_r_ref) + 160.0), 0.0, 1.35)
        implied_muy = np.stack([implied_muy_f, implied_muy_f, implied_muy_r, implied_muy_r], axis=1)

        # Utilized adhesion prior \mu_{util,i} (Mechanism 1)
        mu_util_x = np.clip(np.abs(fx_hat) / fz, 0.0, 1.30)
        mu_util_yf = np.clip(np.abs(fy_f_inv) / fz_f_sum, 0.0, 1.30)
        mu_util_yr = np.clip(np.abs(fy_r_inv) / fz_r_sum, 0.0, 1.30)
        mu_util_y = np.stack([mu_util_yf, mu_util_yf, mu_util_yr, mu_util_yr], axis=1)
        mu_util = np.clip(np.hypot(mu_util_x, mu_util_y), 0.0, 1.35)

        # 8. Pack strictly separated feature tensors for fair Baseline vs Physics-Guided comparison:
        #    (A) Raw Chassis Stream X_raw (13 channels: ONLY raw onboard CAN + d_steer_sw)
        x_raw = np.column_stack([
            delta_sw,                       # 0: rad
            d_delta_sw,                     # 1: rad/s
            r,                              # 2: rad/s
            ax / p.g,                       # 3: g
            ay / p.g,                       # 4: g
            omega * p.re / 20.0,            # 5..8: wheel rim speed / 20 m/s (4)
            tm / 200.0,                     # 9..12: wheel torque / 200 Nm (4)
        ]).astype(np.float32)

        #    (B) Adhesion Physics Stream X_phys_mu (28 channels: per-wheel mechanism features 1 & 2)
        x_phys_mu = np.column_stack([
            fz / 4000.0,                    # 0..3: dynamic wheel loads (4)
            fx_hat / 3000.0,                # 4..7: inverted longitudinal force (4)
            lambda_hat * 5.0,               # 8..11: wheel-center slip ratio (4)
            dfx_norm,                       # 12..15: longitudinal force residual / Fz (4)
            dfy_wheel_norm,                 # 16..19: axle lateral force residual / Fz (4)
            mu_util,                        # 20..23: total utilized adhesion prior (4)
            s_mu,                           # 24..27: analytical observability S_{mu,i} (4)
            implied_mux,                    # 28..31: implied longitudinal mu ratio (4)
            implied_muy,                    # 32..35: implied lateral mu ratio (4)
        ]).astype(np.float32)

        #    (C) Sideslip Physics Stream X_phys_beta (10 channels: lateral/planar dynamics mechanisms)
        ay_kin_rate = (ay - vx_hat * r) / p.g
        yaw_rate_ss = (vx_hat * np.tan(delta_f)) / p.wheelbase
        yaw_err = r - yaw_rate_ss
        x_phys_beta = np.column_stack([
            vx_hat / 25.0,                  # 0: causal IMU-fused longitudinal speed
            delta_f * 5.0,                  # 1: front wheel angle
            ay_kin_rate,                    # 2: (a_y - v_x * r) / g planar lateral rate
            beta_kin * 5.0,                 # 3: yaw-gated kinematic sideslip prior
            yaw_err,                        # 4: neutral-steer yaw rate residual
            dr / 5.0,                       # 5: causal yaw acceleration
            fy_f_inv / 6000.0,              # 6: inverted front axle lateral force
            fy_r_inv / 6000.0,              # 7: inverted rear axle lateral force
            (fz[:, 1] - fz[:, 0]) / 4000.0, # 8: front lateral load transfer
            np.mean(s_muy, axis=1),         # 9: lateral tire saturation observability
        ]).astype(np.float32)

        #    (D) Auxiliary physical quantities needed at training time by L_kin & L_dyn (still 100% online-derived!)
        aux_phys = np.column_stack([
            vx_hat,                         # 0: m/s
            ay,                             # 1: m/s^2
            r,                              # 2: rad/s
            delta_f,                        # 3: rad
            beta_kin,                       # 4: rad
            fz,                             # 5..8: N (4)
            fx_hat,                         # 9..12: N (4)
            mu_util,                        # 13..16: - (4)
            s_mu,                           # 17..20: - (4)
            s_mux,                          # 21..24: - (4)
            s_muy,                          # 25..28: - (4)
        ]).astype(np.float32)

        return {
            "x_raw": x_raw,                 # (T, 13)
            "x_phys_mu": x_phys_mu,         # (T, 36)
            "x_phys_beta": x_phys_beta,     # (T, 10)
            "aux_phys": aux_phys,           # (T, 29)
        }

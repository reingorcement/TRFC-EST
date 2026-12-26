"""
Stateful Step-by-Step 100 Hz Online Estimator for Local CarSim / Simulink Co-Simulation
Supports:
  1) Real-time causal step(obs_12ch) API (for live CarSim / Simulink / ROS2 / CAN bus at 100 Hz)
  2) Direct evaluation & 6-panel plotting on any ZWR_Simulink_Collect/*.mat file
Strictly uses ONLY 12 onboard chassis CAN channels:
  [Steer_SW_deg, AVz_degps, Ax_g, Ay_g, AVy_FL..RR_rpm, MY_DR_FL..RR_Nm]
"""
import os
import sys
import math
import argparse
import numpy as np
import scipy.io as sio
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physics_core import DifferentiableE50TireModel, E50VehicleParams
from model_joint_est import KnowledgeGuidedJointEstimator


class OnlineJointEstimator:
    """True stateful 100 Hz (dt = 0.01 s) causal online estimator with 1.0 s ring buffer."""
    def __init__(self, ckpt_path: str, fx_csv_path: str, fy_csv_path: str, device: str = "cpu"):
        self.device = torch.device(device)
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        cfg = ckpt["config"]
        self.cfg_name = ckpt.get("config_name", "model")
        self.p = E50VehicleParams()
        self.tire = DifferentiableE50TireModel(fx_csv_path, fy_csv_path).to(self.device)
        self.tire.eval()

        self.model = KnowledgeGuidedJointEstimator(
            d_model=64,
            use_phys_features=cfg["use_phys_features"],
            use_obs_bias=cfg["use_obs_bias"],
            use_film=cfg["use_film"],
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        self.fz_grid = self.tire.fz_grid.cpu().numpy()
        self.c_kappa = self.tire.c_kappa_fz.cpu().numpy()
        self.win_len = 100
        self._initialized = False

    def reset(self):
        self._initialized = False

    def _init_from_first_obs(self, delta_sw: float, r: float, ax: float, ay: float, omega: np.ndarray, tm: np.ndarray):
        p = self.p
        self.prev_delta_sw = delta_sw
        self.d_delta_sw = 0.0
        self.prev_r = r
        self.dr = 0.0
        self.prev_omega = omega.copy()
        self.d_omega = np.zeros(4, dtype=np.float64)

        y_off = np.array([0.5 * p.tf, -0.5 * p.tf, 0.5 * p.tr, -0.5 * p.tr])
        v_rim0 = p.re * omega + y_off * r
        self.vx_hat = max(float(np.median(v_rim0)), 1.0)
        self.vy_kin = 0.0

        xr, xpm, xpb, _ = self._compute_single_frame_features(delta_sw, r, ax, ay, omega, tm, first_step=True)
        self.buf_raw = np.repeat(xr[None, :], self.win_len, axis=0)
        self.buf_pmu = np.repeat(xpm[None, :], self.win_len, axis=0)
        self.buf_pbt = np.repeat(xpb[None, :], self.win_len, axis=0)
        self.mu_hold = None
        self.seen_obs = np.zeros(4, dtype=bool)
        self._initialized = True

    def _compute_single_frame_features(
        self, delta_sw: float, r: float, ax: float, ay: float, omega: np.ndarray, tm: np.ndarray, first_step: bool = False
    ):
        p = self.p
        dt = p.dt

        if not first_step:
            raw_dd = (delta_sw - self.prev_delta_sw) / dt
            self.d_delta_sw = 0.65 * self.d_delta_sw + 0.35 * raw_dd
            self.prev_delta_sw = delta_sw

            raw_dr = (r - self.prev_r) / dt
            self.dr = 0.75 * self.dr + 0.25 * raw_dr
            self.prev_r = r

            raw_dw = (omega - self.prev_omega) / dt
            self.d_omega = 0.70 * self.d_omega + 0.30 * raw_dw
            self.prev_omega = omega.copy()

        delta_f = delta_sw / p.steer_ratio
        deltas = np.array([delta_f, delta_f, 0.0, 0.0], dtype=np.float64)

        fz_fl = p.mass * p.g * (p.lr / (2.0 * p.wheelbase)) - p.mass * ax * (p.hg / (2.0 * p.wheelbase)) - p.mass * ay * (p.hg * p.lr / (p.wheelbase * p.tf))
        fz_fr = p.mass * p.g * (p.lr / (2.0 * p.wheelbase)) - p.mass * ax * (p.hg / (2.0 * p.wheelbase)) + p.mass * ay * (p.hg * p.lr / (p.wheelbase * p.tf))
        fz_rl = p.mass * p.g * (p.lf / (2.0 * p.wheelbase)) + p.mass * ax * (p.hg / (2.0 * p.wheelbase)) - p.mass * ay * (p.hg * p.lf / (p.wheelbase * p.tr))
        fz_rr = p.mass * p.g * (p.lf / (2.0 * p.wheelbase)) + p.mass * ax * (p.hg / (2.0 * p.wheelbase)) + p.mass * ay * (p.hg * p.lf / (p.wheelbase * p.tr))
        fz = np.clip(np.array([fz_fl, fz_fr, fz_rl, fz_rr], dtype=np.float64), 250.0, 9500.0)

        fx_hat = (tm - p.iw * self.d_omega - p.c_rr * p.re * fz) / p.re

        fxf_sum = fx_hat[0] + fx_hat[1]
        mz_fx = (
            0.5 * p.tf * (fx_hat[1] - fx_hat[0]) * math.cos(delta_f)
            + 0.5 * p.tr * (fx_hat[3] - fx_hat[2])
            + p.lf * fxf_sum * math.sin(delta_f)
        )
        cos_df = max(math.cos(delta_f), 0.85)
        fy_f_inv = (p.lr * (p.mass * ay - fxf_sum * math.sin(delta_f)) + (p.iz * self.dr - mz_fx)) / (p.wheelbase * cos_df)
        fy_r_inv = (p.lf * (p.mass * ay - fxf_sum * math.sin(delta_f)) - (p.iz * self.dr - mz_fx)) / p.wheelbase

        y_off = np.array([0.5 * p.tf, -0.5 * p.tf, 0.5 * p.tr, -0.5 * p.tr])
        x_off = np.array([p.lf, p.lf, -p.lr, -p.lr])

        if not first_step:
            ck_t = np.interp(fz, self.fz_grid, self.c_kappa)
            kap_nom = np.clip(fx_hat / np.maximum(ck_t, 2e4), -0.05, 0.05)
            v_cand = (p.re * omega / (1.0 + kap_nom)) * np.cos(deltas) + y_off * r

            util_x_t = np.abs(fx_hat) / fz
            spin_pen = np.abs(p.re * self.d_omega - ax) / 3.0
            w_anc = np.exp(-4.5 * util_x_t - 1.8 * spin_pen)
            w_anc = w_anc / (np.sum(w_anc) + 1e-8)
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

        lam = np.clip((p.re * omega - v_long_w) / v_long_w, -0.65, 0.65)
        alp0 = np.clip(np.arctan2(v_lat_w, v_long_w), -math.radians(24.0), math.radians(24.0))

        with torch.no_grad():
            lam_t = torch.from_numpy(lam.astype(np.float32)).to(self.device)
            alp_t = torch.from_numpy(alp0.astype(np.float32)).to(self.device)
            fz_t = torch.from_numpy(fz.astype(np.float32)).to(self.device)
            muref_t = torch.full_like(fz_t, p.mu_ref)
            fx_ref = self.tire.pure_fx(lam_t, fz_t, muref_t).cpu().numpy()
            fy_ref = self.tire.pure_fy(alp_t, fz_t, muref_t).cpu().numpy()
            _, sy_t, stot_t = self.tire.observability(lam_t, alp_t, fz_t, mu_ref=p.mu_ref)
            s_muy = sy_t.cpu().numpy()
            s_mu = stot_t.cpu().numpy()

        dfx_norm = np.clip((fx_hat - fx_ref) / fz, -1.5, 1.5)
        fy_f_ref = fy_ref[0] + fy_ref[1]
        fy_r_ref = fy_ref[2] + fy_ref[3]
        fz_f_sum = fz[0] + fz[1]
        fz_r_sum = fz[2] + fz[3]
        dfy_f_n = np.clip((fy_f_inv - fy_f_ref) / fz_f_sum, -1.5, 1.5)
        dfy_r_n = np.clip((fy_r_inv - fy_r_ref) / fz_r_sum, -1.5, 1.5)
        dfy_w = np.array([dfy_f_n, dfy_f_n, dfy_r_n, dfy_r_n])

        imp_mux = np.clip(np.abs(fx_hat) / (np.abs(fx_ref) + 80.0), 0.0, 1.35)
        imp_muy_f = float(np.clip(abs(fy_f_inv) / (abs(fy_f_ref) + 160.0), 0.0, 1.35))
        imp_muy_r = float(np.clip(abs(fy_r_inv) / (abs(fy_r_ref) + 160.0), 0.0, 1.35))
        imp_muy = np.array([imp_muy_f, imp_muy_f, imp_muy_r, imp_muy_r])

        mu_ux = np.clip(np.abs(fx_hat) / fz, 0.0, 1.30)
        mu_uyf = float(np.clip(abs(fy_f_inv) / fz_f_sum, 0.0, 1.30))
        mu_uyr = float(np.clip(abs(fy_r_inv) / fz_r_sum, 0.0, 1.30))
        mu_uy = np.array([mu_uyf, mu_uyf, mu_uyr, mu_uyr])
        mu_util = np.clip(np.hypot(mu_ux, mu_uy), 0.0, 1.35)

        xr = np.concatenate([
            [delta_sw, self.d_delta_sw, r, ax / p.g, ay / p.g],
            omega * p.re / 20.0,
            tm / 200.0,
        ]).astype(np.float32)

        xpm = np.concatenate([
            fz / 4000.0,
            fx_hat / 3000.0,
            lam * 5.0,
            dfx_norm,
            dfy_w,
            mu_util,
            s_mu,
            imp_mux,
            imp_muy,
        ]).astype(np.float32)

        ay_kin_rate = (ay - self.vx_hat * r) / p.g
        yaw_err = r - (self.vx_hat * math.tan(delta_f)) / p.wheelbase
        xpb = np.array([
            self.vx_hat / 25.0,
            delta_f * 5.0,
            ay_kin_rate,
            beta_kin * 5.0,
            yaw_err,
            self.dr / 5.0,
            fy_f_inv / 6000.0,
            fy_r_inv / 6000.0,
            (fz[1] - fz[0]) / 4000.0,
            float(np.mean(s_muy)),
        ], dtype=np.float32)

        return xr, xpm, xpb, s_mu

    @torch.no_grad()
    def step(
        self,
        steer_sw_deg: float,
        avz_degps: float,
        ax_g: float,
        ay_g: float,
        avy_rpm_4,
        my_dr_nm_4,
    ) -> dict:
        """Execute ONE 10 ms (100 Hz) causal online estimation step."""
        delta_sw = math.radians(float(steer_sw_deg))
        r = math.radians(float(avz_degps))
        ax = float(ax_g) * self.p.g
        ay = float(ay_g) * self.p.g
        omega = np.asarray(avy_rpm_4, dtype=np.float64) * (math.pi / 30.0)
        tm = np.asarray(my_dr_nm_4, dtype=np.float64)

        if not self._initialized:
            self._init_from_first_obs(delta_sw, r, ax, ay, omega, tm)
            s_mu = self.buf_pmu[-1, 24:28]
        else:
            xr, xpm, xpb, s_mu = self._compute_single_frame_features(delta_sw, r, ax, ay, omega, tm, first_step=False)
            self.buf_raw[:-1] = self.buf_raw[1:]
            self.buf_raw[-1] = xr
            self.buf_pmu[:-1] = self.buf_pmu[1:]
            self.buf_pmu[-1] = xpm
            self.buf_pbt[:-1] = self.buf_pbt[1:]
            self.buf_pbt[-1] = xpb

        xr_t = torch.from_numpy(self.buf_raw[None, :, :]).to(self.device)
        xpm_t = torch.from_numpy(self.buf_pmu[None, :, :]).to(self.device)
        xpb_t = torch.from_numpy(self.buf_pbt[None, :, :]).to(self.device)

        out = self.model(xr_t, xpm_t, xpb_t, last_k=1)
        beta_deg = float(math.degrees(out["beta_pred"][0, 0].item()))
        mu_4_net = out["mu_pred"][0, 0, :].cpu().numpy()
        if self.model.use_phys_features:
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
                    alpha_u = g_obs * (0.85 if s_recent[i] >= 0.11 else 0.35)
                    self.mu_hold[i] = (1.0 - alpha_u) * self.mu_hold[i] + alpha_u * mu_4_net[i]
            mu_4 = self.mu_hold.tolist()
        else:
            mu_4 = mu_4_net.tolist()

        return {
            "beta_deg": beta_deg,
            "mu_fl": mu_4[0],
            "mu_fr": mu_4[1],
            "mu_rl": mu_4[2],
            "mu_rr": mu_4[3],
            "mu_4wheel": mu_4,
            "vx_hat_mps": self.vx_hat,
            "s_mu_4wheel": np.asarray(s_mu).tolist(),
        }


def run_on_carsim_mat(mat_path: str, weights_dir: str, tables_dir: str):
    """Run causal step-by-step 100 Hz estimation on a local CarSim Simulink .mat file."""
    md = sio.loadmat(mat_path, simplify_cells=True)
    t_raw = md["t_y"].astype(np.float64).ravel()
    Y_raw = md["Y"].astype(np.float64)
    U_raw = md["U"].astype(np.float64)
    yi = {str(x).upper(): i for i, x in enumerate(md["channels"]["output"])}
    ui = {str(x).upper(): i for i, x in enumerate(md["channels"]["input"])}

    # Causal 10-ms boxcar anti-alias downsample (1000 Hz -> 100 Hz)
    idx_100 = np.arange(0, len(t_raw), 10)
    t_100 = t_raw[idx_100]
    Y_100 = np.empty((len(idx_100), Y_raw.shape[1]), dtype=np.float64)
    Y_100[0] = Y_raw[0]
    for k in range(1, len(idx_100)):
        i_end = idx_100[k] + 1
        Y_100[k] = np.mean(Y_raw[max(0, i_end - 10):i_end], axis=0)
    U_100 = U_raw[idx_100]

    fx_csv = os.path.join(tables_dir, "FX.csv")
    fy_csv = os.path.join(tables_dir, "FY.csv")

    est_phys = OnlineJointEstimator(os.path.join(weights_dir, "physics_guided_full.pt"), fx_csv, fy_csv)
    est_base = OnlineJointEstimator(os.path.join(weights_dir, "pure_data_baseline.pt"), fx_csv, fy_csv)

    beta_phys, mu_phys = [], []
    beta_base, mu_base = [], []

    for k in range(len(t_100)):
        sw = Y_100[k, yi["STEER_SW"]]
        avz = Y_100[k, yi["AVZ"]]
        ax = Y_100[k, yi["AX"]]
        ay = Y_100[k, yi["AY"]]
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

    print(f"=== Step-by-Step 100 Hz Real-Time Rollout on {os.path.basename(mat_path)} ===")
    print(f"  Pure Data-Driven Baseline : beta MAE = {np.mean(np.abs(beta_base[vm]-beta_gt[vm])):.3f} deg | 4-wheel mu MAE = {np.mean(np.abs(mu_base[vm]-mu_gt[vm])):.4f}")
    print(f"  Physics-Guided Full Model : beta MAE = {np.mean(np.abs(beta_phys[vm]-beta_gt[vm])):.3f} deg | 4-wheel mu MAE = {np.mean(np.abs(mu_phys[vm]-mu_gt[vm])):.4f}")
    return t_100, beta_gt, mu_gt, beta_base, mu_base, beta_phys, mu_phys


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mat", type=str, required=True, help="Path to CarSim Simulink .mat file")
    parser.add_argument("--weights_dir", type=str, default=os.path.join(os.path.dirname(__file__), "..", "weights"))
    parser.add_argument("--tables_dir", type=str, default=os.path.join(os.path.dirname(__file__), "..", "tables"))
    args = parser.parse_args()
    run_on_carsim_mat(args.mat, args.weights_dir, args.tables_dir)

"""
Multi-Objective Physics Consistency Loss Module (Midterm Defense PPT Slide P15 - Mechanism 4):
  L_total = L_sup(\hat{\beta}, \hat{\mu}) + \lambda_kin * L_kin + \lambda_dyn * L_dyn
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from physics_core import DifferentiableE50TireModel, E50VehicleParams


class PhysicsInformedJointLoss(nn.Module):
    def __init__(
        self,
        tire_model: DifferentiableE50TireModel,
        params: E50VehicleParams = None,
        lambda_kin: float = 0.35,
        lambda_dyn: float = 0.30,
    ):
        super().__init__()
        self.tire = tire_model
        self.p = params or E50VehicleParams()
        self.lambda_kin = lambda_kin
        self.lambda_dyn = lambda_dyn

    def forward(
        self,
        beta_pred: torch.Tensor,  # (B, K) rad
        mu_pred: torch.Tensor,    # (B, K, 4)
        beta_gt: torch.Tensor,    # (B, K) rad
        mu_gt: torch.Tensor,      # (B, K, 4)
        aux_seq: torch.Tensor,    # (B, K, 29) online physical quantities
        phys_warmup: float = 1.0,
    ) -> dict:
        p = self.p

        # 1. Supervised Dual-Task Loss L_sup (Huber + nonlinear peak weighting + split-mu contrast)
        # Convert beta to degrees scale (~1-10 deg) so beta and mu (~0.2-1.0) have balanced numerical scale
        rad2deg = 180.0 / 3.14159265
        beta_err_deg = (beta_pred - beta_gt) * rad2deg
        # Emphasize dynamic cornering regimes (|beta_gt| > 0.5 deg) so peak errors shrink!
        w_beta = 1.0 + 1.5 * torch.clamp(torch.abs(beta_gt * rad2deg) / 2.0, 0.0, 2.5)
        l_sup_beta = (w_beta * F.smooth_l1_loss(beta_pred * rad2deg, beta_gt * rad2deg, beta=0.35, reduction="none")).mean()

        l_sup_mu_wheel = F.smooth_l1_loss(mu_pred, mu_gt, beta=0.05, reduction="mean")
        # Left-right & front-rear differential supervision for sharp split-mu & step-jump resolution
        lr_pred = 0.5 * (mu_pred[:, :, 0] + mu_pred[:, :, 2]) - 0.5 * (mu_pred[:, :, 1] + mu_pred[:, :, 3])
        lr_gt = 0.5 * (mu_gt[:, :, 0] + mu_gt[:, :, 2]) - 0.5 * (mu_gt[:, :, 1] + mu_gt[:, :, 3])
        l_sup_mu_lr = F.smooth_l1_loss(lr_pred, lr_gt, beta=0.04, reduction="mean")
        l_sup = l_sup_beta + 2.2 * l_sup_mu_wheel + 0.8 * l_sup_mu_lr

        # 2. Planar Lateral Kinematics Consistency Loss L_kin:
        #    \hat{v}_y = \hat{v}_x * tan(\hat{\beta}),   d\hat{v}_y / dt = a_y - \hat{v}_x * r
        vx_hat = aux_seq[:, :, 0]  # (B, K) m/s
        ay = aux_seq[:, :, 1]      # (B, K) m/s^2
        r = aux_seq[:, :, 2]       # (B, K) rad/s

        if self.lambda_kin > 0.0 and phys_warmup > 0.0 and beta_pred.shape[1] >= 6:
            vy_hat = vx_hat * torch.tan(beta_pred)
            q_kin = ay - vx_hat * r  # true planar d(v_y)/dt target from onboard IMU + vx_hat

            # 1-step (10 ms) & 5-step (50 ms) finite-difference consistency with online vx_hat tolerance deadzone (0.20 m/s^2)
            dvy_1 = (vy_hat[:, 1:] - vy_hat[:, :-1]) / p.dt
            q_mid_1 = 0.5 * (q_kin[:, 1:] + q_kin[:, :-1])
            err_kin_1 = F.relu(torch.abs(dvy_1 - q_mid_1) - 0.25)
            l_kin_1 = F.smooth_l1_loss(err_kin_1, torch.zeros_like(err_kin_1), beta=0.35)

            vy_inc_5 = vy_hat[:, 5:] - vy_hat[:, :-5]
            q_trap_5 = p.dt * (
                0.5 * q_kin[:, :-5]
                + q_kin[:, 1:-4]
                + q_kin[:, 2:-3]
                + q_kin[:, 3:-2]
                + q_kin[:, 4:-1]
                + 0.5 * q_kin[:, 5:]
            )
            err_kin_5 = F.relu(torch.abs((vy_inc_5 - q_trap_5) / (5.0 * p.dt)) - 0.18)
            l_kin_5 = F.smooth_l1_loss(err_kin_5, torch.zeros_like(err_kin_5), beta=0.25)
            l_kin = 0.35 * l_kin_1 + 0.65 * l_kin_5
        else:
            l_kin = torch.zeros((), device=beta_pred.device)

        # 3. Whole-Vehicle Coupled Tire-Planar Dynamics Loss L_dyn:
        #    m * a_y = \sum_{i=1}^4 ( \hat{F}_{x,i} sin(\delta_i) + f_{y,comb}(\hat{\alpha}_i(\hat{\beta}), \hat{F}_{x,i}, F_{z,i}, \hat{\mu}_i) cos(\delta_i) )
        #    + Utilized adhesion physical lower-bound envelope: \hat{\mu}_i >= \mu_{util,i}
        if self.lambda_dyn > 0.0 and phys_warmup > 0.0:
            delta_f = aux_seq[:, :, 3]          # (B, K)
            fz = aux_seq[:, :, 5:9]             # (B, K, 4)
            fx_hat = aux_seq[:, :, 9:13]        # (B, K, 4)
            mu_util = aux_seq[:, :, 13:17]      # (B, K, 4)

            zeros_r = torch.zeros_like(delta_f)
            deltas = torch.stack([delta_f, delta_f, zeros_r, zeros_r], dim=-1)  # (B, K, 4)

            vy_hat = vx_hat * torch.tan(beta_pred)
            y_off = torch.tensor([0.5 * p.tf, -0.5 * p.tf, 0.5 * p.tr, -0.5 * p.tr], device=beta_pred.device, dtype=beta_pred.dtype)
            x_off = torch.tensor([p.lf, p.lf, -p.lr, -p.lr], device=beta_pred.device, dtype=beta_pred.dtype)

            vx_w = vx_hat.unsqueeze(-1) - y_off.view(1, 1, 4) * r.unsqueeze(-1)
            vy_w = vy_hat.unsqueeze(-1) + x_off.view(1, 1, 4) * r.unsqueeze(-1)

            v_long_w = torch.clamp(vx_w * torch.cos(deltas) + vy_w * torch.sin(deltas), min=1.0)
            v_lat_w = -vx_w * torch.sin(deltas) + vy_w * torch.cos(deltas)
            alpha_hat = torch.atan2(v_lat_w, v_long_w)  # CarSim ISO slip angle

            # Pre-peak saturation gate (Zhao Wenrui Slide 10 physical invertibility law):
            # Past |alpha_i| / mu_i > 6.8 deg (0.1187 rad), tire lateral force saturates & bends slightly
            # downward (d|Fy|/d|alpha| <= 0 -> non-invertible for beta, while d|Fy|/d(mu) > 0 remains valid!).
            # Gate beta gradient smoothly in deep saturation (leaving L_kin to govern saturated beta)
            # while keeping full gradient w.r.t. mu_pred!
            u_alpha = torch.abs(alpha_hat) / torch.clamp(mu_pred.detach(), min=0.12)
            beta_lin_gate = torch.sigmoid((0.1187 - u_alpha) / 0.018)  # 1 in monotonic pre-peak zone, 0 in post-peak saturation
            alpha_for_dyn = beta_lin_gate * alpha_hat + (1.0 - beta_lin_gate) * alpha_hat.detach()

            fy_model = self.tire.combined_fy(alpha_for_dyn, fx_hat, fz, mu_pred)  # (B, K, 4)
            sum_fy_veh = (fx_hat * torch.sin(deltas) + fy_model * torch.cos(deltas)).sum(dim=-1)  # (B, K)

            # Normalize lateral force balance by vehicle weight m*g (with 0.032 g quasi-static Fz modeling deadzone)
            mg = p.mass * p.g
            err_dyn = F.relu(torch.abs(sum_fy_veh / mg - (p.mass * ay) / mg) - 0.032)
            l_dyn_lat = F.smooth_l1_loss(err_dyn, torch.zeros_like(err_dyn), beta=0.04)

            # Noise-free physical adhesion lower-bound envelope:
            # (1) Per-wheel longitudinal utilization |Fx_hat_i| / Fz_i <= mu_pred_i
            mu_util_x = torch.abs(fx_hat) / torch.clamp(fz, min=350.0)
            # (2) Whole-vehicle normal-force-weighted lateral utilization |m * ay| / sum(Fz) <= mean_Fz(mu_pred)
            mu_bar_fz = (mu_pred * fz).sum(dim=-1) / torch.clamp(fz.sum(dim=-1), min=1500.0)
            ay_util_veh = torch.abs(p.mass * ay) / torch.clamp(fz.sum(dim=-1), min=1500.0)
            l_dyn_env = (F.relu(mu_util_x - mu_pred - 0.025) ** 2).mean() + (F.relu(ay_util_veh - mu_bar_fz - 0.025) ** 2).mean()
            l_dyn = l_dyn_lat + 1.2 * l_dyn_env
        else:
            l_dyn = torch.zeros((), device=beta_pred.device)

        total = l_sup + phys_warmup * (self.lambda_kin * l_kin + self.lambda_dyn * l_dyn)
        return {
            "loss": total,
            "l_sup": l_sup.detach(),
            "l_sup_beta": l_sup_beta.detach(),
            "l_sup_mu": l_sup_mu_wheel.detach(),
            "l_kin": l_kin.detach(),
            "l_dyn": l_dyn.detach(),
        }

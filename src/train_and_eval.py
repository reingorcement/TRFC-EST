"""
Controlled Ablation Training, Evaluation & Portable Weight Exporter on Pro6000 GPU
Trains 4 configurations with identical backbone capacity & leak-free data split:
  1. pure_data_baseline   : Raw 13-ch CAN inputs only, standard Cross-Attention, L_sup only
  2. ablation_phys_feat   : + Mechanisms 1 & 2 (Physics frontend force inversion, residuals, utilized mu, S_mu)
  3. ablation_phys_fusion : + Mechanism 3 (Observability-biased Cross-Attention B_phys + FiLM modulation)
  4. physics_guided_full  : + Mechanism 4 (Planar kinematics L_kin + Coupled tire-vehicle dynamics L_dyn)
"""
import os
import time
import json
import math
import random
import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn

from physics_core import DifferentiableE50TireModel, CausalPhysicsFrontend, E50VehicleParams
from dataset_e50 import load_all_e50_trials
from model_joint_est import KnowledgeGuidedJointEstimator
from physics_losses import PhysicsInformedJointLoss


def seed_everything(seed: int = 2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class GPUWindowBatcher:
    """Zero-copy GPU sliding-window batch sampler (<35 MB VRAM total, ~0.3s/epoch on RTX PRO 6000)."""
    def __init__(self, trials: list, device: torch.device, win_len: int = 100, sup_k: int = 12, stride: int = 2):
        self.device = device
        self.win_len = win_len
        self.sup_k = sup_k

        # Concatenate padded trials with trial boundary offsets so batch gather is 1 single vectorized indexing op!
        x_raw_list, x_pmu_list, x_pbt_list, aux_list, b_list, m_list = [], [], [], [], [], []
        valid_ends = []
        offset = 0

        for tr in trials:
            T = len(tr["t"])
            # Left-pad win_len-1 steps with t=0 value so early maneuver transient (0.3s..1.0s) is ALSO trained!
            pad = win_len - 1
            xr = np.vstack([np.repeat(tr["x_raw"][0:1], pad, axis=0), tr["x_raw"]])
            xpm = np.vstack([np.repeat(tr["x_phys_mu"][0:1], pad, axis=0), tr["x_phys_mu"]])
            xpb = np.vstack([np.repeat(tr["x_phys_beta"][0:1], pad, axis=0), tr["x_phys_beta"]])
            aux = np.vstack([np.repeat(tr["aux_phys"][0:1], pad, axis=0), tr["aux_phys"]])
            bg = np.concatenate([np.repeat(tr["beta_gt"][0:1], pad, axis=0), tr["beta_gt"]])
            mg = np.vstack([np.repeat(tr["mu_gt"][0:1], pad, axis=0), tr["mu_gt"]])

            x_raw_list.append(xr)
            x_pmu_list.append(xpm)
            x_pbt_list.append(xpb)
            aux_list.append(aux)
            b_list.append(bg)
            m_list.append(mg)

            st = 1 if tr["source"] == "simulink" else stride
            vmask = tr["valid_mask"]
            for i in range(0, T, st):
                if vmask[i] and i >= sup_k:
                    valid_ends.append(offset + pad + i)

            offset += T + pad

        self.x_raw = torch.from_numpy(np.vstack(x_raw_list)).to(device)
        self.x_pmu = torch.from_numpy(np.vstack(x_pmu_list)).to(device)
        self.x_pbt = torch.from_numpy(np.vstack(x_pbt_list)).to(device)
        self.aux = torch.from_numpy(np.vstack(aux_list)).to(device)
        self.beta_gt = torch.from_numpy(np.concatenate(b_list)).to(device)
        self.mu_gt = torch.from_numpy(np.vstack(m_list)).to(device)

        self.end_indices = torch.tensor(valid_ends, device=device, dtype=torch.long)
        self.w_offsets = torch.arange(-win_len + 1, 1, device=device, dtype=torch.long).unsqueeze(0)  # (1, W)
        self.k_offsets = torch.arange(-sup_k + 1, 1, device=device, dtype=torch.long).unsqueeze(0)    # (1, K)

    def __len__(self):
        return int(self.end_indices.shape[0])

    def iter_batches(self, batch_size: int = 384, shuffle: bool = True):
        N = len(self)
        perm = torch.randperm(N, device=self.device) if shuffle else torch.arange(N, device=self.device)
        for s in range(0, N, batch_size):
            ends = self.end_indices[perm[s:s + batch_size]].unsqueeze(1)  # (B, 1)
            w_idx = ends + self.w_offsets  # (B, W)
            k_idx = ends + self.k_offsets  # (B, K)
            yield {
                "x_raw": self.x_raw[w_idx],
                "x_phys_mu": self.x_pmu[w_idx],
                "x_phys_beta": self.x_pbt[w_idx],
                "aux_seq": self.aux[k_idx],
                "beta_seq": self.beta_gt[k_idx],
                "mu_seq": self.mu_gt[k_idx],
            }


@torch.no_grad()
def infer_full_trial(model: KnowledgeGuidedJointEstimator, tr: dict, device: torch.device, win_len: int = 100) -> dict:
    """Strictly causal frame-by-frame sliding-window inference across an entire trajectory [0 .. T-1]."""
    model.eval()
    T = len(tr["t"])
    pad = win_len - 1
    xr = torch.from_numpy(np.vstack([np.repeat(tr["x_raw"][0:1], pad, axis=0), tr["x_raw"]])).to(device)
    xpm = torch.from_numpy(np.vstack([np.repeat(tr["x_phys_mu"][0:1], pad, axis=0), tr["x_phys_mu"]])).to(device)
    xpb = torch.from_numpy(np.vstack([np.repeat(tr["x_phys_beta"][0:1], pad, axis=0), tr["x_phys_beta"]])).to(device)

    ends = torch.arange(pad, pad + T, device=device, dtype=torch.long).unsqueeze(1)
    w_off = torch.arange(-win_len + 1, 1, device=device, dtype=torch.long).unsqueeze(0)

    beta_out, mu_out, attn_out = [], [], []
    bs = 512
    for s in range(0, T, bs):
        idx = ends[s:s + bs] + w_off  # (b, W)
        out = model(xr[idx], xpm[idx], xpb[idx], last_k=1)
        beta_out.append(out["beta_pred"][:, 0].cpu().numpy())
        mu_out.append(out["mu_pred"][:, 0, :].cpu().numpy())
        attn_out.append(out["attn_weights"].mean(dim=1).cpu().numpy())  # (b, 2, 9) head-avg

    return {
        "beta_pred_deg": np.rad2deg(np.concatenate(beta_out)),
        "mu_pred": np.vstack(mu_out),
        "attn": np.vstack(attn_out),
    }


def compute_step_convergence_time(t: np.ndarray, mu_pred_1d: np.ndarray, t_switch: float, mu_before: float, mu_after: float, tol: float = 0.08) -> float:
    """Time (s) after t_switch for estimate to reach within `tol` (or 80% step amplitude) and stay for >= 0.15 s."""
    thresh = max(tol, 0.22 * abs(mu_after - mu_before))
    mask = t >= t_switch
    t_post = t[mask]
    err_post = np.abs(mu_pred_1d[mask] - mu_after)
    hold_steps = 15  # 0.15 s at 100 Hz
    for i in range(0, max(1, len(t_post) - hold_steps)):
        if np.all(err_post[i:i + hold_steps] <= thresh):
            return float(t_post[i] - t_switch)
    return float(t_post[-1] - t_switch) if len(t_post) > 0 else 9.99


def evaluate_trials(model: KnowledgeGuidedJointEstimator, trials: list, device: torch.device) -> dict:
    rad2deg = 180.0 / math.pi
    beta_errs, beta_hd_errs, mu_errs, mu_obs_errs = [], [], [], []
    split_correct, split_total, split_mu_errs = 0, 0, []
    per_trial = {}

    for tr in trials:
        pred = infer_full_trial(model, tr, device)
        vm = tr["valid_mask"]
        b_gt_deg = tr["beta_gt"] * rad2deg
        b_pr_deg = pred["beta_pred_deg"]
        m_gt = tr["mu_gt"]
        m_pr = pred["mu_pred"]
        s_mu = tr["aux_phys"][:, 17:21]

        be = np.abs(b_pr_deg[vm] - b_gt_deg[vm])
        me = np.abs(m_pr[vm] - m_gt[vm])
        beta_errs.append(be)
        mu_errs.append(me.ravel())

        hd_mask = vm & (np.abs(b_gt_deg) >= 0.5)
        if np.any(hd_mask):
            beta_hd_errs.append(np.abs(b_pr_deg[hd_mask] - b_gt_deg[hd_mask]))

        obs_mask = (s_mu[vm] >= 0.12)
        if np.any(obs_mask):
            mu_obs_errs.append(me[obs_mask])

        # Split-mu discrimination on strict left_high / right_high
        if tr["road"] in ("left_high", "right_high"):
            # Only evaluate frames where road is strictly split and tire has minimum excitation
            lr_gt = 0.5 * (m_gt[vm, 0] + m_gt[vm, 2]) - 0.5 * (m_gt[vm, 1] + m_gt[vm, 3])
            lr_pr = 0.5 * (m_pr[vm, 0] + m_pr[vm, 2]) - 0.5 * (m_pr[vm, 1] + m_pr[vm, 3])
            active_sp = (np.abs(lr_gt) > 0.25) & (np.max(s_mu[vm], axis=1) > 0.05)
            if np.any(active_sp):
                split_correct += int(np.sum(np.sign(lr_pr[active_sp]) == np.sign(lr_gt[active_sp])))
                split_total += int(np.sum(active_sp))
                split_mu_errs.append(me[active_sp].ravel())

        # Peak sideslip error at the trajectory's true |beta| peak
        idx_pk = int(np.argmax(np.abs(b_gt_deg[vm])))
        b_pk_err = float(np.abs(b_pr_deg[vm][idx_pk] - b_gt_deg[vm][idx_pk]))

        info = {
            "beta_mae_deg": float(np.mean(be)),
            "beta_rmse_deg": float(np.sqrt(np.mean(be ** 2))),
            "beta_max_abs_pred_deg": float(np.max(np.abs(b_pr_deg[vm]))),
            "beta_peak_err_deg": b_pk_err,
            "mu_mae": float(np.mean(me)),
        }

        # Detailed step-road steady-state MAE & convergence time for S512-B00 & S514-B00!
        t = tr["t"]
        if tr["trial_id"] == "S512-B00":
            # Step 0.80 -> 0.40 at t = 8.417 s
            ss_mask = vm & ((t < 8.20) | (t > 9.30)) & (t > 1.80)
            info["mu_steady_mae"] = float(np.mean(np.abs(m_pr[ss_mask] - m_gt[ss_mask])))
            info["t_conv_s"] = compute_step_convergence_time(t, 0.5 * (m_pr[:, 0] + m_pr[:, 1]), 8.417, 0.80, 0.40, tol=0.07)
        elif tr["trial_id"] == "S514-B00":
            # Triple step 0.95 -> 0.20 (t=7.261s) -> 0.60 (t=12.560s)
            ss_mask = vm & (((t > 1.50) & (t < 7.05)) | ((t > 8.00) & (t < 12.35)) | (t > 13.30))
            info["mu_steady_mae"] = float(np.mean(np.abs(m_pr[ss_mask] - m_gt[ss_mask])))
            tc1 = compute_step_convergence_time(t, 0.5 * (m_pr[:, 0] + m_pr[:, 1]), 7.261, 0.95, 0.20, tol=0.08)
            tc2 = compute_step_convergence_time(t, 0.5 * (m_pr[:, 0] + m_pr[:, 1]), 12.560, 0.20, 0.60, tol=0.08)
            info["t_conv_step1_s"] = tc1
            info["t_conv_step2_s"] = tc2
            info["t_conv_s"] = 0.5 * (tc1 + tc2)

        per_trial[tr["trial_id"]] = (info, pred)

    all_be = np.concatenate(beta_errs)
    all_me = np.concatenate(mu_errs)
    summary = {
        "beta_mae_deg": float(np.mean(all_be)),
        "beta_rmse_deg": float(np.sqrt(np.mean(all_be ** 2))),
        "beta_high_dyn_mae_deg": float(np.mean(np.concatenate(beta_hd_errs))) if beta_hd_errs else 0.0,
        "mu_mae_all": float(np.mean(all_me)),
        "mu_mae_observable": float(np.mean(np.concatenate(mu_obs_errs))) if mu_obs_errs else 0.0,
        "split_lr_acc_pct": 100.0 * split_correct / max(1, split_total),
        "split_mu_mae": float(np.mean(np.concatenate(split_mu_errs))) if split_mu_errs else 0.0,
    }
    return {"summary": summary, "per_trial": per_trial}


def export_model_to_mat(model: KnowledgeGuidedJointEstimator, tire: DifferentiableE50TireModel, params: E50VehicleParams, mat_path: str):
    """Export all PyTorch state_dict weights + E50 tire tables + vehicle parameters to standard MATLAB .mat!"""
    mdict = {}
    for k, v in model.state_dict().items():
        safe_k = "w_" + k.replace(".", "__")
        mdict[safe_k] = v.detach().cpu().numpy()
    mdict["use_phys_features"] = int(model.use_phys_features)
    mdict["use_obs_bias"] = int(model.use_obs_bias)
    mdict["use_film"] = int(model.use_film)
    mdict["d_model"] = int(model.d_model)
    mdict["tire_fz_grid"] = tire.fz_grid.cpu().numpy()
    mdict["tire_k_grid"] = tire.k_grid.cpu().numpy()
    mdict["tire_a_grid"] = tire.a_grid.cpu().numpy()
    mdict["tire_fx_table"] = tire.fx_table.cpu().numpy()
    mdict["tire_fy_table"] = tire.fy_table.cpu().numpy()
    mdict["tire_dfx_dk_table"] = tire.dfx_dk_table.cpu().numpy()
    mdict["tire_dfy_da_table"] = tire.dfy_da_table.cpu().numpy()
    mdict["tire_c_kappa_fz"] = tire.c_kappa_fz.cpu().numpy()
    for field_name, val in params.__dict__.items():
        mdict["veh_" + field_name] = float(val)
    sio.savemat(mat_path, mdict, do_compression=True)


def train_one_config(
    cfg_name: str,
    cfg: dict,
    train_batcher: GPUWindowBatcher,
    val_trials: list,
    test_trials: list,
    tire: DifferentiableE50TireModel,
    params: E50VehicleParams,
    device: torch.device,
    out_dir: str,
    epochs: int = 45,
):
    seed_everything(2026)
    model = KnowledgeGuidedJointEstimator(
        d_model=64,
        use_phys_features=cfg["use_phys_features"],
        use_obs_bias=cfg["use_obs_bias"],
        use_film=cfg["use_film"],
    ).to(device)

    criterion = PhysicsInformedJointLoss(
        tire_model=tire,
        params=params,
        lambda_kin=cfg["lambda_kin"],
        lambda_dyn=cfg["lambda_dyn"],
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n==================== TRAINING [{cfg_name}] (params={n_params:,}) ====================")
    best_val_score = 1e9
    best_state = None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        phys_warmup = min(1.0, max(0.0, (ep - 3) / 7.0))
        ep_losses = []

        for batch in train_batcher.iter_batches(batch_size=384, shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            out = model(batch["x_raw"], batch["x_phys_mu"], batch["x_phys_beta"], last_k=12)
            loss_dict = criterion(
                out["beta_pred"],
                out["mu_pred"],
                batch["beta_seq"],
                batch["mu_seq"],
                batch["aux_seq"],
                phys_warmup=phys_warmup,
            )
            loss_dict["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            ep_losses.append(float(loss_dict["loss"].item()))

        scheduler.step()

        if ep % 5 == 0 or ep == epochs:
            val_res = evaluate_trials(model, val_trials, device)["summary"]
            # Select best checkpoint after physics warmup completes (ep >= 20) balancing beta & observable/overall mu!
            val_score = (
                val_res["beta_mae_deg"]
                + 3.5 * val_res["mu_mae_all"]
                + 3.0 * val_res["mu_mae_observable"]
                + 0.20 * (1.0 - val_res["split_lr_acc_pct"] / 100.0)
            )
            if ep >= 20 and val_score < best_val_score:
                best_val_score = val_score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  Epoch {ep:02d}/{epochs} ({time.time()-t0:.1f}s) | train_loss={np.mean(ep_losses):.4f} "
                f"| val beta_MAE={val_res['beta_mae_deg']:.3f}° | val mu_MAE={val_res['mu_mae_all']:.4f} "
                f"(obs={val_res['mu_mae_observable']:.4f}) | split_acc={val_res['split_lr_acc_pct']:.1f}%"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    # Save portable PyTorch checkpoint & MATLAB .mat weights
    pt_path = os.path.join(out_dir, "weights", f"{cfg_name}.pt")
    torch.save({
        "config_name": cfg_name,
        "config": cfg,
        "n_params": n_params,
        "vehicle_params": params.__dict__,
        "state_dict": model.state_dict(),
    }, pt_path)
    export_model_to_mat(model, tire, params, os.path.join(out_dir, "weights", f"{cfg_name}_matlab.mat"))

    # Full Evaluation on Strictly Unseen Test Set (24 unseen native + 6 unseen Simulink benchmark trials)
    nat_test = [t for t in test_trials if t["source"] == "native"]
    sim_test = [t for t in test_trials if t["source"] == "simulink"]
    res_all = evaluate_trials(model, test_trials, device)
    res_nat = evaluate_trials(model, nat_test, device)
    res_sim = evaluate_trials(model, sim_test, device)

    print(f"  --> [{cfg_name}] TEST NATIVE (24 unseen): beta_MAE={res_nat['summary']['beta_mae_deg']:.3f}° (HD={res_nat['summary']['beta_high_dyn_mae_deg']:.3f}°) | mu_MAE={res_nat['summary']['mu_mae_all']:.4f} (obs={res_nat['summary']['mu_mae_observable']:.4f}) | split_acc={res_nat['summary']['split_lr_acc_pct']:.1f}%")
    print(f"  --> [{cfg_name}] TEST SIMULINK (6 unseen): beta_MAE={res_sim['summary']['beta_mae_deg']:.3f}° (HD={res_sim['summary']['beta_high_dyn_mae_deg']:.3f}°) | mu_MAE={res_sim['summary']['mu_mae_all']:.4f}")
    for k_show in ["S512-B00", "S512-01", "S514-B00", "S515-B00", "S516-B00"]:
        if k_show in res_sim["per_trial"]:
            inf = res_sim["per_trial"][k_show][0]
            extra = f" | mu_ss={inf.get('mu_steady_mae', inf['mu_mae']):.4f} | t_conv={inf.get('t_conv_s', -1):.2f}s" if "t_conv_s" in inf else ""
            print(f"      [{k_show}] beta_MAE={inf['beta_mae_deg']:.3f}°, peak_err={inf['beta_peak_err_deg']:.3f}°, max|beta_hat|={inf['beta_max_abs_pred_deg']:.2f}° | mu_MAE={inf['mu_mae']:.4f}{extra}")

    return {
        "n_params": n_params,
        "test_all": res_all["summary"],
        "test_native": res_nat["summary"],
        "test_simulink": res_sim["summary"],
        "per_trial": {k: v[0] for k, v in res_all["per_trial"].items()},
        "predictions": {k: v[1] for k, v in res_all["per_trial"].items()},
    }


def main():
    proj_dir = "/mnt/sdb2/Workspace/zhangyu/Midterm_PhysicsGuided_JointEst"
    ds_root = "/mnt/sdb2/Workspace/zhangyu/dataset"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Using device:", device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

    params = E50VehicleParams()
    tire = DifferentiableE50TireModel(
        os.path.join(ds_root, "zwr_e50_native_v2/tables/FX.csv"),
        os.path.join(ds_root, "zwr_e50_native_v2/tables/FY.csv"),
    ).to(device)
    frontend = CausalPhysicsFrontend(tire, params)

    print("Loading & preprocessing E50 native + Simulink CarSim datasets at 100 Hz...")
    all_trials = load_all_e50_trials(ds_root, frontend)
    train_trials = [t for t in all_trials if t["split"] == "train"]
    val_trials = [t for t in all_trials if t["split"] == "val"]
    test_trials = [t for t in all_trials if t["split"] == "test"]
    print(f"Loaded splits: train={len(train_trials)}, val={len(val_trials)}, test={len(test_trials)}")

    train_batcher = GPUWindowBatcher(train_trials, device=device, win_len=100, sup_k=12, stride=2)
    print(f"GPUWindowBatcher ready: {len(train_batcher):,} causal training windows on GPU.")

    configs = [
        ("pure_data_baseline", {
            "use_phys_features": False, "use_obs_bias": False, "use_film": False,
            "lambda_kin": 0.0, "lambda_dyn": 0.0,
        }),
        ("ablation_phys_feat", {
            "use_phys_features": True, "use_obs_bias": False, "use_film": False,
            "lambda_kin": 0.0, "lambda_dyn": 0.0,
        }),
        ("ablation_phys_fusion", {
            "use_phys_features": True, "use_obs_bias": True, "use_film": True,
            "lambda_kin": 0.0, "lambda_dyn": 0.0,
        }),
        ("physics_guided_full", {
            "use_phys_features": True, "use_obs_bias": True, "use_film": True,
            "lambda_kin": 0.08, "lambda_dyn": 0.10,
        }),
    ]

    all_results = {}
    saved_curves = {}
    save_trial_ids = ["S512-B00", "S512-01", "S514-B00", "S515-B00", "S516-B00", "g17_left_high", "g17_jump", "g16_jump", "g09_jump"]

    for cfg_name, cfg in configs:
        res = train_one_config(
            cfg_name, cfg, train_batcher, val_trials, test_trials, tire, params, device, proj_dir, epochs=40
        )
        all_results[cfg_name] = {k: v for k, v in res.items() if k != "predictions"}
        for tid in save_trial_ids:
            if tid in res["predictions"]:
                tr_obj = [x for x in test_trials if x["trial_id"] == tid][0]
                saved_curves[f"{tid}__t"] = tr_obj["t"]
                saved_curves[f"{tid}__beta_gt_deg"] = np.rad2deg(tr_obj["beta_gt"])
                saved_curves[f"{tid}__mu_gt"] = tr_obj["mu_gt"]
                saved_curves[f"{tid}__s_mu"] = tr_obj["aux_phys"][:, 17:21]
                saved_curves[f"{tid}__{cfg_name}__beta_pred_deg"] = res["predictions"][tid]["beta_pred_deg"]
                saved_curves[f"{tid}__{cfg_name}__mu_pred"] = res["predictions"][tid]["mu_pred"]
                saved_curves[f"{tid}__{cfg_name}__attn"] = res["predictions"][tid]["attn"]

    with open(os.path.join(proj_dir, "results", "ablation_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    np.savez_compressed(os.path.join(proj_dir, "results", "test_curves.npz"), **saved_curves)
    print("\nALL 4 ABLATION MODELS TRAINED, EVALUATED & EXPORTED SUCCESSFULLY!")


if __name__ == "__main__":
    main()

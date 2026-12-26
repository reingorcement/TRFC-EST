"""
Server Training, Out-of-Fold Window Selector Fitting & Comprehensive RC1 Validation on Pro6000 GPU
Strict Anti-Leakage Split for Local CarSim Validation:
  - 100% of ALL `5.1.2` trajectories (`S512-B00, S512-01..05`), `S514-B00` (5.1.4 triple-step), `S516-B00`,
    AND 4 unseen native maneuver groups (`g06, g09, g16, g17` = 24 trials) are STRICTLY HELD OUT in Test!
  - Training randomly augments across ALL 3 drivetrain torque topologies:
      '1_total' (single-motor total torque), '2_axle' (dual-motor axle torque), '4_wheel' (distributed torque)
     PLUS L2 single-wheel mask dropout so ONE checkpoint works across any vehicle torque topology & cleaning state!
"""
import os
import time
import json
import math
import pickle
import random
import numpy as np
import pandas as pd
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F

from rc1_torque_and_physics import ReferenceTireSurface, MaskAwareCausalPhysicsFrontend, VehicleNominalParams
from rc1_cleaning import inject_realistic_chassis_faults, causal_four_level_clean
from rc1_window_model import (
    WINDOW_SECONDS,
    WINDOW_STEPS,
    MultiWindowJointEstimator,
    GumbelWindowSelectorMLP,
    ConditionAdaptiveWindowSelector,
)


NATIVE_TEST_GROUPS = {"g06", "g09", "g16", "g17"}
NATIVE_VAL_GROUPS = {"g05", "g12"}
PILOT_TEST_KEYS = {"S512-B00", "S512-01", "S512-02", "S512-03", "S512-04", "S512-05", "S514-B00", "S516-B00"}
PILOT_VAL_KEYS = {"S513-02", "S514-03", "S515-02"}
PILOT_EXCLUDE_KEYS = {"S514-02"}


def seed_all(seed: int = 2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def causal_boxcar_1khz_to_100hz(arr: np.ndarray) -> np.ndarray:
    idx = np.arange(0, arr.shape[0], 10)
    out = np.empty((len(idx),) + arr.shape[1:], dtype=np.float64)
    out[0] = arr[0]
    for k in range(1, len(idx)):
        ie = idx[k] + 1
        out[k] = np.mean(arr[max(0, ie - 10):ie], axis=0)
    return out


def load_raw_episodes(ds_root: str) -> list:
    nat_dir = os.path.join(ds_root, "zwr_e50_native_v2")
    pil_dir = os.path.join(ds_root, "zwr_e50_pilot_v1")
    episodes = []

    df_n = pd.read_csv(os.path.join(nat_dir, "trials.csv"))
    for row in df_n.itertuples():
        if str(row.case_status) != "complete":
            continue
        p = os.path.join(nat_dir, f"{row.group}_{row.road}", "raw.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=True)
        t_100 = z["t"].astype(np.float64)[::10]
        Y_100 = causal_boxcar_1khz_to_100hz(z["outputs"].astype(np.float64))
        ei = {str(x).upper(): i for i, x in enumerate(z["export_names"])}

        obs8 = np.column_stack([
            Y_100[:, ei["STEER_SW"]], Y_100[:, ei["AVZ"]], Y_100[:, ei["AX"]], Y_100[:, ei["AY"]],
            Y_100[:, ei["AVY_L1"]], Y_100[:, ei["AVY_R1"]], Y_100[:, ei["AVY_L2"]], Y_100[:, ei["AVY_R2"]],
        ])
        trq4 = Y_100[:, [ei["MY_DR_L1"], ei["MY_DR_R1"], ei["MY_DR_L2"], ei["MY_DR_R2"]]]
        vx_gt = Y_100[:, ei["VX"]] / 3.6
        beta_gt = np.deg2rad(Y_100[:, ei["BETA"]]).astype(np.float32)
        mu_gt = Y_100[:, [ei["MUX_L1"], ei["MUX_R1"], ei["MUX_L2"], ei["MUX_R2"]]].astype(np.float32)

        grp = str(row.group)
        sp = "test" if grp in NATIVE_TEST_GROUPS else ("val" if grp in NATIVE_VAL_GROUPS else "train")
        episodes.append({
            "trial_id": f"{grp}_{row.road}",
            "source": "native",
            "group": grp,
            "road": str(row.road),
            "split": sp,
            "t": t_100.astype(np.float32),
            "obs8": obs8,
            "trq4": trq4,
            "vx_gt": vx_gt.astype(np.float32),
            "beta_gt": beta_gt,
            "mu_gt": mu_gt,
            "valid_mask": (vx_gt >= 3.0) & (t_100 >= 0.35),
        })

    df_p = pd.read_csv(os.path.join(pil_dir, "trials.csv"))
    for row in df_p.itertuples():
        rk = str(row.run_key)
        if rk in PILOT_EXCLUDE_KEYS:
            continue
        mp = os.path.join(pil_dir, str(row.path))
        if not os.path.exists(mp):
            mp = os.path.join(pil_dir, "raw", f"{rk}.mat")
        if not os.path.exists(mp):
            continue
        md = sio.loadmat(mp, simplify_cells=True)
        t_raw = md["t_y"].astype(np.float64).ravel()
        Y_100 = causal_boxcar_1khz_to_100hz(md["Y"].astype(np.float64))
        U_100 = md["U"].astype(np.float64)[::10]
        t_100 = t_raw[::10]
        yi = {str(x).upper(): i for i, x in enumerate(md["channels"]["output"])}
        ui = {str(x).upper(): i for i, x in enumerate(md["channels"]["input"])}

        obs8 = np.column_stack([
            Y_100[:, yi["STEER_SW"]], Y_100[:, yi["AVZ"]], Y_100[:, yi["AX"]], Y_100[:, yi["AY"]],
            Y_100[:, yi["AVY_L1"]], Y_100[:, yi["AVY_R1"]], Y_100[:, yi["AVY_L2"]], Y_100[:, yi["AVY_R2"]],
        ])
        trq4 = Y_100[:, [yi["MY_DR_L1"], yi["MY_DR_R1"], yi["MY_DR_L2"], yi["MY_DR_R2"]]]
        vx_gt = Y_100[:, yi["VX"]] / 3.6
        beta_gt = np.deg2rad(Y_100[:, yi["BETA"]]).astype(np.float32)
        mu_gt = U_100[:, [ui["IMP_MUX_L1"], ui["IMP_MUX_R1"], ui["IMP_MUX_L2"], ui["IMP_MUX_R2"]]].astype(np.float32)

        sp = "test" if rk in PILOT_TEST_KEYS else ("val" if rk in PILOT_VAL_KEYS else "train")
        episodes.append({
            "trial_id": rk,
            "source": "simulink",
            "group": str(row.family),
            "road": str(getattr(row, "road_summary", "sim")),
            "split": sp,
            "t": t_100.astype(np.float32),
            "obs8": obs8,
            "trq4": trq4,
            "vx_gt": vx_gt.astype(np.float32),
            "beta_gt": beta_gt,
            "mu_gt": mu_gt,
            "valid_mask": (vx_gt >= 3.0) & ((t_100 - t_100[0]) >= 0.30),
        })
    return episodes


def build_processed_views(episodes: list, fe: MaskAwareCausalPhysicsFrontend, modes=("1_total", "2_axle", "4_wheel")) -> list:
    out = []
    rng = np.random.default_rng(2026)
    for ep in episodes:
        views = {}
        for tm in modes:
            views[tm] = fe.process_episode(ep["obs8"], ep["trq4"], torque_mode=tm)
        if ep["split"] == "train":
            T = len(ep["t"])
            cv8 = np.ones((T, 8), dtype=bool)
            bad_w = int(rng.integers(0, 4))
            s0 = int(0.25 * T)
            cv8[s0:min(T, s0 + 120), 4 + bad_w] = False
            views["l2_aug"] = fe.process_episode(ep["obs8"], ep["trq4"], torque_mode="1_total", chan_valid_8=cv8)
        out.append({**ep, "views": views})
    return out


class GPUMultiWindowBatcher:
    def __init__(self, episodes: list, device: torch.device, win_max: int = 200, stride: int = 3, include_aug: bool = True):
        self.device = device
        self.win_max = win_max
        x_list, g_list, b_list, m_list = [], [], [], []
        ends = []
        offset = 0
        pad = win_max - 1

        view_keys = ["1_total", "2_axle", "4_wheel"] + (["l2_aug"] if include_aug else [])
        for ep in episodes:
            T = len(ep["t"])
            st = 2 if ep["source"] == "simulink" else stride
            for vk in view_keys:
                if vk not in ep["views"]:
                    continue
                vw = ep["views"][vk]
                xp = np.vstack([np.repeat(vw["x_step"][0:1], pad, axis=0), vw["x_step"]])
                gp = np.vstack([np.repeat(vw["g_cond"][0:1], pad, axis=0), vw["g_cond"]])
                bp = np.concatenate([np.repeat(ep["beta_gt"][0:1], pad, axis=0), ep["beta_gt"]])
                mp = np.vstack([np.repeat(ep["mu_gt"][0:1], pad, axis=0), ep["mu_gt"]])

                x_list.append(xp)
                g_list.append(gp)
                b_list.append(bp)
                m_list.append(mp)

                vm = ep["valid_mask"]
                for i in range(0, T, st):
                    if vm[i]:
                        ends.append(offset + pad + i)
                offset += T + pad

        self.x = torch.from_numpy(np.vstack(x_list)).to(device)
        self.g = torch.from_numpy(np.vstack(g_list)).to(device)
        self.b = torch.from_numpy(np.concatenate(b_list)).to(device)
        self.m = torch.from_numpy(np.vstack(m_list)).to(device)
        self.ends = torch.tensor(ends, device=device, dtype=torch.long)
        self.w_off = torch.arange(-win_max + 1, 1, device=device, dtype=torch.long).unsqueeze(0)

    def __len__(self):
        return int(self.ends.shape[0])

    def iter_batches(self, batch_size: int = 512, shuffle: bool = True):
        N = len(self)
        perm = torch.randperm(N, device=self.device) if shuffle else torch.arange(N, device=self.device)
        for s in range(0, N, batch_size):
            e_idx = self.ends[perm[s:s + batch_size]]
            w_idx = e_idx.unsqueeze(1) + self.w_off
            yield self.x[w_idx], self.g[e_idx], self.b[e_idx], self.m[e_idx]


def train_estimator(train_eps: list, device: torch.device, epochs: int = 32, seed: int = 2026) -> MultiWindowJointEstimator:
    seed_all(seed)
    batcher = GPUMultiWindowBatcher(train_eps, device=device, win_max=200, stride=3, include_aug=True)
    model = MultiWindowJointEstimator(in_dim=47, d_model=64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-4)

    rad2deg = 180.0 / math.pi
    for ep in range(1, epochs + 1):
        model.train()
        for x_200, _, b_gt, m_gt in batcher.iter_batches(batch_size=512, shuffle=True):
            opt.zero_grad(set_to_none=True)
            b_all, m_all = model.forward_all_four_windows(x_200)

            w_dyn = (1.0 + 1.5 * torch.clamp(torch.abs(b_gt * rad2deg) / 2.0, 0.0, 2.5)).unsqueeze(1)
            lb = (w_dyn * F.smooth_l1_loss(b_all * rad2deg, b_gt.unsqueeze(1).expand_as(b_all) * rad2deg, beta=0.30, reduction="none")).mean()
            lm = F.smooth_l1_loss(m_all, m_gt.unsqueeze(1).expand_as(m_all), beta=0.045, reduction="mean")
            lr_p = 0.5 * (m_all[:, :, 0] + m_all[:, :, 2]) - 0.5 * (m_all[:, :, 1] + m_all[:, :, 3])
            lr_g = (0.5 * (m_gt[:, 0] + m_gt[:, 2]) - 0.5 * (m_gt[:, 1] + m_gt[:, 3])).unsqueeze(1).expand_as(lr_p)
            llr = F.smooth_l1_loss(lr_p, lr_g, beta=0.04, reduction="mean")

            loss = lb + 2.4 * lm + 0.7 * llr
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    return model


@torch.no_grad()
def predict_episode_four_windows(model: MultiWindowJointEstimator, view: dict, device: torch.device, win_max: int = 200):
    model.eval()
    xs = view["x_step"]
    T = xs.shape[0]
    pad = win_max - 1
    xp = torch.from_numpy(np.vstack([np.repeat(xs[0:1], pad, axis=0), xs])).to(device)
    ends = torch.arange(pad, pad + T, device=device, dtype=torch.long).unsqueeze(1)
    w_off = torch.arange(-win_max + 1, 1, device=device, dtype=torch.long).unsqueeze(0)

    b_out, m_out = [], []
    for s in range(0, T, 512):
        b4, m4 = model.forward_all_four_windows(xp[ends[s:s + 512] + w_off])
        b_out.append(np.rad2deg(b4.cpu().numpy()))
        m_out.append(m4.cpu().numpy())
    return np.vstack(b_out), np.vstack(m_out)


def fit_oof_window_selectors(train_eps: list, device: torch.device):
    groups = sorted(list({ep["group"] for ep in train_eps}))
    n_folds = 4
    fold_map = {g: (i % n_folds) for i, g in enumerate(groups)}

    g_all, eb_all, em_all = [], [], []
    t0 = time.time()
    for f in range(n_folds):
        tr_sub = [ep for ep in train_eps if fold_map[ep["group"]] != f]
        va_sub = [ep for ep in train_eps if fold_map[ep["group"]] == f]
        m_fold = train_estimator(tr_sub, device=device, epochs=22, seed=2026 + f)

        for ep in va_sub:
            vm = ep["valid_mask"]
            for tm in ("1_total", "2_axle", "4_wheel"):
                vw = ep["views"][tm]
                b4, m4 = predict_episode_four_windows(m_fold, vw, device)
                b_gt_deg = np.rad2deg(ep["beta_gt"])[:, None]
                m_gt = ep["mu_gt"][:, None, :]
                eb = np.abs(b4[vm] - b_gt_deg[vm])
                em = np.mean(np.abs(m4[vm] - m_gt[vm]), axis=-1)
                g_all.append(vw["g_cond"][vm])
                eb_all.append(eb)
                em_all.append(em)
        print(f"  [OOF Fold {f+1}/{n_folds}] done in {time.time()-t0:.1f}s (accumulated {sum(len(x) for x in g_all):,} OOF frames)")

    G = np.vstack(g_all)
    EB = np.vstack(eb_all)
    EM = np.vstack(em_all)

    sel_beta = ConditionAdaptiveWindowSelector("beta", eps_tol=0.008, debounce_steps=6).fit_oof(G, EB)
    sel_mu = ConditionAdaptiveWindowSelector("mu", eps_tol=0.006, debounce_steps=8, jump_break_thr=0.14).fit_oof(G, EM)

    g_t = torch.from_numpy(G.astype(np.float32)).to(device)
    eb_t = torch.from_numpy(EB.astype(np.float32)).to(device)
    em_t = torch.from_numpy(EM.astype(np.float32)).to(device)
    win_cost = torch.tensor([0.25, 0.50, 1.00, 2.00], device=device).unsqueeze(0)

    gumbel_b = GumbelWindowSelectorMLP(g_dim=10).to(device)
    gumbel_m = GumbelWindowSelectorMLP(g_dim=10).to(device)
    for gsel, err_t, sc, c_pen in [(gumbel_b, eb_t, 0.5, 0.004), (gumbel_m, em_t, 0.05, 0.005)]:
        opt = torch.optim.AdamW(gsel.parameters(), lr=2e-3)
        N = g_t.shape[0]
        for ep in range(18):
            perm = torch.randperm(N, device=device)
            for s in range(0, N, 1024):
                idx = perm[s:s + 1024]
                opt.zero_grad(set_to_none=True)
                _, probs = gsel(g_t[idx], tau=0.8)
                loss = ((probs * (err_t[idx] / sc + c_pen * win_cost)).sum(dim=-1)).mean()
                loss.backward()
                opt.step()

    return sel_beta, sel_mu, gumbel_b, gumbel_m


def evaluate_windows_and_cleaning(
    model: MultiWindowJointEstimator,
    sel_beta: ConditionAdaptiveWindowSelector,
    sel_mu: ConditionAdaptiveWindowSelector,
    gumbel_b: GumbelWindowSelectorMLP,
    gumbel_m: GumbelWindowSelectorMLP,
    test_eps: list,
    fe: MaskAwareCausalPhysicsFrontend,
    device: torch.device,
) -> dict:
    topo_summary = {}
    key_trials_detail = {}

    for tm in ("1_total", "2_axle", "4_wheel"):
        pol_errs_b = {p: [] for p in ["fixed_0.25s", "fixed_0.5s", "fixed_1.0s", "fixed_2.0s", "adaptive_tree", "adaptive_gumbel"]}
        pol_errs_m = {p: [] for p in ["fixed_0.25s", "fixed_0.5s", "fixed_1.0s", "fixed_2.0s", "adaptive_tree", "adaptive_gumbel"]}
        pol_win_b = {p: [] for p in pol_errs_b}
        pol_win_m = {p: [] for p in pol_errs_m}

        for ep in test_eps:
            vw = ep["views"][tm]
            vm = ep["valid_mask"]
            b4, m4 = predict_episode_four_windows(model, vw, device)
            b_gt = np.rad2deg(ep["beta_gt"])
            m_gt = ep["mu_gt"]
            g_seq = vw["g_cond"]

            kb_tree = sel_beta.choose_sequence(g_seq)
            km_tree = sel_mu.choose_sequence(g_seq, m4_seq=m4)

            with torch.no_grad():
                gt_gpu = torch.from_numpy(g_seq).to(device)
                kb_gum = gumbel_b(gt_gpu, deterministic=True)[1].argmax(dim=-1).cpu().numpy()
                km_gum = gumbel_m(gt_gpu, deterministic=True)[1].argmax(dim=-1).cpu().numpy()

            choices = {
                "fixed_0.25s": (np.zeros(len(b_gt), dtype=int), np.zeros(len(b_gt), dtype=int)),
                "fixed_0.5s":  (np.ones(len(b_gt), dtype=int),  np.ones(len(b_gt), dtype=int)),
                "fixed_1.0s":  (np.full(len(b_gt), 2, dtype=int), np.full(len(b_gt), 2, dtype=int)),
                "fixed_2.0s":  (np.full(len(b_gt), 3, dtype=int), np.full(len(b_gt), 3, dtype=int)),
                "adaptive_tree": (kb_tree, km_tree),
                "adaptive_gumbel": (kb_gum, km_gum),
            }

            t_idx = np.arange(len(b_gt))
            for pname, (kb, km) in choices.items():
                bp = b4[t_idx, kb]
                mp = m4[t_idx, km, :]
                pol_errs_b[pname].append(np.abs(bp[vm] - b_gt[vm]))
                pol_errs_m[pname].append(np.abs(mp[vm] - m_gt[vm]).ravel())
                pol_win_b[pname].append(np.array(WINDOW_SECONDS)[kb[vm]])
                pol_win_m[pname].append(np.array(WINDOW_SECONDS)[km[vm]])

            if tm == "1_total" and ep["trial_id"] in ("S512-B00", "S512-01", "S512-03", "S514-B00"):
                tid = ep["trial_id"]
                t_arr = ep["t"]
                detail = {}
                for pname, (kb, km) in choices.items():
                    bp = b4[t_idx, kb]
                    mp = m4[t_idx, km, :]
                    row_d = {
                        "beta_mae_deg": float(np.mean(np.abs(bp[vm] - b_gt[vm]))),
                        "mu_mae": float(np.mean(np.abs(mp[vm] - m_gt[vm]))),
                        "mean_win_beta_s": float(np.mean(np.array(WINDOW_SECONDS)[kb[vm]])),
                        "mean_win_mu_s": float(np.mean(np.array(WINDOW_SECONDS)[km[vm]])),
                        "n_switch_mu": int(np.sum(np.diff(km[vm]) != 0)),
                    }
                    if tid in ("S512-B00", "S512-01"):
                        step_m = (t_arr >= 8.42) & (t_arr <= 9.80)
                        row_d["post_step_mu_mae"] = float(np.mean(np.abs(mp[step_m] - m_gt[step_m])))
                    elif tid == "S514-B00":
                        step_m = ((t_arr >= 7.26) & (t_arr <= 8.80)) | ((t_arr >= 12.56) & (t_arr <= 14.10))
                        row_d["post_step_mu_mae"] = float(np.mean(np.abs(mp[step_m] - m_gt[step_m])))
                    elif tid == "S512-03":
                        weak_m = vm & (vw["g_cond"][:, 5] < 0.06)
                        row_d["weak_exc_mu_mae"] = float(np.mean(np.abs(mp[weak_m] - m_gt[weak_m]))) if np.any(weak_m) else row_d["mu_mae"]
                    detail[pname] = row_d
                key_trials_detail[tid] = detail

        topo_summary[tm] = {
            p: {
                "beta_mae_deg": float(np.mean(np.concatenate(pol_errs_b[p]))),
                "mu_mae": float(np.mean(np.concatenate(pol_errs_m[p]))),
                "mean_win_beta_s": float(np.mean(np.concatenate(pol_win_b[p]))),
                "mean_win_mu_s": float(np.mean(np.concatenate(pol_win_m[p]))),
            }
            for p in pol_errs_b
        }

    sim_test = [ep for ep in test_eps if ep["source"] == "simulink"]
    clean_summary = {}
    for cmode in ("Clean_NoFault", "S0_Uncleaned", "S1_WholeReject", "S2_Graded_L0_L3"):
        b_errs, m_errs, b_fault_errs, m_fault_errs = [], [], [], []
        total_valid_frames, total_output_frames, false_kills_on_clean = 0, 0, 0

        for idx_e, ep in enumerate(sim_test):
            vm = ep["valid_mask"]
            b_gt = np.rad2deg(ep["beta_gt"])
            m_gt = ep["mu_gt"]

            if cmode == "S2_Graded_L0_L3":
                chk_clean = causal_four_level_clean(ep["obs8"], ep["trq4"], mode="S2")
                false_kills_on_clean += int(np.sum(chk_clean["level_code"][vm] >= 2))

            if cmode == "Clean_NoFault":
                vw = ep["views"]["1_total"]
                out_valid = np.ones(len(b_gt), dtype=bool)
                f_any = np.zeros(len(b_gt), dtype=bool)
            else:
                finj = inject_realistic_chassis_faults(ep["obs8"], ep["trq4"], seed=2026 + idx_e)
                m_tag = {"S0_Uncleaned": "S0", "S1_WholeReject": "S1", "S2_Graded_L0_L3": "S2"}[cmode]
                cres = causal_four_level_clean(finj["obs_damaged"], finj["torque_damaged"], mode=m_tag)
                f_any = np.any(finj["gt_fault_8"], axis=1) | finj["gt_fault_trq"]
                out_valid = cres["valid_sample"]
                obs_for_fe = np.where(np.isfinite(cres["obs_clean"]), cres["obs_clean"], 0.0)
                vw = fe.process_episode(
                    obs_for_fe, cres["torque_clean"], torque_mode="1_total",
                    chan_valid_8=cres["chan_valid_8"], torque_valid=cres["torque_valid"],
                )

            b4, m4 = predict_episode_four_windows(model, vw, device)
            kb = sel_beta.choose_sequence(vw["g_cond"])
            km = sel_mu.choose_sequence(vw["g_cond"], m4_seq=m4)
            ti = np.arange(len(b_gt))
            bp = b4[ti, kb]
            mp = m4[ti, km, :]

            eval_m = vm & out_valid
            total_valid_frames += int(np.sum(vm))
            total_output_frames += int(np.sum(eval_m))

            if np.any(eval_m):
                b_errs.append(np.abs(bp[eval_m] - b_gt[eval_m]))
                m_errs.append(np.abs(mp[eval_m] - m_gt[eval_m]).ravel())
            f_eval = vm & f_any & out_valid
            if np.any(f_eval):
                b_fault_errs.append(np.abs(bp[f_eval] - b_gt[f_eval]))
                m_fault_errs.append(np.abs(mp[f_eval] - m_gt[f_eval]).ravel())

        clean_summary[cmode] = {
            "coverage_pct": 100.0 * total_output_frames / max(1, total_valid_frames),
            "beta_mae_deg": float(np.mean(np.concatenate(b_errs))) if b_errs else None,
            "mu_mae": float(np.mean(np.concatenate(m_errs))) if m_errs else None,
            "fault_seg_beta_mae_deg": float(np.mean(np.concatenate(b_fault_errs))) if b_fault_errs else None,
            "fault_seg_mu_mae": float(np.mean(np.concatenate(m_fault_errs))) if m_fault_errs else None,
            "clean_trajectory_l2_false_alarms": false_kills_on_clean,
        }

    return {
        "torque_topology_window_summary": topo_summary,
        "key_carsim_trials_1total_torque": key_trials_detail,
        "cleaning_benchmark_1total_torque": clean_summary,
    }


def main():
    proj_dir = "/mnt/sdb2/Workspace/zhangyu/Midterm_RC1_Clean_Window"
    ds_root = "/mnt/sdb2/Workspace/zhangyu/dataset"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("RC1 Training on:", device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

    params = VehicleNominalParams()
    tire = ReferenceTireSurface(
        os.path.join(proj_dir, "tables", "FX.csv"),
        os.path.join(proj_dir, "tables", "FY.csv"),
    )
    fe = MaskAwareCausalPhysicsFrontend(tire, params)

    print("1. Loading raw episodes & building multi-topology ('1_total', '2_axle', '4_wheel') views...")
    raw_eps = load_raw_episodes(ds_root)
    proc_eps = build_processed_views(raw_eps, fe)
    train_eps = [e for e in proc_eps if e["split"] == "train"]
    val_eps = [e for e in proc_eps if e["split"] == "val"]
    test_eps = [e for e in proc_eps if e["split"] == "test"]
    print(f"   Splits: train={len(train_eps)}, val={len(val_eps)}, test={len(test_eps)} (ALL 5.1.2 & S514-B00 strictly in test!)")

    print("2. Fitting 4-fold group-isolated Out-of-Fold Adaptive Window Selectors (Tree + Gumbel-MLP)...")
    sel_beta, sel_mu, gumbel_b, gumbel_m = fit_oof_window_selectors(train_eps, device)

    print("3. Training final full-split Multi-Window Joint Estimator across all torque topologies & L2 masks...")
    t0 = time.time()
    final_model = train_estimator(train_eps, device=device, epochs=35, seed=2026)
    print(f"   Final estimator trained in {time.time()-t0:.1f}s!")

    torch.save({
        "model_state_dict": final_model.state_dict(),
        "gumbel_beta_state_dict": gumbel_b.state_dict(),
        "gumbel_mu_state_dict": gumbel_m.state_dict(),
        "window_seconds": WINDOW_SECONDS,
        "window_steps": WINDOW_STEPS,
        "vehicle_params": params.__dict__,
    }, os.path.join(proj_dir, "weights", "rc1_multiwindow_joint_est.pt"))

    with open(os.path.join(proj_dir, "weights", "rc1_window_selectors.pkl"), "wb") as f:
        pickle.dump({"sel_beta": sel_beta, "sel_mu": sel_mu}, f)

    print("4. Evaluating Long vs Short vs Adaptive Windows & L0-L3 Cleaning across Unseen Test Set...")
    report = evaluate_windows_and_cleaning(final_model, sel_beta, sel_mu, gumbel_b, gumbel_m, test_eps, fe, device)

    with open(os.path.join(proj_dir, "results", "rc1_server_eval_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n=== [A] TORQUE TOPOLOGY & WINDOW LENGTH SUMMARY (32 STRICTLY UNSEEN TEST TRIALS) ===")
    for tm, pdict in report["torque_topology_window_summary"].items():
        print(f"  Topology [{tm}]:")
        for pname, m in pdict.items():
            print(f"    {pname:16s} | beta_MAE={m['beta_mae_deg']:.3f}° (win={m['mean_win_beta_s']:.2f}s) | mu_MAE={m['mu_mae']:.4f} (win={m['mean_win_mu_s']:.2f}s)")

    print("\n=== [B] KEY CARSIM BENCHMARKS UNDER SINGLE-TOTAL-TORQUE ('1_total') ===")
    for tid, pdict in report["key_carsim_trials_1total_torque"].items():
        print(f"  Trial [{tid}]:")
        for pname, m in pdict.items():
            extra = ""
            if "post_step_mu_mae" in m:
                extra = f" | post_step_mu_MAE={m['post_step_mu_mae']:.4f}"
            if "weak_exc_mu_mae" in m:
                extra = f" | weak_exc_mu_MAE={m['weak_exc_mu_mae']:.4f}"
            print(f"    {pname:16s} | beta={m['beta_mae_deg']:.3f}° | mu={m['mu_mae']:.4f}{extra} | win_mu={m['mean_win_mu_s']:.2f}s (switches={m['n_switch_mu']})")

    print("\n=== [C] TASK-DRIVEN FOUR-LEVEL DATA CLEANING BENCHMARK ('1_total' TORQUE) ===")
    for cm, m in report["cleaning_benchmark_1total_torque"].items():
        print(f"  {cm:18s} | cov={m['coverage_pct']:5.1f}% | all_beta={m['beta_mae_deg']:.3f}° | all_mu={m['mu_mae']:.4f} | fault_seg_beta={str(round(m['fault_seg_beta_mae_deg'],3)) if m['fault_seg_beta_mae_deg'] is not None else 'N/A':>6s}° | fault_seg_mu={str(round(m['fault_seg_mu_mae'],4)) if m['fault_seg_mu_mae'] is not None else 'N/A':>6s} | clean_false_L2={m['clean_trajectory_l2_false_alarms']}")


if __name__ == "__main__":
    main()

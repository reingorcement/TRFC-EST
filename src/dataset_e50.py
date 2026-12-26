"""
E50 CarSim Dataset Loader & Leak-Free Split Builder (100 Hz Causal Anti-Aliased)
Combines:
  1) zwr_e50_native_v2: 113 complete 8s native CarSim 2024.1 trials (20 maneuver groups x 6 roads)
  2) zwr_e50_pilot_v1:  22 valid Simulink CarSim 2024.1 trials (5.1.2 - 5.1.6 maneuvers)
Strict Anti-Leakage Split:
  - Test Set (30 unseen trials):
      * 4 entire unseen Native Maneuver Groups across all 6 roads (g06, g09, g16, g17 = 24 trials)
      * 6 benchmark Simulink trials: S512-B00 (P16), S512-01, S514-B00 (P17), S515-B00, S516-B00, S513-02
        (Note: S512-02 is placed in Val so ZERO 65 km/h step-slalom trial is in Train;
         S514-B00 is the ONLY triple-step 0.95->0.20->0.60 trial and is 100% in Test!)
  - Val Set (15 trials):
      * 2 entire Native Maneuver Groups (g05, g12 = 11 complete trials) + S512-02, S514-03, S515-02, S516-02
  - Train Set (90 trials):
      * Remaining 14 Native Maneuver Groups (78 trials) + remaining 12 Simulink trials
"""
import os
import glob
import numpy as np
import pandas as pd
import scipy.io as sio
import torch
from torch.utils.data import Dataset

from physics_core import DifferentiableE50TireModel, CausalPhysicsFrontend, E50VehicleParams


NATIVE_TEST_GROUPS = {"g06", "g09", "g16", "g17"}
NATIVE_VAL_GROUPS = {"g05", "g12"}

PILOT_TEST_KEYS = {"S512-B00", "S512-01", "S513-02", "S514-B00", "S515-B00", "S516-B00"}
PILOT_VAL_KEYS = {"S512-02", "S514-03", "S515-02", "S516-02"}
PILOT_EXCLUDE_KEYS = {"S514-02"}  # Documented incomplete spinout (-7.46 km/h)


def causal_downsample_1khz_to_100hz(arr: np.ndarray) -> np.ndarray:
    """
    Causal 10-sample backward boxcar anti-alias average from 1000 Hz (1 ms) to 100 Hz (10 ms).
    Sample k at t = 0.01*k averages raw samples [max(0, 10*k-9) .. 10*k] -> strictly causal!
    """
    n_raw = arr.shape[0]
    idx_100 = np.arange(0, n_raw, 10)
    out = np.empty((len(idx_100),) + arr.shape[1:], dtype=np.float64)
    out[0] = arr[0]
    for k in range(1, len(idx_100)):
        i_end = idx_100[k] + 1
        i_start = max(0, i_end - 10)
        out[k] = np.mean(arr[i_start:i_end], axis=0)
    return out


def load_all_e50_trials(dataset_root: str, frontend: CausalPhysicsFrontend) -> list:
    nat_dir = os.path.join(dataset_root, "zwr_e50_native_v2")
    pil_dir = os.path.join(dataset_root, "zwr_e50_pilot_v1")
    trials = []

    # 1. Load 113 complete native trials
    df_nat = pd.read_csv(os.path.join(nat_dir, "trials.csv"))
    for row in df_nat.itertuples():
        if str(row.case_status) != "complete":
            continue
        npz_path = os.path.join(nat_dir, f"{row.group}_{row.road}", "raw.npz")
        if not os.path.exists(npz_path):
            continue
        z = np.load(npz_path, allow_pickle=True)
        t_raw = z["t"].astype(np.float64)
        Y_raw = z["outputs"].astype(np.float64)
        ei = {str(x).upper(): i for i, x in enumerate(z["export_names"])}

        t_100 = t_raw[::10]
        Y_100 = causal_downsample_1khz_to_100hz(Y_raw)

        steer_sw = Y_100[:, ei["STEER_SW"]]
        avz = Y_100[:, ei["AVZ"]]
        ax = Y_100[:, ei["AX"]]
        ay = Y_100[:, ei["AY"]]
        avy = Y_100[:, [ei["AVY_L1"], ei["AVY_R1"], ei["AVY_L2"], ei["AVY_R2"]]]
        mydr = Y_100[:, [ei["MY_DR_L1"], ei["MY_DR_R1"], ei["MY_DR_L2"], ei["MY_DR_R2"]]]

        # Ground-truth targets (ONLY for loss & evaluation, NEVER fed to frontend!)
        vx_gt = Y_100[:, ei["VX"]] / 3.6
        beta_gt_rad = np.deg2rad(Y_100[:, ei["BETA"]]).astype(np.float32)
        mu_gt = Y_100[:, [ei["MUX_L1"], ei["MUX_R1"], ei["MUX_L2"], ei["MUX_R2"]]].astype(np.float32)
        fx_gt = Y_100[:, [ei["FX_L1"], ei["FX_R1"], ei["FX_L2"], ei["FX_R2"]]].astype(np.float32)

        feats = frontend.process_sequence(steer_sw, avz, ax, ay, avy, mydr)
        valid_mask = (vx_gt >= 3.0) & (t_100 >= 0.50)

        grp = str(row.group)
        split = "test" if grp in NATIVE_TEST_GROUPS else ("val" if grp in NATIVE_VAL_GROUPS else "train")
        trials.append({
            "trial_id": f"{grp}_{row.road}",
            "source": "native",
            "group": grp,
            "road": str(row.road),
            "split": split,
            "t": t_100.astype(np.float32),
            "vx_gt": vx_gt.astype(np.float32),
            "fx_gt": fx_gt,
            "beta_gt": beta_gt_rad,
            "mu_gt": mu_gt,
            "valid_mask": valid_mask,
            **feats,
        })

    # 2. Load 22 valid Simulink pilot trials
    df_pil = pd.read_csv(os.path.join(pil_dir, "trials.csv"))
    for row in df_pil.itertuples():
        rk = str(row.run_key)
        if rk in PILOT_EXCLUDE_KEYS:
            continue
        mat_path = os.path.join(pil_dir, str(row.path))
        if not os.path.exists(mat_path):
            mat_path = os.path.join(pil_dir, "raw", f"{rk}.mat")
        if not os.path.exists(mat_path):
            continue
        md = sio.loadmat(mat_path, simplify_cells=True)
        t_raw = md["t_y"].astype(np.float64).ravel()
        Y_raw = md["Y"].astype(np.float64)
        U_raw = md["U"].astype(np.float64)
        yi = {str(x).upper(): i for i, x in enumerate(md["channels"]["output"])}
        ui = {str(x).upper(): i for i, x in enumerate(md["channels"]["input"])}

        t_100 = t_raw[::10]
        Y_100 = causal_downsample_1khz_to_100hz(Y_raw)
        # For step-road ground truth mu, take instantaneous sample [::10] so step edges stay sharp!
        U_inst = U_raw[::10]

        steer_sw = Y_100[:, yi["STEER_SW"]]
        avz = Y_100[:, yi["AVZ"]]
        ax = Y_100[:, yi["AX"]]
        ay = Y_100[:, yi["AY"]]
        avy = Y_100[:, [yi["AVY_L1"], yi["AVY_R1"], yi["AVY_L2"], yi["AVY_R2"]]]
        mydr = Y_100[:, [yi["MY_DR_L1"], yi["MY_DR_R1"], yi["MY_DR_L2"], yi["MY_DR_R2"]]]

        vx_gt = Y_100[:, yi["VX"]] / 3.6
        beta_gt_rad = np.deg2rad(Y_100[:, yi["BETA"]]).astype(np.float32)
        mu_gt = U_inst[:, [ui["IMP_MUX_L1"], ui["IMP_MUX_R1"], ui["IMP_MUX_L2"], ui["IMP_MUX_R2"]]].astype(np.float32)
        fx_gt = Y_100[:, [yi["FX_L1"], yi["FX_R1"], yi["FX_L2"], yi["FX_R2"]]].astype(np.float32)

        feats = frontend.process_sequence(steer_sw, avz, ax, ay, avy, mydr)
        t_rel = t_100 - t_100[0]
        valid_mask = (vx_gt >= 3.0) & (t_rel >= 0.30)

        split = "test" if rk in PILOT_TEST_KEYS else ("val" if rk in PILOT_VAL_KEYS else "train")
        trials.append({
            "trial_id": rk,
            "source": "simulink",
            "group": str(row.family),
            "road": str(row.road_summary) if hasattr(row, "road_summary") else "simulink",
            "split": split,
            "t": t_100.astype(np.float32),
            "vx_gt": vx_gt.astype(np.float32),
            "fx_gt": fx_gt,
            "beta_gt": beta_gt_rad,
            "mu_gt": mu_gt,
            "valid_mask": valid_mask,
            **feats,
        })

    return trials


class SlidingWindowJointDataset(Dataset):
    """
    Causal sliding-window dataset of length W = 100 (1.0 s at 100 Hz).
    Returns window inputs [t - W + 1 .. t] and trailing K_seq = 12 target steps [t - K_seq + 1 .. t]
    so planar kinematics loss L_kin (d v_y / dt = a_y - v_x * r) can supervise temporal derivatives cleanly!
    """
    def __init__(self, trials: list, win_len: int = 100, sup_seq_len: int = 12, stride: int = 3):
        self.trials = trials
        self.win_len = win_len
        self.sup_seq_len = sup_seq_len
        self.index_pairs = []

        for tidx, tr in enumerate(trials):
            T = len(tr["t"])
            vmask = tr["valid_mask"]
            # Weight Simulink long multi-step trials slightly more tightly via stride=2 vs native stride
            st = max(1, stride // 2) if tr["source"] == "simulink" else stride
            for end_i in range(win_len - 1, T, st):
                if vmask[end_i] and vmask[end_i - sup_seq_len + 1]:
                    self.index_pairs.append((tidx, end_i))

    def __len__(self):
        return len(self.index_pairs)

    def __getitem__(self, idx):
        tidx, end_i = self.index_pairs[idx]
        tr = self.trials[tidx]
        s0 = end_i - self.win_len + 1
        e1 = end_i + 1
        ks0 = e1 - self.sup_seq_len

        return {
            "x_raw": torch.from_numpy(tr["x_raw"][s0:e1]),                 # (W, 13)
            "x_phys_mu": torch.from_numpy(tr["x_phys_mu"][s0:e1]),         # (W, 36)
            "x_phys_beta": torch.from_numpy(tr["x_phys_beta"][s0:e1]),     # (W, 10)
            "aux_seq": torch.from_numpy(tr["aux_phys"][ks0:e1]),           # (K, 29)
            "beta_seq": torch.from_numpy(tr["beta_gt"][ks0:e1]),           # (K,)
            "mu_seq": torch.from_numpy(tr["mu_gt"][ks0:e1]),               # (K, 4)
        }


if __name__ == "__main__":
    ds_root = "/mnt/sdb2/Workspace/zhangyu/dataset"
    tire = DifferentiableE50TireModel(
        os.path.join(ds_root, "zwr_e50_native_v2/tables/FX.csv"),
        os.path.join(ds_root, "zwr_e50_native_v2/tables/FY.csv"),
    )
    fe = CausalPhysicsFrontend(tire)
    all_tr = load_all_e50_trials(ds_root, fe)
    for sp in ["train", "val", "test"]:
        sub = [x for x in all_tr if x["split"] == sp]
        nat_n = sum(1 for x in sub if x["source"] == "native")
        sim_n = sum(1 for x in sub if x["source"] == "simulink")
        vx_err = np.mean([np.mean(np.abs(x["aux_phys"][:, 0] - x["vx_gt"])) for x in sub])
        fx_err = np.mean([np.mean(np.abs(x["aux_phys"][:, 9:13] - x["fx_gt"])) for x in sub])
        print(f"Split [{sp:5s}]: total={len(sub):2d} (native={nat_n:2d}, simulink={sim_n:2d}) | causal vx_hat MAE={vx_err:.3f} m/s | inverted Fx_hat MAE={fx_err:.1f} N")
    for tid in ["S512-B00", "S514-B00", "g17_left_high"]:
        tr = [x for x in all_tr if x["trial_id"] == tid][0]
        vx_e = np.mean(np.abs(tr["aux_phys"][:, 0] - tr["vx_gt"]))
        fx_e = np.mean(np.abs(tr["aux_phys"][:, 9:13] - tr["fx_gt"]))
        s_mu = tr["aux_phys"][:, 17:21]
        print(f"  [{tid:14s}] split={tr['split']} len={len(tr['t'])} vx_hat MAE={vx_e:.3f} m/s | Fx_hat MAE={fx_e:.1f} N | S_mu p10/p50/p95=({np.percentile(s_mu,10):.3f}, {np.percentile(s_mu,50):.3f}, {np.percentile(s_mu,95):.3f})")

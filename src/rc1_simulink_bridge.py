"""
Live Simulink -> Python PyTorch Callback Bridge for Research Content 1 (RC1)!
Called at 100 Hz (every 10 ms) directly inside Simulink during live CarSim 2024.1 (`vs_sf.mexw64`) execution.
Uses ONLY universal single-total-torque ('1_total': T_tot = sum of powertrain/brake wheel torque) + 8 chassis CAN channels!
Simultaneously runs & returns 16 channels in real time:
  [0..1]  : 0.25 s Fixed Short Window [beta_025, mu_front_025]
  [2..3]  : 2.00 s Fixed Long Window  [beta_200, mu_front_200]
  [4..5]  : Proposed Condition-Adaptive Window [beta_adap, mu_front_adap]
  [6..7]  : Live Selected Window Lengths [win_beta_s, win_mu_s]
  [8..9]  : Live Fault-Stream S0 (Uncleaned)   [beta_S0, mu_front_S0]
  [10..11]: Live Fault-Stream S1 (WholeReject) [beta_S1, mu_front_S1] (NaN when rejected!)
  [12..13]: Live Fault-Stream S2 (Proposed L0-L3 Graded Cleaning) [beta_S2, mu_front_S2]
  [14..15]: [S1_valid_flag, S2_clean_level_code]
"""
import os
import sys
import array
import numpy as np
import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from rc1_online_runner import OnlineRC1Estimator

_RC1_BRIDGE = None


class LiveRC1SimulinkBridge:
    def __init__(self, repo_root: str = None, torque_mode: str = "1_total"):
        if repo_root is None:
            repo_root = os.path.dirname(THIS_DIR)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.torque_mode = torque_mode

        w_dir = os.path.join(repo_root, "weights")
        t_dir = os.path.join(repo_root, "tables")
        ckpt = os.path.join(w_dir, "rc1_multiwindow_joint_est.pt")
        sels = os.path.join(w_dir, "rc1_window_selectors.pkl")
        fx_c = os.path.join(t_dir, "FX.csv")
        fy_c = os.path.join(t_dir, "FY.csv")

        # 1. Clean stream runner for Long vs Short vs Condition-Adaptive Window validation
        self.est_win = OnlineRC1Estimator(ckpt, sels, fx_c, fy_c, torque_mode=torque_mode, clean_mode="S2", device=device)
        # 2. Three parallel live fault-stream runners (S0 Uncleaned vs S1 Whole-Reject vs S2 Proposed L0-L3)
        self.est_s0 = OnlineRC1Estimator(ckpt, sels, fx_c, fy_c, torque_mode=torque_mode, clean_mode="S0", device=device)
        self.est_s1 = OnlineRC1Estimator(ckpt, sels, fx_c, fy_c, torque_mode=torque_mode, clean_mode="S1", device=device)
        self.est_s2 = OnlineRC1Estimator(ckpt, sels, fx_c, fy_c, torque_mode=torque_mode, clean_mode="S2", device=device)
        self.reset()

    def reset(self):
        self.est_win.reset()
        self.est_s0.reset()
        self.est_s1.reset()
        self.est_s2.reset()
        self.tick = 0
        self.frozen_val_fl = None
        return True

    def _inject_live_can_fault(self, obs8: np.ndarray) -> np.ndarray:
        """
        Deterministic, repeatable online CAN fault schedule at 100 Hz during live CarSim simulation:
          - t in [2.60, 2.62] s (ticks 260..261): Single-wheel speed transient EMI spike (+380 rpm on FL) -> L1
          - t in [5.20, 5.23] s (ticks 520..522): Communication packet dropout (NaN on FR) -> L1
          - t in [9.50, 10.40] s (ticks 950..1039): Wheel sensor counter freeze/stale (FL stuck at 45%) -> L2
          - t in [13.00, 13.80] s (ticks 1300..1379): Sustained wheel encoder offset (+320 rpm on RL) -> L2
        """
        dmg = obs8.copy()
        k = self.tick
        if 260 <= k <= 261:
            dmg[4] += 380.0
        elif 520 <= k <= 522:
            dmg[5] = float("nan")
        elif 950 <= k <= 1039:
            if k == 950 or self.frozen_val_fl is None:
                self.frozen_val_fl = dmg[4] * 0.45
            dmg[4] = self.frozen_val_fl
        elif 1300 <= k <= 1379:
            dmg[6] += 320.0
        return dmg

    def step_live(self, u12_seq) -> array.array:
        u = [float(x) for x in u12_seq]
        obs8 = np.array(u[:8], dtype=np.float64)
        trq4 = np.array(u[8:12], dtype=np.float64)

        # Convert CarSim output torque into universal single-total-torque (or configured topology)!
        if self.torque_mode == "1_total":
            trq_in = np.array([float(np.sum(trq4))], dtype=np.float64)
        elif self.torque_mode == "2_axle":
            trq_in = np.array([float(trq4[0] + trq4[1]), float(trq4[2] + trq4[3])], dtype=np.float64)
        else:
            trq_in = trq4

        rw = self.est_win.step(obs8, trq_in)

        obs8_dmg = self._inject_live_can_fault(obs8)
        r0 = self.est_s0.step(obs8_dmg, trq_in)
        r1 = self.est_s1.step(obs8_dmg, trq_in)
        r2 = self.est_s2.step(obs8_dmg, trq_in)
        self.tick += 1

        def _mf(d, key):
            vals = d[key]
            return 0.5 * (vals[0] + vals[1])

        s1_v = 1.0 if r1["valid_output"] else 0.0
        b_s1 = r1["beta_adap_deg"] if r1["valid_output"] else -999.0
        m_s1 = _mf(r1, "mu_adap") if r1["valid_output"] else -999.0

        return array.array("d", [
            rw["beta_025_deg"], _mf(rw, "mu_025"),
            rw["beta_200_deg"], _mf(rw, "mu_200"),
            rw["beta_adap_deg"], _mf(rw, "mu_adap"),
            rw["win_beta_s"], rw["win_mu_s"],
            r0["beta_adap_deg"], _mf(r0, "mu_adap"),
            b_s1, m_s1,
            r2["beta_adap_deg"], _mf(r2, "mu_adap"),
            s1_v, float(r2["clean_level"]),
        ])


def init_rc1_bridge(repo_root: str = None, torque_mode: str = "1_total") -> str:
    global _RC1_BRIDGE
    _RC1_BRIDGE = LiveRC1SimulinkBridge(repo_root=repo_root, torque_mode=torque_mode)
    return f"RC1 Simulink-Python Bridge Ready on {_RC1_BRIDGE.device} (torque_mode={torque_mode})"


def step_rc1_bridge(u12_seq) -> array.array:
    global _RC1_BRIDGE
    if _RC1_BRIDGE is None:
        _RC1_BRIDGE = LiveRC1SimulinkBridge()
    return _RC1_BRIDGE.step_live(u12_seq)

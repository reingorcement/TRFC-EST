"""
In-the-Loop Python PyTorch Bridge called live at 100 Hz (dt = 0.01 s) from Simulink during CarSim 2024.1 simulation!
Runs BOTH:
  - Physics-Guided Joint Estimator (`weights/physics_guided_full.pt`)
  - Pure Data-Driven Baseline (`weights/pure_data_baseline.pt`)
on local PyTorch (CUDA GPU if available) using ONLY the 12 onboard chassis CAN channels from CarSim S-Function:
  u12 = [Steer_SW_deg, AVz_degps, Ax_g, Ay_g, AVy_L1..R2_rpm (4), MY_DR_L1..R2_Nm (4)]
"""
import os
import sys
import array
import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from realtime_estimator import OnlineJointEstimator

_GLOBAL_BRIDGE = None


class SimulinkPyTorchBridge:
    def __init__(self, repo_root: str = None, device: str = None):
        if repo_root is None:
            repo_root = os.path.dirname(THIS_DIR)
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = device
        weights_dir = os.path.join(repo_root, "weights")
        tables_dir = os.path.join(repo_root, "tables")
        fx_csv = os.path.join(tables_dir, "FX.csv")
        fy_csv = os.path.join(tables_dir, "FY.csv")

        self.est_phys = OnlineJointEstimator(
            os.path.join(weights_dir, "physics_guided_full.pt"), fx_csv, fy_csv, device=device
        )
        self.est_base = OnlineJointEstimator(
            os.path.join(weights_dir, "pure_data_baseline.pt"), fx_csv, fy_csv, device=device
        )
        self.step_count = 0

    def reset(self):
        self.est_phys.reset()
        self.est_base.reset()
        self.step_count = 0
        return True

    def step_both(self, u12_seq) -> array.array:
        """
        Execute one 100 Hz (10 ms) online estimation step in Python PyTorch.
        u12_seq: 12-element iterable [Steer_SW, AVz, Ax, Ay, AVy_FL..RR, MY_DR_FL..RR]
        Returns 10-element double array('d'):
          [beta_phys_deg, mu_phys_fl, mu_phys_fr, mu_phys_rl, mu_phys_rr,
           beta_base_deg, mu_base_fl, mu_base_fr, mu_base_rl, mu_base_rr]
        """
        u = [float(x) for x in u12_seq]
        sw, avz, ax, ay = u[0], u[1], u[2], u[3]
        avy = u[4:8]
        mydr = u[8:12]

        rp = self.est_phys.step(sw, avz, ax, ay, avy, mydr)
        rb = self.est_base.step(sw, avz, ax, ay, avy, mydr)
        self.step_count += 1

        mp = rp["mu_4wheel"]
        mb = rb["mu_4wheel"]
        return array.array("d", [
            rp["beta_deg"], mp[0], mp[1], mp[2], mp[3],
            rb["beta_deg"], mb[0], mb[1], mb[2], mb[3],
        ])


def init_bridge(repo_root: str = None) -> str:
    global _GLOBAL_BRIDGE
    if _GLOBAL_BRIDGE is None:
        _GLOBAL_BRIDGE = SimulinkPyTorchBridge(repo_root=repo_root)
    else:
        _GLOBAL_BRIDGE.reset()
    return f"Python PyTorch Bridge Ready on {_GLOBAL_BRIDGE.device} (torch {torch.__version__})"


def reset_bridge() -> int:
    global _GLOBAL_BRIDGE
    if _GLOBAL_BRIDGE is not None:
        _GLOBAL_BRIDGE.reset()
    return 1


def step_bridge(u12_seq) -> array.array:
    global _GLOBAL_BRIDGE
    if _GLOBAL_BRIDGE is None:
        _GLOBAL_BRIDGE = SimulinkPyTorchBridge()
    return _GLOBAL_BRIDGE.step_both(u12_seq)


def get_step_count() -> int:
    global _GLOBAL_BRIDGE
    return 0 if _GLOBAL_BRIDGE is None else int(_GLOBAL_BRIDGE.step_count)

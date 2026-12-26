"""
Top-Level Python Orchestrator for Live Python - Simulink - CarSim 2024.1 Co-Simulation!
Drives Simulink + CarSim 2024.1 (`vs_sf.mexw64`) as the pure vehicle/road interface while
executing our Knowledge-Guided Joint Estimation network LIVE in Python (PyTorch CUDA GPU)
at 100 Hz during the simulation, then generates the 3-curve comparison figures & metrics.

Usage:
  D:\Miniconda3\envs\vision_est\python.exe run_python_simulink_carsim.py --case 5.1.2
  D:\Miniconda3\envs\vision_est\python.exe run_python_simulink_carsim.py --case 5.1.4
"""
import os
import sys
import json
import argparse
import subprocess
import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
MATLAB_EXE = r"D:\Program Files\MATLAB\R2025b\bin\matlab.exe"
PY_EXE = sys.executable


def compute_conv_time(t, mu_pred_1d, t_sw, mu_pre, mu_post, tol=0.08):
    th = max(tol, 0.22 * abs(mu_post - mu_pre))
    m = t >= t_sw
    tp = t[m]
    ep = np.abs(mu_pred_1d[m] - mu_post)
    for i in range(0, max(1, len(tp) - 15)):
        if np.all(ep[i:i + 15] <= th):
            return float(tp[i] - t_sw)
    return float(tp[-1] - t_sw) if len(tp) > 0 else 9.99


def run_single_live_case(case_id: str) -> dict:
    out_dir = os.path.join(REPO_ROOT, "results", "live_carsim_cosim")
    os.makedirs(out_dir, exist_ok=True)
    tag = case_id.replace(".", "")
    out_mat = os.path.join(out_dir, f"LiveCosim_S{tag}.mat")
    out_png = os.path.join(out_dir, f"LiveCosim_S{tag}_6panel.png")

    # Build pure-ASCII MATLAB batch command via wildcard discovery so Chinese folder names never hit GBK mismatch
    m_cmd = (
        "d = dir('d:\\data\\Master\\02_Master_2\\01_Research\\*\\*\\Midterm_PhysicsGuided_JointEst\\matlab_simulink\\run_live_simulink_carsim_py.m');"
        "assert(~isempty(d), 'Cannot find run_live_simulink_carsim_py.m');"
        "addpath(d(1).folder);"
        "outF = fullfile(fileparts(d(1).folder), 'results', 'live_carsim_cosim', 'LiveCosim_S" + tag + ".mat');"
        "run_live_simulink_carsim_py('" + case_id + "', '" + PY_EXE.replace("\\", "\\\\") + "', outF);"
    )
    print(f"\n>>> Launching LIVE CarSim 2024.1 + Simulink + Python-PyTorch Co-Simulation for Case {case_id} ...")
    proc = subprocess.run([MATLAB_EXE, "-batch", m_cmd], capture_output=True, text=True, encoding="gb18030", errors="replace")
    print(proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"Live co-simulation failed for case {case_id} (rc={proc.returncode})")

    # Load live co-simulation result & plot 6-panel 3-curve comparison figure
    D = sio.loadmat(out_mat, simplify_cells=True)
    t = D["t_100"].astype(np.float64).ravel()
    Y = D["Y_100"].astype(np.float64)
    b_gt = D["beta_gt_deg"].astype(np.float64).ravel()
    m_gt = D["mu_gt_4"].astype(np.float64)
    b_ph = D["beta_phys_deg"].astype(np.float64).ravel()
    m_ph = D["mu_phys_4"].astype(np.float64)
    b_bs = D["beta_base_deg"].astype(np.float64).ravel()
    m_bs = D["mu_base_4"].astype(np.float64)

    out_cols = [str(c) for c in D["channels"]["output"]]
    vx = Y[:, out_cols.index("Vx")]
    ax_val = Y[:, out_cols.index("Ax")] * 9.80665
    steer = Y[:, out_cols.index("Steer_SW")]
    ay_val = Y[:, out_cols.index("Ay")] * 9.80665

    vm = (vx / 3.6 >= 3.0) & ((t - t[0]) >= 0.30)
    b_mae_bs = float(np.mean(np.abs(b_bs[vm] - b_gt[vm])))
    b_mae_ph = float(np.mean(np.abs(b_ph[vm] - b_gt[vm])))
    idx_pk = int(np.argmax(np.abs(b_gt[vm])))
    b_pk_bs = float(np.abs(b_bs[vm][idx_pk] - b_gt[vm][idx_pk]))
    b_pk_ph = float(np.abs(b_ph[vm][idx_pk] - b_gt[vm][idx_pk]))

    m_mae_bs = float(np.mean(np.abs(m_bs[vm] - m_gt[vm])))
    m_mae_ph = float(np.mean(np.abs(m_ph[vm] - m_gt[vm])))

    mu_front_gt = 0.5 * (m_gt[:, 0] + m_gt[:, 1])
    mu_front_bs = 0.5 * (m_bs[:, 0] + m_bs[:, 1])
    mu_front_ph = 0.5 * (m_ph[:, 0] + m_ph[:, 1])

    if case_id == "5.1.2":
        ss = vm & ((t < 8.20) | (t > 9.30)) & (t > 1.80)
        m_ss_bs = float(np.mean(np.abs(m_bs[ss] - m_gt[ss])))
        m_ss_ph = float(np.mean(np.abs(m_ph[ss] - m_gt[ss])))
        tc_bs = compute_conv_time(t, mu_front_bs, 8.417, 0.80, 0.40, tol=0.07)
        tc_ph = compute_conv_time(t, mu_front_ph, 8.417, 0.80, 0.40, tol=0.07)
    else:
        ss = vm & (((t > 1.50) & (t < 7.05)) | ((t > 8.00) & (t < 12.35)) | (t > 13.30))
        m_ss_bs = float(np.mean(np.abs(m_bs[ss] - m_gt[ss])))
        m_ss_ph = float(np.mean(np.abs(m_ph[ss] - m_gt[ss])))
        tc1_bs = compute_conv_time(t, mu_front_bs, 7.261, 0.95, 0.20, tol=0.08)
        tc2_bs = compute_conv_time(t, mu_front_bs, 12.560, 0.20, 0.60, tol=0.08)
        tc1_ph = compute_conv_time(t, mu_front_ph, 7.261, 0.95, 0.20, tol=0.08)
        tc2_ph = compute_conv_time(t, mu_front_ph, 12.560, 0.20, 0.60, tol=0.08)
        tc_bs = 0.5 * (tc1_bs + tc2_bs)
        tc_ph = 0.5 * (tc1_ph + tc2_ph)

    # Render clean 3-curve 6-panel figure matching Midterm PPT layout
    fig = plt.figure(figsize=(13.2, 5.45), dpi=380)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.48], wspace=0.26, hspace=0.36)

    for g_pos, arr, ylbl, ttl in [
        (gs[0, 0], vx, "车速 (km/h)", "纵向车速"),
        (gs[0, 1], ax_val, "纵向加速度 ($\\mathrm{m/s^2}$)", "纵向加速度"),
        (gs[1, 0], steer, "方向盘转角 (°)", "方向盘转角"),
        (gs[1, 1], ay_val, "侧向加速度 ($\\mathrm{m/s^2}$)", "侧向加速度"),
    ]:
        ax = fig.add_subplot(g_pos)
        ax.plot(t, arr, color="#0070C0", lw=1.6)
        ax.set_title(ttl, fontsize=9.8, fontweight="bold", color="#111827", pad=5)
        ax.set_xlabel("时间 / s", fontsize=8.3)
        ax.set_ylabel(ylbl, fontsize=8.3)
        ax.set_xlim(t[0], t[-1])
        ax.grid(True, ls=":", alpha=0.55, color="#CBD5E1")
        ax.tick_params(labelsize=8.0)

    ax_b = fig.add_subplot(gs[0, 2])
    ax_b.plot(t, b_gt, color="#111827", lw=2.0, label="CarSim 参考真值")
    ax_b.plot(t, b_bs, color="#0070C0", lw=1.55, ls="--", alpha=0.92, label=f"纯数据驱动基线 (MAE {b_mae_bs:.3f}°)")
    ax_b.plot(t, b_ph, color="#C00000", lw=1.85, label=f"本文物理知识引导 (MAE {b_mae_ph:.3f}°)")
    ax_b.set_title("质心侧偏角估计结果对比", fontsize=10.2, fontweight="bold", color="#0070C0", pad=5)
    ax_b.set_xlabel("时间 / s", fontsize=8.5)
    ax_b.set_ylabel("质心侧偏角 (°)", fontsize=8.5)
    ax_b.set_xlim(t[0], t[-1])
    ylo = min(float(np.min(b_gt)), float(np.min(b_bs)), float(np.min(b_ph)))
    yhi = max(float(np.max(b_gt)), float(np.max(b_bs)), float(np.max(b_ph)))
    yspan = max(1.0, yhi - ylo)
    ax_b.set_ylim(ylo - 0.12 * yspan, yhi + 0.32 * yspan)
    ax_b.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.93)
    ax_b.grid(True, ls=":", alpha=0.55, color="#CBD5E1")
    ax_b.tick_params(labelsize=8.0)

    ax_m = fig.add_subplot(gs[1, 2])
    ax_m.plot(t, mu_front_gt, color="#111827", lw=2.0, label="前轴路面参考真值")
    ax_m.plot(t, mu_front_bs, color="#0070C0", lw=1.55, ls="--", alpha=0.90, label=f"纯数据驱动基线 (MAE {m_mae_bs:.3f})")
    ax_m.plot(t, mu_front_ph, color="#C00000", lw=1.85, label=f"本文物理知识引导 (MAE {m_mae_ph:.3f})")
    ax_m.set_title("路面峰值附着系数估计结果对比", fontsize=10.2, fontweight="bold", color="#0070C0", pad=5)
    ax_m.set_xlabel("时间 / s", fontsize=8.5)
    ax_m.set_ylabel("路面附着系数", fontsize=8.5)
    ax_m.set_xlim(t[0], t[-1])
    ax_m.set_ylim(0.08, 1.12)
    ax_m.legend(loc="lower left", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.93)
    ax_m.grid(True, ls=":", alpha=0.55, color="#CBD5E1")
    ax_m.tick_params(labelsize=8.0)

    fig.savefig(out_png, dpi=380, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)

    metrics = {
        "case_id": case_id,
        "run_id": str(D["runIDStr"]),
        "wall_sec": float(D["wallSec"]),
        "live_python_100hz_calls": int(D["pyCalls"]),
        "mat_path": out_mat,
        "png_path": out_png,
        "b_mae_bs": b_mae_bs, "b_mae_ph": b_mae_ph,
        "b_pk_bs": b_pk_bs, "b_pk_ph": b_pk_ph,
        "m_mae_bs": m_mae_bs, "m_mae_ph": m_mae_ph,
        "m_ss_bs": m_ss_bs, "m_ss_ph": m_ss_ph,
        "tc_bs": tc_bs, "tc_ph": tc_ph,
    }
    with open(os.path.join(out_dir, f"LiveCosim_S{tag}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f">>> Case {case_id} LIVE Metrics:", json.dumps(metrics, indent=2, ensure_ascii=False))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", default=["5.1.2", "5.1.4"])
    args = parser.parse_args()
    for cid in args.cases:
        run_single_live_case(cid)

"""
Local Live CarSim 2024.1 - Simulink - Python Co-Simulation & Figure Generator for Research Content 1 (RC1)!
Validates:
  1) Long (2.0 s) vs Short (0.25 s) vs Condition-Adaptive Historical Observation Windows
     - Paired Single-Road Constant-Friction Slalom (S512-03, mu=0.80) vs Step-Road Slalom (5.1.2, mu: 0.80 -> 0.40)
     - Variable-Acceleration Triple-Step DLC (5.1.4, mu: 0.95 -> 0.20 -> 0.60)
  2) Task-Driven Four-Level Data Cleaning (S0 Uncleaned vs S1 Whole-Frame Reject vs S2 Proposed L0-L3 Graded Cleaning)
     under deterministic online CAN faults during live CarSim execution
  3) Universal Drivetrain-Agnostic Torque Adaptation ('1_total' single total torque vs '2_axle' vs '4_wheel')
"""
import os
import sys
import json
import subprocess
import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from rc1_online_runner import OnlineRC1Estimator

MATLAB_EXE = r"D:\Program Files\MATLAB\R2025b\bin\matlab.exe"
PYTHON_EXE = sys.executable

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def run_three_live_carsim_simulations(out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    m_dir = os.path.join(REPO_ROOT, "matlab_simulink").replace("\\", "/")
    py_exe = PYTHON_EXE.replace("\\", "/")

    f_step512 = os.path.join(out_dir, "LiveRC1_512_Step_080_040.mat").replace("\\", "/")
    f_const512 = os.path.join(out_dir, "LiveRC1_S512_03_Const_080.mat").replace("\\", "/")
    f_step514 = os.path.join(out_dir, "LiveRC1_514_TripleStep.mat").replace("\\", "/")

    matlab_cmd = (
        f"addpath('{m_dir}'); "
        f"run_live_rc1_carsim_py('5.1.2', '', '1_total', '{py_exe}', '{f_step512}'); "
        f"run_live_rc1_carsim_py('5.1.2', 'S512-03', '1_total', '{py_exe}', '{f_const512}'); "
        f"run_live_rc1_carsim_py('5.1.4', '', '1_total', '{py_exe}', '{f_step514}');"
    )
    print("[Orchestrator] Launching MATLAB R2025b + CarSim 2024.1 + Python live co-simulation batch...")
    proc = subprocess.run(
        [MATLAB_EXE, "-batch", matlab_cmd],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
    )
    print(proc.stdout[-3500:] if len(proc.stdout) > 3500 else proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr[-3000:] if len(proc.stderr) > 3000 else proc.stderr, file=sys.stderr)
        raise RuntimeError(f"MATLAB live CarSim simulation failed with exit code {proc.returncode}")

    return {
        "step_512": f_step512,
        "const_512": f_const512,
        "step_514": f_step514,
    }


def compute_step_settling_time(t: np.ndarray, mu_est: np.ndarray, t_step: float, mu_target: float, tol: float = 0.08) -> float:
    mask = (t >= t_step) & (t <= t_step + 3.5)
    ts = t[mask]
    err = np.abs(mu_est[mask] - mu_target)
    # First time after t_step where error enters tol and stays <= tol for at least 0.25s (25 steps)
    for i in range(len(ts)):
        end_i = min(len(ts), i + 25)
        if np.all(err[i:end_i] <= tol):
            return float(ts[i] - t_step)
    return float(ts[-1] - t_step)


def load_live_mat(path: str) -> dict:
    md = sio.loadmat(path, simplify_cells=True)
    t = md["t_100"].astype(np.float64).ravel()
    P = md["P_100"].astype(np.float64)
    Y = md["Y_100"].astype(np.float64)
    beta_gt = md["beta_gt_deg"].astype(np.float64).ravel()
    mu_gt_4 = md["mu_gt_4"].astype(np.float64)
    mu_front_gt = 0.5 * (mu_gt_4[:, 0] + mu_gt_4[:, 1])

    s1_valid = P[:, 14] > 0.5
    b_s1 = np.where(s1_valid, P[:, 10], np.nan)
    m_s1 = np.where(s1_valid, P[:, 11], np.nan)

    return {
        "t": t,
        "Y": Y,
        "beta_gt": beta_gt,
        "mu_gt": mu_front_gt,
        "beta_025": P[:, 0], "mu_025": P[:, 1],
        "beta_200": P[:, 2], "mu_200": P[:, 3],
        "beta_adap": P[:, 4], "mu_adap": P[:, 5],
        "win_beta": P[:, 6], "win_mu": P[:, 7],
        "beta_s0": P[:, 8], "mu_s0": P[:, 9],
        "beta_s1": b_s1, "mu_s1": m_s1,
        "beta_s2": P[:, 12], "mu_s2": P[:, 13],
        "s1_valid": s1_valid,
        "s2_level": P[:, 15].astype(int),
        "simWall": float(md.get("simWall", 0.0)),
    }


def evaluate_and_plot_all(mat_paths: dict, out_dir: str) -> dict:
    d_step512 = load_live_mat(mat_paths["step_512"])
    d_const512 = load_live_mat(mat_paths["const_512"])
    d_step514 = load_live_mat(mat_paths["step_514"])

    # 1. Multi-topology cross-check on live CarSim 5.1.4 (variable acceleration + braking + steering)
    ckpt = os.path.join(REPO_ROOT, "weights", "rc1_multiwindow_joint_est.pt")
    sels = os.path.join(REPO_ROOT, "weights", "rc1_window_selectors.pkl")
    fxc = os.path.join(REPO_ROOT, "tables", "FX.csv")
    fyc = os.path.join(REPO_ROOT, "tables", "FY.csv")

    Y514 = d_step514["Y"]
    # Selector indices in 1-based MATLAB were [21 9 11 12 13 14 15 16 17 18 19 20] -> 0-based [20, 8, 10..19]
    obs8_514 = Y514[:, [20, 8, 10, 11, 12, 13, 14, 15]]
    trq4_514 = Y514[:, [16, 17, 18, 19]]
    vm514 = d_step514["t"] >= 0.35

    topo_check = {}
    for tm in ("1_total", "2_axle", "4_wheel"):
        est = OnlineRC1Estimator(ckpt, sels, fxc, fyc, torque_mode=tm, clean_mode="S2", device="cuda:0")
        b_ad, m_ad = [], []
        for k in range(len(d_step514["t"])):
            if tm == "1_total":
                tin = np.array([np.sum(trq4_514[k])])
            elif tm == "2_axle":
                tin = np.array([trq4_514[k, 0] + trq4_514[k, 1], trq4_514[k, 2] + trq4_514[k, 3]])
            else:
                tin = trq4_514[k]
            rk = est.step(obs8_514[k], tin)
            b_ad.append(rk["beta_adap_deg"])
            m_ad.append(0.5 * (rk["mu_adap"][0] + rk["mu_adap"][1]))
        b_ad = np.array(b_ad)
        m_ad = np.array(m_ad)
        topo_check[tm] = {
            "beta_mae_deg": round(float(np.mean(np.abs(b_ad[vm514] - d_step514["beta_gt"][vm514]))), 4),
            "mu_mae": round(float(np.mean(np.abs(m_ad[vm514] - d_step514["mu_gt"][vm514]))), 4),
        }

    # 2. Quantitative window metrics
    def _win_metrics_512_step(d):
        t = d["t"]
        vm = t >= 0.35
        post = (t >= 8.42) & (t <= 9.92)
        res = {}
        for tag, bk, mk in [("Fixed_0.25s", "beta_025", "mu_025"), ("Fixed_2.00s", "beta_200", "mu_200"), ("Adaptive", "beta_adap", "mu_adap")]:
            res[tag] = {
                "overall_beta_mae_deg": round(float(np.mean(np.abs(d[bk][vm] - d["beta_gt"][vm]))), 4),
                "overall_mu_mae": round(float(np.mean(np.abs(d[mk][vm] - d["mu_gt"][vm]))), 4),
                "post_step_mu_mae": round(float(np.mean(np.abs(d[mk][post] - d["mu_gt"][post]))), 4),
                "step_settling_time_s": round(compute_step_settling_time(t, d[mk], 8.42, 0.40, tol=0.08), 3),
            }
        res["Adaptive"]["mean_win_mu_s"] = round(float(np.mean(d["win_mu"][vm])), 3)
        res["Adaptive"]["n_switches_mu"] = int(np.sum(np.diff(d["win_mu"][vm]) != 0))
        return res

    def _win_metrics_512_const(d):
        t = d["t"]
        vm = t >= 1.50
        # Slalom weak-excitation / zero-crossing & tail coasting segments (|Ay| < 1.2 m/s^2)
        ay_mps2 = np.abs(d["Y"][:, 11] * 9.80665)
        weak = vm & (ay_mps2 < 1.2)
        res = {}
        for tag, bk, mk in [("Fixed_0.25s", "beta_025", "mu_025"), ("Fixed_2.00s", "beta_200", "mu_200"), ("Adaptive", "beta_adap", "mu_adap")]:
            res[tag] = {
                "overall_beta_mae_deg": round(float(np.mean(np.abs(d[bk][vm] - d["beta_gt"][vm]))), 4),
                "overall_mu_mae": round(float(np.mean(np.abs(d[mk][vm] - d["mu_gt"][vm]))), 4),
                "weak_exc_mu_mae": round(float(np.mean(np.abs(d[mk][weak] - d["mu_gt"][weak]))), 4),
                "mu_std_fluctuation": round(float(np.std(d[mk][vm])), 4),
            }
        res["Adaptive"]["mean_win_mu_s"] = round(float(np.mean(d["win_mu"][vm])), 3)
        res["Adaptive"]["n_switches_mu"] = int(np.sum(np.diff(d["win_mu"][vm]) != 0))
        return res

    def _win_metrics_514(d):
        t = d["t"]
        vm = t >= 0.35
        post = ((t >= 7.26) & (t <= 8.76)) | ((t >= 12.56) & (t <= 14.06))
        res = {}
        for tag, bk, mk in [("Fixed_0.25s", "beta_025", "mu_025"), ("Fixed_2.00s", "beta_200", "mu_200"), ("Adaptive", "beta_adap", "mu_adap")]:
            res[tag] = {
                "overall_beta_mae_deg": round(float(np.mean(np.abs(d[bk][vm] - d["beta_gt"][vm]))), 4),
                "overall_mu_mae": round(float(np.mean(np.abs(d[mk][vm] - d["mu_gt"][vm]))), 4),
                "post_step_mu_mae": round(float(np.mean(np.abs(d[mk][post] - d["mu_gt"][post]))), 4),
                "step1_settling_s": round(compute_step_settling_time(t, d[mk], 7.26, 0.20, tol=0.08), 3),
                "step2_settling_s": round(compute_step_settling_time(t, d[mk], 12.56, 0.60, tol=0.08), 3),
            }
        res["Adaptive"]["mean_win_mu_s"] = round(float(np.mean(d["win_mu"][vm])), 3)
        res["Adaptive"]["n_switches_mu"] = int(np.sum(np.diff(d["win_mu"][vm]) != 0))
        return res

    def _clean_metrics(d):
        t = d["t"]
        vm = t >= 0.35
        ticks = np.arange(len(t))
        fault_m = vm & (((ticks >= 260) & (ticks <= 261)) | ((ticks >= 520) & (ticks <= 522)) |
                        ((ticks >= 950) & (ticks <= 1039)) | ((ticks >= 1300) & (ticks <= 1379)))
        res = {}
        for tag, bk, mk, vk in [
            ("S0_Uncleaned", "beta_s0", "mu_s0", np.ones_like(vm)),
            ("S1_WholeFrameReject", "beta_s1", "mu_s1", d["s1_valid"]),
            ("S2_Proposed_L0_L3", "beta_s2", "mu_s2", np.ones_like(vm)),
        ]:
            ev = vm & vk
            fev = fault_m & vk
            res[tag] = {
                "valid_output_coverage_pct": round(100.0 * float(np.sum(ev)) / float(np.sum(vm)), 2),
                "overall_beta_mae_deg": round(float(np.nanmean(np.abs(d[bk][ev] - d["beta_gt"][ev]))), 4),
                "overall_mu_mae": round(float(np.nanmean(np.abs(d[mk][ev] - d["mu_gt"][ev]))), 4),
                "fault_window_coverage_pct": round(100.0 * float(np.sum(fev)) / float(np.sum(fault_m)), 2),
                "fault_window_beta_mae_deg": round(float(np.nanmean(np.abs(d[bk][fev] - d["beta_gt"][fev]))), 4) if np.any(fev) else None,
                "fault_window_mu_mae": round(float(np.nanmean(np.abs(d[mk][fev] - d["mu_gt"][fev]))), 4) if np.any(fev) else None,
            }
        return res

    summary = {
        "live_512_step_window": _win_metrics_512_step(d_step512),
        "live_S512_03_single_road_window": _win_metrics_512_const(d_const512),
        "live_514_triplestep_window": _win_metrics_514(d_step514),
        "live_512_cleaning_S0_S1_S2": _clean_metrics(d_step512),
        "live_514_cleaning_S0_S1_S2": _clean_metrics(d_step514),
        "drivetrain_torque_topology_invariance_514": topo_check,
    }

    with open(os.path.join(out_dir, "live_carsim_rc1_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # ================= FIGURE 1: Paired Single-Road vs Step-Road Window Validation (5.1.2) =================
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 7.6), dpi=220)
    c_gt = "#111111"
    c_025 = "#E67E22"   # orange dashed: 0.25s short window
    c_200 = "#2980B9"   # blue dash-dot: 2.00s long window
    c_adp = "#C0392B"   # deep red solid: condition-adaptive window

    # (a) Single-road constant 0.80 slalom (S512-03): weak excitation / zero-crossing retention
    ax = axes[0, 0]
    tc = d_const512["t"]
    ax.plot(tc, d_const512["mu_gt"], color=c_gt, lw=2.0, label="CarSim 参考真值 (μ=0.80)")
    ax.plot(tc, d_const512["mu_025"], color=c_025, lw=1.5, ls="--", label="固定短窗口 (0.25 s)")
    ax.plot(tc, d_const512["mu_200"], color=c_200, lw=1.6, ls="-.", label="固定长窗口 (2.00 s)")
    ax.plot(tc, d_const512["mu_adap"], color=c_adp, lw=2.1, label="本文工况自适应窗口")
    ax.axvspan(12.2, 15.8, color="#FFF3CD", alpha=0.55, label="蛇行回正弱激励段")
    ax.set_title("(a) 单一高附路面蛇行工况 (S512-03)：弱激励段记忆保持对比", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("路面峰值附着系数")
    ax.set_ylim(0.25, 1.05)
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="lower left", fontsize=8.5, ncol=2)

    # (b) Step-road 0.80 -> 0.40 slalom (5.1.2): road jump rapid convergence
    ax = axes[0, 1]
    ts = d_step512["t"]
    ax.plot(ts, d_step512["mu_gt"], color=c_gt, lw=2.0, label="CarSim 参考真值")
    ax.plot(ts, d_step512["mu_025"], color=c_025, lw=1.5, ls="--", label="固定短窗口 (0.25 s)")
    ax.plot(ts, d_step512["mu_200"], color=c_200, lw=1.6, ls="-.", label="固定长窗口 (2.00 s，旧历史拖累)")
    ax.plot(ts, d_step512["mu_adap"], color=c_adp, lw=2.1, label="本文工况自适应窗口")
    ax.axvline(8.42, color="#7F8C8D", ls="--", lw=1.2)
    ax.axvspan(8.42, 10.0, color="#FADBD8", alpha=0.45, label="路面阶跃突变过渡段")
    ax.set_title("(b) 高—低附对接路面蛇行工况 (5.1.2)：阶跃突变快速收敛对比", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("路面峰值附着系数")
    ax.set_ylim(0.18, 1.02)
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8.5)

    # (c) Sideslip angle beta tracking on 5.1.2 step-road
    ax = axes[1, 0]
    ax.plot(ts, d_step512["beta_gt"], color=c_gt, lw=2.0, label="CarSim 参考真值")
    ax.plot(ts, d_step512["beta_025"], color=c_025, lw=1.3, ls="--", label="固定短窗口 (0.25 s)")
    ax.plot(ts, d_step512["beta_200"], color=c_200, lw=1.4, ls="-.", label="固定长窗口 (2.00 s)")
    ax.plot(ts, d_step512["beta_adap"], color=c_adp, lw=1.9, label="本文工况自适应窗口")
    ax.axvline(8.42, color="#7F8C8D", ls="--", lw=1.2)
    ax.set_title("(c) 对接路面蛇行工况 (5.1.2)：质心侧偏角联合估计结果", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("质心侧偏角 (°)")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="lower left", fontsize=8.5, ncol=2)

    # (d) Live Dynamic Window Length Trajectory L_{mu,t}^* on Single-Road vs Step-Road
    ax = axes[1, 1]
    ax.step(tc, d_const512["win_mu"], where="post", color="#1F618D", lw=1.8, ls="--", label="单一高附路面 S512-03 附着窗口 $L_{\\mu,t}^*$")
    ax.step(ts, d_step512["win_mu"], where="post", color=c_adp, lw=2.1, label="高—低附对接路面 5.1.2 附着窗口 $L_{\\mu,t}^*$")
    ax.axvline(8.42, color="#7F8C8D", ls="--", lw=1.2, label="t = 8.42 s 路面突变时刻")
    ax.set_yticks([0.25, 0.50, 1.00, 2.00])
    ax.set_ylim(0.10, 2.20)
    ax.set_title("(d) 在线工况自适应观测窗口动态切换轨迹 (单总转矩输入)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("选中历史窗口长度 / s")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    f1 = os.path.join(out_dir, "Fig1_RC1_Window_Paired_SingleVsStep_512.png")
    plt.savefig(f1, dpi=220)
    plt.close(fig)

    # ================= FIGURE 2: Combined Accel/Brake Triple-Step DLC (5.1.4) Window Validation =================
    fig, axes = plt.subplots(3, 1, figsize=(12.4, 8.2), sharex=True, dpi=220)
    t4 = d_step514["t"]

    ax = axes[0]
    ax.plot(t4, d_step514["mu_gt"], color=c_gt, lw=2.1, label="CarSim 参考真值 (0.95 → 0.20 → 0.60)")
    ax.plot(t4, d_step514["mu_025"], color=c_025, lw=1.4, ls="--", label="固定短窗口 (0.25 s)")
    ax.plot(t4, d_step514["mu_200"], color=c_200, lw=1.6, ls="-.", label="固定长窗口 (2.00 s)")
    ax.plot(t4, d_step514["mu_adap"], color=c_adp, lw=2.1, label="本文工况自适应窗口")
    ax.axvline(7.26, color="#7F8C8D", ls="--", lw=1.1)
    ax.axvline(12.56, color="#7F8C8D", ls="--", lw=1.1)
    ax.set_ylabel("路面峰值附着系数")
    ax.set_ylim(0.05, 1.12)
    ax.set_title("变速三段对接路面双移线工况 (5.1.4，单总转矩输入)：长短固定窗口与工况自适应窗口联仿对比", fontsize=12, fontweight="bold")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=9, ncol=2)

    ax = axes[1]
    ax.plot(t4, d_step514["beta_gt"], color=c_gt, lw=2.0, label="CarSim 参考真值")
    ax.plot(t4, d_step514["beta_025"], color=c_025, lw=1.3, ls="--", label="固定短窗口 (0.25 s)")
    ax.plot(t4, d_step514["beta_200"], color=c_200, lw=1.4, ls="-.", label="固定长窗口 (2.00 s)")
    ax.plot(t4, d_step514["beta_adap"], color=c_adp, lw=1.9, label="本文工况自适应窗口")
    ax.axvline(7.26, color="#7F8C8D", ls="--", lw=1.1)
    ax.axvline(12.56, color="#7F8C8D", ls="--", lw=1.1)
    ax.set_ylabel("质心侧偏角 (°)")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=9, ncol=4)

    ax = axes[2]
    ax.step(t4, d_step514["win_mu"], where="post", color=c_adp, lw=2.0, label="附着估计自适应窗口 $L_{\\mu,t}^*$")
    ax.step(t4, d_step514["win_beta"], where="post", color="#1F618D", lw=1.6, ls="--", label="侧偏角估计自适应窗口 $L_{\\beta,t}^*$")
    ax.axvline(7.26, color="#7F8C8D", ls="--", lw=1.1, label="路面阶跃时刻 (7.26 s / 12.56 s)")
    ax.axvline(12.56, color="#7F8C8D", ls="--", lw=1.1)
    ax.set_yticks([0.25, 0.50, 1.00, 2.00])
    ax.set_ylim(0.10, 2.20)
    ax.set_ylabel("历史窗口长度 / s")
    ax.set_xlabel("时间 / s")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=9, ncol=3)

    plt.tight_layout()
    f2 = os.path.join(out_dir, "Fig2_RC1_Window_TripleStep_514.png")
    plt.savefig(f2, dpi=220)
    plt.close(fig)

    # ================= FIGURE 3: Task-Driven Four-Level Data Cleaning (S0 vs S1 vs S2) =================
    fig, axes = plt.subplots(3, 1, figsize=(12.6, 8.2), sharex=True, dpi=220, gridspec_kw={"height_ratios": [1.3, 1.3, 0.75]})
    ts = d_step512["t"]
    c_s0 = "#8E44AD"   # purple dashed: S0 uncleaned
    c_s1 = "#2E86C1"   # blue: S1 whole-frame rejection (with NaN breaks!)
    c_s2 = "#C0392B"   # red solid: S2 proposed L0-L3 cleaning

    fault_spans = [
        (2.60, 2.63, "轮速尖脉冲(L1)"),
        (5.20, 5.24, "通信丢包(L1)"),
        (9.50, 10.40, "左前轮速冻结卡死(L2)"),
        (13.00, 13.80, "左后轮速恒偏差(L2)"),
    ]

    for ax_i in axes[:2]:
        for a0, a1, _ in fault_spans:
            ax_i.axvspan(a0, a1, color="#FADBD8", alpha=0.55)

    ax = axes[0]
    ax.plot(ts, d_step512["mu_gt"], color=c_gt, lw=2.0, label="CarSim 参考真值")
    ax.plot(ts, d_step512["mu_s0"], color=c_s0, lw=1.4, ls="--", label="S0 未清洗直接输入 (受故障污染失真)")
    ax.plot(ts, d_step512["mu_s1"], color=c_s1, lw=1.8, ls="-.", label="S1 异常整帧剔除 (故障期输出中断缺失)")
    ax.plot(ts, d_step512["mu_s2"], color=c_s2, lw=2.1, label="S2 本文任务驱动四级清洗 (L0–L3，100%连续输出)")
    ax.set_ylabel("路面峰值附着系数")
    ax.set_ylim(0.15, 1.05)
    ax.set_title("在线 CAN 传感器异构故障注入下：联合估计任务驱动数据清洗策略联仿验证 (5.1.2)", fontsize=12, fontweight="bold")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8.8, ncol=2)

    ax = axes[1]
    ax.plot(ts, d_step512["beta_gt"], color=c_gt, lw=2.0, label="CarSim 参考真值")
    ax.plot(ts, d_step512["beta_s0"], color=c_s0, lw=1.4, ls="--", label="S0 未清洗直接输入")
    ax.plot(ts, d_step512["beta_s1"], color=c_s1, lw=1.8, ls="-.", label="S1 异常整帧剔除 (输出中断)")
    ax.plot(ts, d_step512["beta_s2"], color=c_s2, lw=2.0, label="S2 本文任务驱动四级清洗 (L0–L3)")
    ax.set_ylabel("质心侧偏角 (°)")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="lower left", fontsize=8.8, ncol=2)

    ax = axes[2]
    ax.step(ts, d_step512["s2_level"], where="post", color="#B03A2E", lw=2.0, label="本文 S2 实时分级处置等级 (0=L0保留, 1=L1瞬态修正, 2=L2单通道硬屏蔽, 3=L3剔除)")
    for a0, a1, lbl in fault_spans:
        ax.axvspan(a0, a1, color="#FADBD8", alpha=0.55)
        ax.text(0.5 * (a0 + a1), 2.35, lbl, ha="center", va="bottom", fontsize=8.2, color="#78281F", fontweight="bold")
    ax.set_yticks([0, 1, 2, 3])
    ax.set_yticklabels(["L0 正常保留", "L1 短时修正", "L2 局部屏蔽", "L3 任务剔除"])
    ax.set_ylim(-0.3, 3.1)
    ax.set_xlabel("时间 / s")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    f3 = os.path.join(out_dir, "Fig3_RC1_TaskDriven_Cleaning_S0_S1_S2.png")
    plt.savefig(f3, dpi=220)
    plt.close(fig)

    print(f"[Done] Saved live CarSim validation figures:\n  - {f1}\n  - {f2}\n  - {f3}")
    return summary


if __name__ == "__main__":
    res_dir = os.path.join(REPO_ROOT, "results", "live_carsim_rc1")
    mats = run_three_live_carsim_simulations(res_dir)
    summary = evaluate_and_plot_all(mats, res_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False))

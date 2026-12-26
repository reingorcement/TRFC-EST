# 基于知识引导的智能底盘质心侧偏角与路面附着系数联合估计（中期纯动力学验证与 CarSim 实时联仿包）

本工程严格对齐硕士中期报告及中期答辩 PPT（P13–P15）的核心技术方案，针对 **荣威 E50 四驱智能底盘（CarSim 2024.1）** 实现并验证了四项车辆与轮胎动力学知识引导机制及 `Cross-Attention + FiLM` 融合架构，同时提供 **PyTorch (`.pt`)** 与 **纯 MATLAB 原生矩阵推理 (`.mat`)** 双格式权重，支持在本地直接与 `CarSim 2024.1 + Simulink (MATLAB R2025b)` 进行 100 Hz 在线因果联仿测试。

---

## 一、核心算法架构（严格对齐中期 PPT P13–P15）

在线推理仅输入 **12 路车载标准底盘 CAN 信号**（100 Hz 因果抗混叠采样，严禁任何速度/侧偏角/轮胎力/附着真值输入）：
- 转向与惯导：`Steer_SW (deg)`, `AVz (deg/s)`, `Ax (g)`, `Ay (g)`
- 四轮轮速与驱动/制动转矩：`AVy_L1..R2 (rpm)`, `MY_DR_L1..R2 (N·m)`

### 四项物理知识引导机制
1. **机制 ① 前端轮端机理特征与附着利用先验构造 (`src/physics_core.py`)**：
   - 基于刚度补偿轮速锚点与 IMU 纵向加速度自适应互补滤波的因果纵向车速估计 $\hat{v}_x(t)$；
   - 准静态纵横向载荷转移四轮动态垂向载荷 $F_{z,i}$；
   - 含滚阻补偿的车轮旋转动力学纵向力反演 $\hat{F}_{x,i} = (T_{m,i} - I_\omega\dot{\omega}_i - c_{rr}R_e F_{z,i})/R_e$ 与平面刚体横摆—侧向平衡轴侧向力反演 $\hat{F}_{y,f/r,\mathrm{inv}}$；
   - 基于 CarSim E50 原生二维相似缩放轮胎表（`tables/FX.csv`, `tables/FY.csv`）的名义轮胎力残差 $\Delta F_{x,i}, \Delta F_{y,i}$ 与已利用附着先验 $\mu_{\mathrm{util},i}$。
2. **机制 ② 轮胎工作点激励可辨识度量化 (`DifferentiableE50TireModel.observability`)**：
   - 解析计算相似缩放参考轮胎模型对 $\mu$ 的偏导灵敏度 $S_{\mu,i} = |\partial f_x/\partial \mu|_{\mu_{\mathrm{ref}}} + |\partial f_y/\partial \mu|_{\mu_{\mathrm{ref}}}$（归一化至 $[0,1]$），在小滑移线性不可观区严格趋近 $0$，在非线性饱和可辨识区平滑升高。
3. **机制 ③ 掩码与可辨度偏置引导的 `Cross-Attention + FiLM` 融合 (`src/model_joint_est.py`)**：
   - 三路并行因果时序编码流（附着专用多尺度流、双任务共享底盘流、侧偏专用平面运动流）+ 外部感知占位槽（由可用性掩码 $\mathbf{M}_{\mathrm{mask}}$ 屏蔽纯动力学模式下的空缺相机/雷达/声学槽位）；
   - 物理可辨识度偏置 $\mathbf{B}_{\mathrm{phys}}(S_\mu)$ 引导注意力在强激励/路面突变时聚焦 `0.20 s` 短窗机理特征、在弱激励过零区切换至 `1.00 s` 长窗历史记忆；
   - 知识条件 `FiLM` 调制：$[\boldsymbol{\gamma}, \mathbf{b}] = \phi_{\mathrm{FiLM}}(\mathbf{c}_{\mathrm{phys}}, \mathbf{c}_{\mathrm{scene}})$，$\tilde{\mathbf{h}} = (1+\boldsymbol{\gamma})\odot \mathbf{h}_{\mathrm{fus}} + \mathbf{b}$（保留 $\mathbf{c}_{\mathrm{scene}}$ 场景知识扩展接口）。
4. **机制 ④ 离线训练期多元车辆动力学一致性损失 (`src/physics_losses.py`)**：
   - $\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{sup}}(\hat{\beta}, \hat{\boldsymbol{\mu}}) + \lambda_{\mathrm{kin}}\mathcal{L}_{\mathrm{kin}} + \lambda_{\mathrm{dyn}}\mathcal{L}_{\mathrm{dyn}}$，联合施加平面运动学微分/积分增量约束 $\dot{\hat{v}}_y = a_y - \hat{v}_x\dot{\varphi}$ 与整车四轮耦合侧向动力学平衡及附着利用下界包络约束。

---

## 二、目录结构

```text
Midterm_PhysicsGuided_JointEst/
├── src/
│   ├── physics_core.py          # 机制①②：因果物理前端与可微 E50 二维相似缩放轮胎模型
│   ├── dataset_e50.py           # 原生 113 试次 + Simulink 22 试次无泄漏划分与 100Hz 因果重采样
│   ├── model_joint_est.py       # 机制③：三流因果编码 + Cross-Attention(M_mask+B_phys) + FiLM + 耦合双头
│   ├── physics_losses.py        # 机制④：L_sup + L_kin + L_dyn 多元物理一致性损失
│   ├── train_and_eval.py        # 4组对照消融训练、测试集完整轨迹因果评估与双格式权重导出
│   └── realtime_estimator.py    # 100 Hz 逐帧因果在线估计器 Python API 与本地 MAT 评估脚本
├── matlab_simulink/
│   ├── JointEstimatorMATLAB.m   # 纯 MATLAB 原生矩阵 100 Hz 逐帧因果推理类（无需 Python / DL Toolbox）
│   └── run_carsim_realtime_demo.m # 本地 CarSim 2024.1 + Simulink 实时联仿 / 回放一键测试脚本
├── tables/
│   ├── FX.csv                   # E50 轮胎纵向力参考表 (mu_ref = 1.0)
│   ├── FY.csv                   # E50 轮胎侧向力参考表 (mu_ref = 1.0)
│   └── E50_vehicle.json         # E50 整车与车轮标称动力学参数
├── weights/
│   ├── pure_data_baseline.pt           # 纯数据驱动基线 PyTorch 权重
│   ├── physics_guided_full.pt          # 本文完整物理知识引导 PyTorch 权重
│   ├── pure_data_baseline_matlab.mat   # 纯数据驱动基线 MATLAB 原生权重
│   └── physics_guided_full_matlab.mat  # 本文完整物理知识引导 MATLAB 原生权重
└── results/
    ├── ablation_metrics.json    # 严格未见测试集 4 组消融实验完整指标
    └── test_curves.npz          # S512 / S514 / 对开 / 跃变典型工况 100 Hz 对比曲线
```

---

## 三、本地下载权重并与 CarSim 2024.1 实时联仿运行指南

### 方式 A：MATLAB R2025b + CarSim 2024.1 直接实时联仿（推荐，零环境依赖）
`matlab_simulink/JointEstimatorMATLAB.m` 直接加载 `weights/*_matlab.mat`，无需配置 MATLAB-Python 环境即可在纯 MATLAB / Simulink 中以 **>100 倍实时速度**逐帧（100 Hz）因果运行：

```matlab
cd('D:\data\Master\02_Master_2\01_Research\02_开题\0_毕设推进\Midterm_PhysicsGuided_JointEst\matlab_simulink');

% 1. 直接启动本地 CarSim 2024.1 + Simulink 实时跑一个工况（如 5.1.2 对接蛇行或 5.1.4 变加速双移线）并同步完成 100 Hz 在线估计对比绘图：
res512 = run_carsim_realtime_demo("5.1.2", true);

% 2. 或对 ZWR_Simulink_Collect/data 中已采集的 CarSim MAT 文件进行 100 Hz 逐帧因果在线回放：
res514 = run_carsim_realtime_demo("5.1.4", false);
```

### 方式 B：Python 100 Hz 逐帧在线推理 API
```bash
python src/realtime_estimator.py --mat "../ZWR_Simulink_Collect/data/5.1.2/S512_1_20261224_212340_591.mat"
python src/realtime_estimator.py --mat "../ZWR_Simulink_Collect/data/5.1.4/S514_1_20261224_221422_155.mat"
```

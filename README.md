# 研究内容一：任务驱动分级数据清洗与工况自适应历史观测窗口联合验证工程 (`Midterm_RC1_Clean_Window`)

本工程严格对齐硕士中期答辩PPT（P8–P11）及《研究内容一：面向联合估计的多模态数据集构建技术方案》，支持 **任意实车驱动转矩拓扑**（`1_total` 单电机/整车总转矩、`2_axle` 前后双电机轴转矩、`4_wheel` 四轮分布式转矩）与 **本地 `CarSim 2024.1 + Simulink + Python` 100 Hz 实时在环联合仿真**。

## 目录结构
- `src/rc1_torque_and_physics.py`：实车多驱动拓扑统一转矩接口（`1_total` / `2_axle` / `4_wheel`）+ 掩码感知因果物理前端 + 10 维因果行驶工况特征 $g_t$（含激励年龄 $A_{\mathrm{exc}}(t)$ 与短长窗轮胎力残差突变度 $D_{\mathrm{jump}}(t)$）。
- `src/rc1_cleaning.py`：在线异构故障注入与联合估计任务驱动四级数据清洗（`L0` 保留与高动态防误杀、`L1` 瞬态因果修正、`L2` 单通道失效硬屏蔽保留其余模态、`L3` 联合估计任务剔除）。
- `src/rc1_window_model.py`：单次因果步编码多窗口联合估计网络（$L \in \{0.25, 0.50, 1.00, 2.00\}\,\mathrm{s}$）+ 折外相对误差回归树与去抖工况自适应窗口选择器。
- `src/train_eval_rc1.py`：服务器端（`Pro6000`）严格防泄漏训练与折外选择器拟合脚本（所有 `5.1.2` 及 `5.1.4` 基准试次 100% 留作未见测试集）。
- `src/rc1_online_runner.py` & `src/rc1_simulink_bridge.py`：100 Hz 因果单步状态机与 Simulink 实时回调桥接器。
- `matlab_simulink/run_live_rc1_carsim_py.m` & `py_rc1_1khz_to_100hz_step.m`：零侵入内存挂载式 `CarSim 2024.1 - Simulink - Python` 在环联仿入口。
- `run_local_rc1_carsim_cosim.py`：本地一键运行三组代表性 `CarSim-Simulink-Python` 实时联仿并生成对比图与定量指标 JSON。

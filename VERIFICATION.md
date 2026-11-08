# 程序验证记录

日期：2026-11-09。当前验证对象为 17 维含四轮转矩的完整版，以及 13 维不含四轮转矩的削减版。验证数据全部为人工信号，不是 CarSim 或实车数据，不作为附着系数估计精度结论。

## 环境

- Windows，本机一张 NVIDIA GeForce RTX 5060 Laptop GPU。
- Python 3.11.17，PyTorch 2.10.0+cu128，NumPy 2.4.6。
- 使用既有 Python 环境，没有改动 CarSim、MATLAB 模型或原始归档。

## 已验证

1. 10 项单元检查全部通过：两版仅相差四轮转矩输入；工况分组不跨子集；训练统计量只统计训练原始行；滑窗不跨工况、标签取末帧；时间/NaN/文件变化检查；两版前向与反向传播；权重保存后加载一致；误差指标定义；对比程序拒绝测试时间不一致的结果；削减版不读取转矩列，转矩值全部改成 NaN 也不影响其输入和统计量。
2. CPU 流程：小模型、两版各训练 2 轮，完成最佳模型保存、独立测试、逐工况/逐样本导出及两版比较。
3. 单 GPU 流程：使用交付配置中的 4 层、128 维 Transformer、50 帧窗口，AMP 开启，两版各训练 1 轮；完成模型保存、测试及比较。为缩短软件检查，使用 batch=16、workers=0。
4. 断点续训：CPU 小模型先训练 1 轮，再续训到第 2 轮，与不间断训练 2 轮的模型参数及损失历史逐项完全一致。
5. 削减版无标签推理：输入文件只保留时间及原 13 项输入，能够推理，不要求四轮转矩或 `rac`；车速和四轮 slip 仍然保留。

以上软件检查覆盖可执行性和数据隔离，不验证峰值附着可辨识性、泛化性能或真实信号削减效果。

## 尚未完成的环境验证

- 本机只有一张 GPU，未完成服务器两卡 NCCL 实测。代码已实现 `torchrun`、DDP、分布式训练采样、rank 0 完整验证及保存逻辑。
- 2026-11-08 曾尝试在 Windows 以双 CPU 进程补测分布式路径，既有 PyTorch 环境先遇到 `TCPStore` 的 libuv 支持错误；通过直接进程启动避开启动器后，又遇到 Gloo 设备不支持。2026-11-09 未重复该环境检查。因此不能把本次检查写成“双进程/双卡已跑通”。没有修改系统网络或 PyTorch 库来绕过环境问题。
- 上传 Linux 服务器后，应先用 `tests.make_fixture` 生成的软件测试数据执行下面的命令，确认两卡通信、训练、保存及测试全部通过，再使用 CarSim 数据。

```bash
python -m tests.make_fixture --out /tmp/trfc_ddp_check
CUDA_VISIBLE_DEVICES=0,1 python run_ablation.py \
  --data-root /tmp/trfc_ddp_check/data --split /tmp/trfc_ddp_check/split.json \
  --config-dir /tmp/trfc_ddp_check/configs --out /tmp/trfc_ddp_check/results \
  --processes 2 --device cuda --epochs 1
```

合成测试配置中的 AMP 为关闭状态；本机另行使用默认正式网络配置验证了单 GPU AMP。服务器正式训练前可去掉 `--config-dir` 再检查默认网络配置。

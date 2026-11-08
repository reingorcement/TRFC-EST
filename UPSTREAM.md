# 原仓库与改动记录

- 原仓库：https://github.com/zhang-huize/Fusion-TRFC-estimation-based-on-CA
- 下载日期：2026-11-08。
- 固定提交：`e49671ba9980980d10621d5d85ca84e637ddab3c`。
- 使用 `git clone --depth 1 --filter=blob:none --sparse` 下载根目录代码，未下载原仓库的图像及数据目录。
- `upstream/` 中三个 Python 脚本和两个 README 保持原样，作为普通文件纳入本仓库。原浅克隆 Git 元数据存放在本地工作缓存中，不以子模块方式上传。
- 上游根目录未提供 LICENSE 文件，本工程未代上游添加许可声明。

## 与原动力学脚本的关系

原代码 `train_dyn_transformer.py` 使用 13 维时序输入，经过线性投影、4 层 Transformer、平均池化和 MLP，回归窗口末帧 `rac`。新代码沿用这一计算结构和原 13 项列名，另为完整版增加四轮转矩，不启动视觉融合脚本。

| 项目 | 原脚本 | 当前工程 |
|---|---|---|
| 输入方案 | 固定 13 项，无转矩 | 完整 17 项（增加四轮转矩）或削减 13 项（不输入转矩），独立重新训练 |
| 内部张量 | `[B,C,T]`，网络内转置 | 数据入口统一 `[B,T,C]` |
| 窗口 | 10 帧 | 默认 50 帧、100 Hz 接口约定，可配置 |
| 时序位置 | 无显式位置编码 | 默认正弦位置编码，两版一致；公共配置可关闭 |
| Transformer | `d_model=128`，8 头，4 层，FFN 默认 2048 | 保持这些尺寸；各层矩阵独立初始化 |
| 划分 | 重叠滑窗后随机切分 | 完整工况/同源工况组先划分，再滑窗 |
| 标准化 | 全部窗口计算均值方差，且可能沿用旧缓存 | 仅训练工况原始行，一行计一次；随模型保存 |
| 优化 | Adam、MSE、CUDA AMP | 保留，另加梯度范数裁剪；训练轮数等可配置 |
| 模型保存 | 末轮模型 | 验证 RMSE 最佳模型及末轮模型；支持续训 |
| 多卡 | 未实现 DDP | torchrun：每卡一个进程，分布式训练，单进程完整验证 |
| 评估 | 基本损失曲线 | 独立测试、逐样本预测、逐工况指标、两版自动比较 |

本工程是为 CarSim 信号削减验证做的改写，不应称为原论文/原仓库结果的严格复现。两版共同使用以上改动，避免同时改网络和删信号而无法比较。

上游动力学网络没有显式的刷子轮胎模型、Burckhardt 模型或物理状态观测器。接入赵文瑞论文模块时，应新增相应估计/物理约束模块，而不是在当前网络中寻找并替换不存在的轮胎方程。

双卡实现参考 PyTorch 官方 [DistributedDataParallel](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html) 与 [torchrun](https://docs.pytorch.org/docs/stable/elastic/run.html) 接口。

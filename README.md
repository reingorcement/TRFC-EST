# TRFC-EST：四轮转矩输入削减对比

本项目基于 [Fusion-TRFC-estimation-based-on-CA](https://github.com/zhang-huize/Fusion-TRFC-estimation-based-on-CA) 的 `train_dyn_transformer.py` 改写。当前任务是：用一段底盘信号估计该段末时刻的路面峰值附着系数，比较输入和不输入四轮转矩时的估计误差。

现阶段已提供两版可训练程序、验证及测试程序、断点续训和双卡启动入口。没有训练好的车辆模型，也没有真实 CarSim 训练结果。`tests/` 中的合成数据仅用于程序检查。

## 1. 两版的区别

| 版本 | 输入 | 配置 |
|---|---|---|
| 完整版，17 维 | 纵向车速；纵、横向加速度；横摆角速度；转向角；四轮轮速；四轮 slip；**四轮转矩** | `configs/full.json` |
| 削减版，13 维 | 纵向车速；纵、横向加速度；横摆角速度；转向角；四轮轮速；四轮 slip | `configs/reduced.json` |

完整版在原 GitHub 的 13 项输入上增加四轮转矩；削减版使用原 13 项输入。两版都保留车速、四轮 slip 及其余信号，“完整”不代表车辆的所有底盘通道。

本次唯一的信号差异是四轮转矩。削减版在数据读取时就排除这四列，不通过置零、转矩估计值、轮胎力或其他转矩派生特征补入。四轮转矩可在削减版训练及推理文件中完全缺省。

两版共用模型结构、训练程序和公共超参数；仅特征列表及对应的输入投影层尺寸不同。`configs/common.json` 控制窗口、模型和训练参数。信号白名单包含原 13 项和新增四轮转矩，其他削减实验可以另建配置。本次不接入赵文瑞论文中的轮胎模型和估计器，先保留纯网络的转矩输入对照。

## 2. 算法流程

```text
完整工况 CSV → 固定的 train/val/test 工况划分
                       ↓
               选择 17 项或 13 项输入
                       ↓
           使用训练集统计量进行标准化
                       ↓
       当前及过去 50 帧信号 [batch, 50, C]
                       ↓
       线性投影 C→128 + 正弦时间位置编码
                       ↓
              4 层 Transformer Encoder
                       ↓
              时间平均池化 → 128 维特征
                       ↓
               MLP → 当前时刻 μ̂_peak
```

训练目标是窗口末帧预测与标签 `rac` 之间的均方误差。窗口不跨工况、不使用窗口末时刻之后的数据。注意力可使用整个历史窗口，因为输出仅对应末时刻；这不是对窗口内部每一时刻的实时输出，也不是未来动力学预测模型。

输出采用线性回归，不裁剪到预设附着范围。测试误差按原始预测计算，避免通过裁剪掩盖异常。当前没有轮胎模型、物理约束损失或赵文瑞论文中的估计器，后续应另建物理辅助分支，并保留本次两版作为对照。

与原代码的差异详见 `UPSTREAM.md`。

## 3. 服务器环境

仓库为私有，服务器需要有该仓库的 GitHub 访问权限。克隆后进入项目目录：

```bash
git clone https://github.com/reingorcement/TRFC-EST.git
cd TRFC-EST
```

建议 Linux、Python 3.10 或以上、两张可被 PyTorch 识别的 NVIDIA GPU。先在服务器中安装与驱动相适配的 CUDA 版 PyTorch，再安装本项目依赖；不要直接照搬笔记本的 CUDA 版本。

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

上面的依赖文件只约束版本范围，不替代 PyTorch CUDA 安装选择。官方入口：[PyTorch 安装说明](https://pytorch.org/get-started/locally/)。本地检查环境及范围见 `VERIFICATION.md`。

本项目不需要 `timm`、视觉模型权重或图像数据。`upstream/` 保留了原仓库的三个脚本及说明，供对照阅读；服务器训练运行 `trfc/` 中的新程序。

## 4. 数据接口预留

本次不处理 CarSim 采集、变量转换和真实数据集。训练接口约定如下，之后整理数据时按此接入即可。

```text
/path/to/data/
  case_0001/dynamics.csv
  case_0002/dynamics.csv
  ...
```

每个目录是一条连续工况记录。两版读取同一批文件；削减版只读取自己的 13 项输入列。完整 CSV 表头为：

```csv
time_s,speed_kmh,ax_g,ay_g,yaw_rate_dps,steering_angle_deg,wheel_fl_kmh,wheel_fr_kmh,wheel_rl_kmh,wheel_rr_kmh,slip_fl,slip_fr,slip_rl,slip_rr,torque_fl_nm,torque_fr_nm,torque_rl_nm,torque_rr_nm,rac
```

| 列名 | 约定 |
|---|---|
| `time_s` | 秒，单调递增且等间隔；只用于时间校验和结果定位，不送入网络 |
| `speed_kmh` | 车辆纵向速度，km/h |
| `ax_g`, `ay_g` | 纵、横向加速度，单位 g；不能直接填 m/s² |
| `yaw_rate_dps` | 横摆角速度，deg/s |
| `steering_angle_deg` | 转向角，deg；本工程接 CarSim 时约定用方向盘转角，不能在不同文件间混用方向盘角与前轮角 |
| `wheel_*_kmh` | FL/FR/RL/RR 各轮等效线速度，km/h；不能直接填 rpm |
| `slip_*` | 原仓库形式的无量纲滑移指标 `(speed_kmh-wheel_*_kmh)/speed_kmh`，不是直接取 CarSim `Kappa`；低速处理策略在数据准备阶段统一确定 |
| `torque_fl_nm`, `torque_fr_nm`, `torque_rl_nm`, `torque_rr_nm` | 左前、右前、左后、右后轮端转矩，N·m；仅完整版使用。具体对应驱动转矩还是净驱制动转矩，在接入 CarSim 数据时按模型确认并记录，四列及所有工况保持同一定义，不混用电机轴转矩或不同转矩口径 |
| `rac` | 监督标签：所定义的路面峰值附着系数，不送入网络；不能用当前 `Fx/Fz` 或估计器输出冒充峰值真值 |

默认采样间隔为 0.01 s、窗口 50 帧，首末时刻相隔 0.49 s。这是本工程初始配置，不是对尚未整理数据的采样率结论。接入数据前应核实采样率并修改 `common.json`。程序会拒绝缺失列、非数值、NaN/Inf、时间跳变、过短工况及内容发生变化的文件，不会静默跳过。

目前输出是一个标量。初次验证可使用四轮相同、纵横向定义一致的均匀路面峰值标签；左右分离附着、四轮异附着或方向相关附着需要先定义目标，不能随意平均后当作原任务真值。用 CarSim 真车速作为完整基线时，应说明它是带真值状态输入的参照，不能直接当作实车可测信号的结果。

## 5. 同一份数据划分

在项目根目录执行。数据准备好之后，只生成一次划分，两版共同使用。

```bash
python -m trfc.make_split --data-root /path/to/data --out splits/carsim_v1.json
```

默认按完整工况随机划分约 70%/15%/15%，固定种子 42。小样本情况下取整会改变比例；至少要有三个独立组，正式实验需要更多独立工况。工况中相邻的滑窗始终留在同一子集。

若一个原始仿真生成了多个切片、噪声副本或重复导出，应提供 `groups.csv`，把它们归到同一组，不能仅靠目录名随机切分。

```csv
episode,group
case_0001,source_run_001
case_0002,source_run_001
case_0003,source_run_002
```

这个示例只演示表头；实际分组文件必须覆盖全部工况，且至少有三个独立组。

```bash
python -m trfc.make_split --data-root /path/to/data --groups-csv /path/to/groups.csv --out splits/carsim_v1.json
```

划分文件记录相对路径、分组及每个 CSV 的 SHA256，不绑定电脑盘符。已有划分不会被覆盖；CSV 改动后校验会失败，需要明确生成新版本。未做附着等级或工况类型的自动分层，正式训练前仍应检查三组的覆盖范围。未见车速、附着、转向强度等泛化实验，可另外准备人工划分文件，保持同一 JSON 结构及文件哈希。

## 6. 两卡运行两版并自动对比

```bash
CUDA_VISIBLE_DEVICES=0,1 python run_ablation.py \
  --data-root /path/to/data \
  --split splits/carsim_v1.json \
  --out runs/carsim_v1 \
  --processes 2 --device cuda
```

程序先用两张卡训练完整版、用最佳验证模型测试，再用两张卡训练削减版并测试，最后导出对比。两版不是各占一张卡同时运行。默认每卡 batch=64，两卡总 batch=128；如显存不足，可同时改小两版的 batch：

```bash
CUDA_VISIBLE_DEVICES=0,1 python run_ablation.py \
  --data-root /path/to/data --split splits/carsim_v1.json \
  --out runs/carsim_v1_b32 --processes 2 --device cuda --batch-size 32
```

`--epochs`、`--workers` 也可在这个入口统一覆盖两版配置。小模型的双卡加速效果取决于数据量和服务器通信开销，本项目没有预设加速倍数。

分别训练时可用下面的命令；削减版把配置换为 `reduced.json`，输出换为 `runs/reduced`：

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 --module trfc.train \
  --config configs/full.json --data-root /path/to/data \
  --split splits/carsim_v1.json --out runs/full --device cuda
```

中断后，从相同输出目录的 `last.pt` 续训，配置、数据、卡数及每卡 batch 必须保持一致。可增加总 epoch 数，不能靠续训切换输入信号。

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 --module trfc.train \
  --config configs/full.json --data-root /path/to/data \
  --split splits/carsim_v1.json --out runs/full --device cuda \
  --resume runs/full/last.pt --epochs 60
```

续训从已完成 epoch 后开始。若某个 epoch 中途退出，该 epoch 重跑；`best.pt` 与 `last.pt` 一起保留。`run_ablation.py` 本身不自动恢复中断流程，使用上述单版命令续训，之后执行测试和对比即可。

## 7. 测试、推理及结果

训练仅用验证集选模型，测试集不参与训练或选模。训练后单独测试：

```bash
python -m trfc.evaluate --checkpoint runs/full/best.pt \
  --data-root /path/to/data --out runs/full/test --device cuda
python -m trfc.evaluate --checkpoint runs/reduced/best.pt \
  --data-root /path/to/data --out runs/reduced/test --device cuda
python -m trfc.compare --full runs/full/test --reduced runs/reduced/test --out runs/comparison
```

断点自带特征列表、结构、训练集标准化参数及划分，测试不重新估计标准化参数。验证/测试由一个进程完整执行，不使用会补齐样本的分布式采样器；训练的 DDP 采样器可能在每个 epoch 末尾重复极少量样本以使各卡步数相同，训练损失的分母按实际处理样本数计算。

新工况的无标签推理：

```bash
python -m trfc.evaluate --checkpoint runs/reduced/best.pt \
  --csv /path/to/new_case/dynamics.csv --out runs/new_case_prediction --device cuda
```

削减版无标签推理只需要 `time_s` 和 13 项输入，不需要四轮转矩或 `rac`。车速及四轮 slip 仍然需要。输出从首个完整窗口末时刻开始，不补造最前面的预测值。

| 文件 | 内容 |
|---|---|
| `full/best.pt`, `reduced/best.pt` | 验证 RMSE 最小的模型、配置、标准化参数及训练状态 |
| `*/last.pt` | 最近完成 epoch 的续训状态 |
| `*/history.csv` | 每轮训练 MSE、验证 MAE/RMSE，可直接绘图 |
| `*/config.resolved.json`, `*/split.json`, `*/normalization.json`, `*/environment.json` | 完整实验设置、数据划分、标准化及运行环境 |
| `*/test/predictions.csv` | 工况、原 CSV 行索引（从 0 起）、时间、真值、预测及误差 |
| `*/test/per_episode.csv` | 每工况 MAE、RMSE、偏差、95% 分位绝对误差、最大绝对误差 |
| `*/test/metrics.json` | 按样本汇总指标及工况等权平均指标 |
| `comparison/comparison.csv`, `comparison/comparison.json` | 两版指标及“削减版减完整版本”的差值 |

对比程序校验两版测试工况、内容哈希、目标、时间位置、公共超参数和卡数一致，避免把不同数据或训练设置的结果混在一起。误差变化是否可接受需要结合毕设精度目标和不同激励强度分别判断；均值接近不能证明峰值附着在任意弱激励条件下都可辨识。当前先搭建实验，不预先判断哪些信号一定能删掉。

## 8. 阅读代码的顺序

1. `configs/full.json` 与 `configs/reduced.json`：两版输入区别。
2. `trfc/model.py`：网络结构及张量维度。
3. `trfc/data.py`：读取、标准化、滑窗及末帧标签。
4. `trfc/train.py`：损失、反向传播、验证、模型保存和双卡。
5. `trfc/evaluate.py`、`trfc/compare.py`：复用训练统计量、测试及对比。

## 9. 程序自检

```bash
python -m unittest discover -s tests -v
python -m tests.make_fixture --out /tmp/trfc_software_check
python run_ablation.py --data-root /tmp/trfc_software_check/data \
  --split /tmp/trfc_software_check/split.json --config-dir /tmp/trfc_software_check/configs \
  --out /tmp/trfc_software_check/results --processes 1 --device cpu
```

这里特意用小模型和人工信号，检查运行链路，不用于比较真实车辆性能。

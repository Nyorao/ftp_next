# LevelKey：SPIDER 脊柱 MRI 半监督分割

> LevelKey: Craniocaudal Position-Keyed Cross-Slice Attention for Semi-Supervised Level-Aware Spine Segmentation in Sagittal MRI

## 介绍

本仓库（`ftp_next`）是研究原型。它用少量有标注的矢状位 T2 切片和更多无标注切片，训练脊柱 MRI 的 20 类 2D 分割模型，再按病例把切片结果重建成 3D 掩膜评估。数据是 SPIDER 腰椎 MRI。

输出标签：`0` 背景，`1–9` 椎体，`10` 椎管，`11–19` 椎间盘。椎体和椎间盘用数据集的相对编号，所以“编号错位”（把 L4 认成 L3）是主要的错误来源之一。

主方法是 **LevelKey**，实验代号 **JOINT-pos-TA**（配置、输出目录和脚本参数都用代号）。它在三片上下文 Mean Teacher（下称 **A**）上并联两个参考分支，一个读同一病例的参考片，一个读前后片；训练时再用冻结 A 的组织类别过滤伪标签（组织锚定，F1）。对照组：

| 代号 | 内容 |
|---|---|
| MT | 单片 Mean Teacher 基线 |
| A | 三片上下文 Mean Teacher，也是参考组用的冻结教师 |
| KV-pos | A + 病例参考片分支 |
| NB-pos | A + 前后片分支 |
| JOINT-pos | A + 两个分支，不带组织锚定（消融） |
| JOINT-pos-TA（LevelKey） | JOINT-pos + 组织锚定 |

新研究的 **JOINT-pos-TA 默认固定病例参考片**。训练和推理均选取冻结 A 预测椎管面积最大的切片，允许自参考。历史研究中同一设置叫 `JOINT-pos-TA-K0`，`JOINT-pos-TA` 使用随机参考片。以保存配置的 `reference_sampling` 为准，旧配置缺少该字段时按 `random` 读取。

## 当前验证结果

SPIDER `for_next`，10% 标注（17 例、344 片），种子 42、43、44。主表取末步 `last.pt`、`teacher1`、V7，逐例将全部切片还原到原始 3D 网格，再对 21 个验证病例等权平均。表中标准差按三个种子计算。

| 方法 | seed 42 Dice % | seed 43 | seed 44 | Dice 均值 ± SD % | HD95 mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| MT | 82.35 | 83.43 | 82.45 | 82.74 ± 0.59 | 7.81 |
| JOINT-pos-TA 随机片 | 85.77 | 83.26 | 82.98 | 84.00 ± 1.53 | 7.78 |
| **JOINT-pos-TA 固定片** | **85.95** | **83.61** | **83.90** | **84.49 ± 1.28** | **6.32** |

固定片相对随机片的平均差为 **+0.48 个百分点**，病例 bootstrap 95% 区间为 [−0.22, +1.43]。先对同一病例的三个种子取平均，9 例提高、12 例下降，中位差为 −0.04。现有证据不足以断定固定片普遍更好。对照 MT、最佳验证检查点和严重错号见[对照实验索引](docs/comparison_experiments.md#当前三种子结果)。

[训练、续训和整卷评估](AGENTS.md) · [冻结 A 交叉推理](docs/fixed_reference_frozen_a_20261229.md) · [代码与产物清理记录](docs/comparison_experiments.md#2026-12-30-清理记录)

## 模型结构

```text
切片 i−1, i, i+1 ── 共享 U-Net 编码器 ── E0 … E4
                     E2/E3/E4：中心残差融合（CRF）                         ← A
                     E3（stride 8）、E4（stride 16）上各加两路残差：         ← 参考分支
                       + tanh(g_case) · Attn(Q = Lin(F_i) + PE(SI_i), K = PE(SI_参考片), V = MaskEnc(参考片, A 概率))
                       + tanh(g_nb)   · Attn(Q = Lin(F_i) + PE(SI_i), K = PE(SI_{i±1}),   V = MaskEnc(i±1,   A 概率))
                     只解码中心片 i → 20 类

冻结 A（同一结构、不带参考分支）：先对整卷预测概率，给出参考片的选择和 V 的概率输入
```

**骨干**（[`levelkey/models/unet.py`](levelkey/models/unet.py)）。从零训练的单通道 2D U-Net。编码器每级两组 `3×3 Conv → GroupNorm → LeakyReLU`，四次 `2×2 MaxPool`；解码器用最近邻上采样、卷积投影和跳接。输入 224²、基础宽度 32 时，E0–E4 为 `32×224²`、`64×112²`、`128×56²`、`256×28²`、`256×14²`。

**A：三片上下文**（[`levelkey/models/slice_context.py`](levelkey/models/slice_context.py)）。每个样本取同一病例的 `[i−1, i, i+1]`，首尾复制最近片，三片过同一编码器。E0/E1 只取中心片，E2/E3/E4 各做一次中心残差融合：

```text
F_out = F_center + gamma · (Σ_j w_j · F_j − F_center)
```

`w_j` 由 `1×1 Conv(3C, 3)` 加沿切片维的 softmax 得到。`gamma` 每级一个，初值为 0。

**参考分支**（[`levelkey/models/reference.py`](levelkey/models/reference.py)）。加在 CRF 之后的 stride 8 和 stride 16 特征上，每个分支 4 头、128 维，窗口为 stride 8 上 ±2 行、stride 16 上 ±1 行。门零初始化，所以训练开始时输出与 A 相同。

- **病例参考片。** JOINT-pos-TA、JOINT-pos 和 KV-pos 训练、评估和部署统一取冻结 A 预测椎管面积最大的片。并列时优先靠近中点，再取较小索引。全卷没有预测椎管时取中间片。目标片恰好是参考片时仍使用它。不同病例各自选片，不同种子仍各自训练冻结 A。
- **前后片。** 取 i−1 和 i+1，按 AP 方向拼成一个 key 集合，共用一个 softmax。病例两端缺失的一侧有效性为 0。
- **V** 由各分支自己的 `MaskEncoder` 从“参考原图 + 冻结 A 的 20 类概率”得到。概率在训练和验证时来自缓存，部署时现场预测。
- **K 只有 SI 坐标的正弦位置编码**，不读参考片外观。因此同一 SI 高度上所有 AP 位置的权重相同，分支实际上是“按 SI 高度汇总参考掩膜特征”。病例分支保留了 `key(key_norm(·)) * 0 + PE` 的写法，`key`、`key_norm` 两层（每分支 66,560 个参数）不影响输出，但删掉会改变初始化随机流和检查点键名，所以保留。
- 每个参考分支增加 610,994 个参数（+10.74%），JOINT 共增加 21.48%。目前没有同容量的对照。

**训练**（[`levelkey/training/`](levelkey/training)）。每个 batch 4 张有标注片加 4 张无标注片。

1. 读 PNG，影像双线性、标签最近邻缩放到 224²。三片、参考片、前后片和它们的概率共用同一个空间增强。无标注片不打开标注文件。
2. EMA 教师对无标注样本给出 softmax 概率（参考组同时给教师未扰动的参考）。
3. 学生看强视图：增益和噪声扰动，无标注部分按概率 0.5 做 CutMix，影像和教师概率用同一个供体和矩形。
4. 损失（[`losses.py`](levelkey/training/losses.py)）：有标注片 `0.5 × CE + 0.5 × soft Dice`；无标注片用教师 argmax 硬伪标签，前景置信阈值 0.80、背景 0.95，背景像素权重 0.25；无监督权重在 600 步预热后经 1200 步线性升到 1。
5. 只对学生反传，梯度裁剪 12，AdamW（lr 3e-4）；EMA 衰减 0.99。默认训练 6000 步，每 500 步做一次整卷验证，按验证集 Dice 保存 `best.pt`。

**224 → 原尺寸**（[`levelkey/evaluation/upsample.py`](levelkey/evaluation/upsample.py)，2026-12-11 起）。每片在 224 网格上取 softmax，按轴做线性插值回 PNG 网格，再取 argmax（与 nnU-Net v2 一致：概率一阶插值后 argmax）。另加一个常数偏移，抵消训练标签用 torch `nearest`（向下取整）缩小时的平均位移。训练期验证（`best.pt` 选择）、`scripts/evaluate.py`、`scripts/score.py` 和 `scripts/predict.py` 都走同一个函数。`valid_step_*.json` 记录所用方式（`upsample`）；之前训练的 run 的日志没有这个键，用的是 argmax 后最近邻放大（`nearest`），各入口仍可用 `--upsample nearest` 复现。

**组织锚定**（[`tissue_anchor.py`](levelkey/data/tissue_anchor.py)，`pseudo_anchor: tissue`，只在 JOINT-pos-TA 中开启）。它只改第 4 步的无标注损失：

- 把 20 类合成 4 种组织：背景 0、椎体 1–9、椎管 10、椎间盘 11–19。
- 冻结 A 在目标片本身上的缓存概率按组织求和后取 argmax，并随目标片做同一个空间增强，得到每个像素的 A 组织。
- EMA 教师硬伪标签的组织与 A 组织不同的像素，不计入伪标签损失（前景和背景都一样）；其余像素照旧走置信阈值。
- 只比较组织，从不比较节段号，所以它不会改编号，也不会给像素新标签，只会去掉像素。
- 仿射填充区（A 概率支撑 ≤ 0.5）和有标注样本不受影响；保留掩膜随 CutMix 用同一个供体和矩形搬运。
- 推理与 JOINT-pos 完全相同，冻结 A 本来就是参考组的输入，不增加参数和推理计算。

动机：不带锚定的 JOINT-pos 在长程训练后期出现伪标签确认偏差，无标注片和验证片上椎管、L5 大面积淹没背景，有标注片正常。组织锚定的上限是冻结 A 的组织判断，A 认错组织的像素拿不到伪标签信号。

参考组要两套权重：冻结的 A 先预测整卷，参考模型再分割。

## 使用入口

从仓库根目录运行，本机使用 `/home/zhp/.conda/envs/mamba/bin/python`。依赖见 [requirements.txt](requirements.txt)。训练使用 [for_next 数据目录和划分](AGENTS.md#数据集与环境)，仓库 `data/` 保存的是旧研究的几何记录。正式训练前先跑合成数据冒烟测试并确认空闲卡，按[后台启动说明](AGENTS.md#正式训练)保留日志。安装 `pip install -e .` 后亦可用 `levelkey-train` 等命令。

| 工作 | 入口 |
| --- | --- |
| 准备配置、训练和续训 | [长程入口](scripts/run_jointpos_mt_long.py) 依次运行 MT、A、缓存和主方法。`--prepare-only` 只准备配置，`--with-no-anchor` 追加 JOINT-pos，`--with-a200` 追加等长的三片对照。新目录加 `--reference-sampling random` 复现旧设置。 |
| 单臂训练 | [train.py](scripts/train.py)、[build_reference_cache.py](scripts/build_reference_cache.py)、[各组配置](configs/reference_joint/)。冻结 A 与训练缓存须来自同一数据、种子和标注划分。 |
| 补做对照 | [B1 标尺](scripts/run_pseudo_ruler.py)、[旧研究补组织锚定](scripts/run_pseudo_anchor.py)、[旧随机片研究补 K0](scripts/run_fixed_reference.py)。训练入口共用 [配置、续训与比较逻辑](scripts/_study.py)。 |
| 整卷验证与推理 | [evaluate.py](scripts/evaluate.py) 给出 Dice 和 IoU，[score.py](scripts/score.py) 做完整评分和病例配对，[predict.py](scripts/predict.py) 分割新影像。评估默认 `valid`，仅在明确要求时指定 `--split test`。 |
| 多种子比较 | [seed_variance.py](tools/seed_variance.py) 分析离散程度与病例配对差，[cross_source.py](tools/cross_source.py) 交叉替换冻结 A，[case_trajectory.py](tools/case_trajectory.py) 查逐类轨迹。[旧三种子汇总](scripts/summarize_reference_joint.py) 仅复核 11 月切片研究。 |
| 编号和边界 | [锚片](tools/anchor_diagnostics.py)、[B1 拆解](tools/b1_breakdown.py)、[标尺](tools/ruler_audit.py)、[误差分解](tools/error_decomposition.py)、[边界偏移](tools/boundary_bias.py)、[误差来源](tools/boundary_sources.py)、[局部精修](tools/edge_refiner.py)、[界面统计](tools/interface_ledger.py)、[改动选择](tools/edit_selector.py)。 |
| 整例编号一致性 | [level_consistency.py](tools/level_consistency.py) 零训练统计。`slices` 比较 MT、A 与固定片在相邻切片上的编号是否一致，`evidence` 检验隔多远的切片、整例汇总和分段互检能发现多少编号错误，`list` 统计分级表的节段清单能剔除多少错误伪标签。规则写在脚本开头，三项都未达到预设标准（`list` 的结果由 `level_filter.py` 给出）。 |
| 先排顺序、最后编号 | [level_order.py](tools/level_order.py) 零训练检验，只用 CPU。丢掉预测里的编号，用组织把整例排成一条链，再由全部切片给整例定一个起点，统计能改对和改错多少编号。另有两个对照：每个结构各自投票，以及不许重号的整例联合分配；MT 做同样处理。规则写在脚本开头。主规则在种子 43、44 上通过；联合分配与它结果相同，不采用；各自投票改错过多。同样处理后固定片没有在每个种子上都高于 MT。 |
| 整例编号修正伪标签 | [level_pseudo.py](tools/level_pseudo.py) 零训练检验，需要 GPU 推理一遍。用同一编号规则修正无标注训练病例的伪标签，统计学生会看到的像素改对和改错多少。投票起点没有达到标准（净修正 24.0% 和 12.8%，要求 50%），整例编号只作后处理。用分级表的椎间盘清单定起点也没有达到（净修正为负），修正伪标签这条线已停止。 |
| 只丢弃、不改号 | [level_filter.py](tools/level_filter.py) 零训练检验，需要 GPU 推理一遍。编号与整例顺序不符、或不在分级表里的伪标签不参与训练，与按置信度丢弃同样多的像素比较；同时给出 `level_consistency.py list` 的判定，不必再单独运行。规则写在脚本开头。种子 43、44 上两种过滤都没有达到标准，整例顺序只作推理后处理。 |
| 分级分布与整例偏移 | [level_grades.py](tools/level_grades.py) 零训练检验（不训练分割网络）。用逐盘的八项影像分级与影像本身对照，检验能否发现整例编号偏移一节；对照为换成别人的分级、打乱本人节段、只用 Pfirrmann。读取 `level_pseudo.py` 保存的伪标签，不用 GPU。规则写在脚本开头。K0 在种子 43、44 上找回 29.6% 和 42.5%（要求 50%），没有达到标准；各对照都不超过 1%，说明分级含有编号信息，但不足以用来改号或训练。 |
| 找回率差异的来源 | [level_grades_why.py](tools/level_grades_why.py) 解释 `level_grades.py` 在不同方法、种子和检查点之间的找回率差异：把差距拆成报警门槛和信号两部分，并列出决定门槛的病例。只用 CPU 和已保存的伪标签，不改变原判定。 |
| 稳健测量后的分级检验 | [level_grades_robust.py](tools/level_grades_robust.py) `level_grades.py` 的第二版：修正椎管误检造成的异常测量，对 20 种固定分折取平均，给出误报与找回率曲线，并检验“投票加分级”定起点有没有用。只用 CPU 和已保存的伪标签。规则写在脚本开头。K0 last.pt 找回 66.7% 和 58.2%，但 A 组在种子 43 上只有 33.0%，投票加分级也没有减少错号，所以没有达到标准，分级不用于编号；best.pt 上错号有减少，属于事后补充分析。 |
| 逐盘分级辅助编号监督（试验） | 用患者逐盘分级给少量无标注像素加一个相邻节段的软目标（`grade_level: S / T / G / S-shuffle / T-shuffle / tissue-only`，默认关闭，关闭时训练与原来相同）。三步互相独立：[build_grade_cache.py](scripts/build_grade_cache.py) 用中点教师和训练分级制表并封存，不读取隐藏标签；[audit_grade_level.py](tools/audit_grade_level.py) 事后用隐藏标签评价封存的表，`history` 子命令复核旧的逐盘测量结果；[replay_grade_level.py](tools/replay_grade_level.py) 回放真实批次，统计软目标实际改变多少像素和梯度，不更新权重。训练侧在 [grade_level.py](levelkey/data/grade_level.py)。尚无真实结果，也没有正式训练入口。 |
| 分辨率和监督 | [标签往返上限](tools/resolution_ceiling.py)、[放大方式对照](tools/evaluate_upsampling.py)、[面积伪标签预检](tools/area_fraction_check.py)、[有标注面积监督方案](docs/area_supervision_20261224.md)。 |
| 高分辨率小出口（试验） | [run_detail_outlet.py](scripts/run_detail_outlet.py) 在学生和教师的解码器末尾各接一个 448 网格出口（[`detail.py`](levelkey/models/detail.py)，`detail_outlet: true`），与同样 6,000 步的 K0 配对。默认关闭。seed 43 末步 Dice +0.54 [−0.22, +1.18]，未达预设标准，单种子不作结论。 [outlet_gap.py](tools/outlet_gap.py) 只读训练记录，把两组差值和后期下降拆成组织部分与节段部分。 [outlet_bypass.py](tools/outlet_bypass.py) 用同一份权重关掉小出口再评分。 |
| 关系文本查询（已否决，不再运行） | [relation_query.py](tools/relation_query.py) 在边缘细化上比较 6 组、3 个种子，每组默认训练 6,000 步。支持续跑、整卷评估和按预设门槛汇总。历史固定片使用 `JOINT-pos-TA-K0`，新研究使用 `--arm JOINT-pos-TA`。 |
| 文本研究复核 | [逐盘提示](docs/disc_boundary_prompts_20261214.md)、[E1 训练与门槛](docs/disc_text_alignment_plan_20261215.md)、[分级与梯度分析计划](docs/disc_residual_e1_plan.md)、[E1 诊断](tools/e1_alignment_checks.py)、[Q21](docs/disc_boundary_directions_plan_20261217.md)。均独立于主模型默认推理。 |

### 如何读结果

- 用 `scripts/score.py` 时为 `for_next` 显式指定同一数据集的几何清单。主 Dice 在每例内仅统计 GT 出现的前景类，`dice_union_present` 还计入仅预测出现的类别。距离使用核实后的三轴间距。历史片内轮廓率单列。
- `evaluation/last_valid_offset_linear/` 下的 `overall.csv`、`per_case.csv` 和 `paired.csv` 分别记录总体、逐例和组间差。主差值方向为 `arm_b − arm_a`，报告区间时检查无定义项。学生结果和旧最近邻结果各在独立目录，详见[评分说明](AGENTS.md#已完成训练的完整评分与配对比较)。
- `summary.json`、`comparison.json` 来自训练日志。不同放大方式之间的差值留空，统一用 V7 重评后再比较。指标和配对定义见 [scoring.py](levelkey/evaluation/scoring.py)。
- 完整的 CPU 合成数据测试运行 `python -m pytest -q tests`。正式训练前的冒烟检查只需 `python -m pytest -q tests/test_smoke.py`。

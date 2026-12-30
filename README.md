# LevelKey：SPIDER 脊柱 MRI 半监督分割

> LevelKey: Craniocaudal Position-Keyed Cross-Slice Attention for Semi-Supervised Level-Aware Spine Segmentation in Sagittal MRI

## 介绍

本仓库（`ftp_next`）是研究原型。它用少量有标注的矢状位 T2 切片和更多无标注切片，训练脊柱 MRI 的 20 类 2D 分割模型，再按病例把切片结果重建成 3D 掩膜评估。数据是 SPIDER 腰椎 MRI。

输出标签：`0` 背景，`1–9` 椎体，`10` 椎管，`11–19` 椎间盘。椎体和椎间盘用数据集的相对编号，所以“编号错位”（把 L4 认成 L3）是主要的错误来源之一。

主方法是 **LevelKey**，实验代号 **JOINT-pos-TA**（配置、输出目录和脚本参数都用代号）。它在三片上下文 Mean Teacher（下称 **A**）上并联两个参考分支，一个读同一病例的参考片，一个读前后片；训练时再用冻结 A 的组织类别过滤伪标签（组织锚定，F1）。对照组：

| 代号 | 内容 |
|---|---|
| A | 三片上下文 Mean Teacher，也是参考组用的冻结教师 |
| KV-pos | A + 病例参考片分支 |
| NB-pos | A + 前后片分支 |
| JOINT-pos | A + 两个分支，不带组织锚定（消融） |
| JOINT-pos-TA（LevelKey） | JOINT-pos + 组织锚定 |

新研究的 **JOINT-pos-TA 默认固定病例参考片**，对应旧研究目录里的 `JOINT-pos-TA-K0`。旧目录中的 `JOINT-pos-TA` 使用随机片，复现时按保存的配置区分。种子 42、43、44 在 `for_next` 10% 标注、21 例 valid 上的 3D Dice 为固定片 85.01 ± 0.90%、随机片 84.55 ± 1.27%、单片 MT 83.54 ± 0.53%（均值 ± 样本标准差）。这里统一评估 `best.pt` 的 teacher1 和 V7，选模用同一验证集，结果偏乐观。[冻结 A 交叉推理](docs/fixed_reference_frozen_a_20261229.md)给出固定片下替换 A 的影响。

加入组织锚定之前、旧数据划分上的结果（开发验证集 21 例，种子 42/43/44，第 6000 步 EMA 教师）：

| 组 | 主 Dice % | union-present Dice % | 严重错号次数（63 次病例预测中） |
|---|---|---|---|
| A | 79.752 | 76.816 | 5 |
| KV-pos | 80.200 | 78.398 | 3 |
| NB-pos | 80.439 | 78.389 | 2 |
| JOINT-pos | 80.898 | 79.194 | 0 |

这些数字有两个限制。第一，没有读 test。第二，JOINT 相对单分支的均值增益几乎全部来自 SPIDER_126 一例的错号修复：去掉这一例，JOINT − NB-pos 为 −0.12pp，区间 [−0.35, +0.07]。严重错号指一次病例预测的条件错号率超过 5%。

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

## TODO

当前重点是整体效果（2026-12-09 决定）；稳定性的后续验证暂缓。

**效果**

- [ ] **编号。** B1 标尺校正伪标签已实现（`run_pseudo_ruler.py`）。在 `for_next` 10% 标注上 +0.87pp 不显著，修好 SPIDER_160/170，却在三次运行里都让 155/187 变差，没过预设门槛，暂不叠加到 JOINT-pos-TA。`tools/ruler_audit.py` 用来检查标尺本身对不对。零训练的体积级编号解码（“最靠尾侧的腰椎为 1”）还没做。
- [ ] **边界细节。** V7（`offset_linear`）已固定为训练期验证、评分和推理的口径。`for_next` 10% 标注上 JOINT-pos-TA 为 85.77，224 往返上限 94.91；自身边界丢 5.76 点，其中背景→椎间盘外扩 2.63（18/21 例偏大，约 +0.18 mm），低对比度边缘占 52%，训练中没有越训越胖；背景系数留一法只有 +0.06，不确定点上限 +7.46。`tools/edge_refiner.py`：冻结 JOINT-pos-TA，在它的组织边缘 ±2 mm 带内用原生分辨率图像重判组织，层号沿用原预测，只用本预算的有标注病例（扰动 GT）训练；`--neighbours` 加读 i±1 原生切片。预设判读：配对 Δ ≥ +0.5 且区间 > 0、背景→椎间盘下降则保留；否则考虑 384 重训（上限 98.81）。2026-12-11 结果：edge 85.77 → 86.65（+0.88 [+0.61, +1.17]，19/21 例变好，椎间盘 +1.78）；i±1 没有额外收益（+0.04 [−0.06, +0.13]）；但 HD95 3.93 → 4.19、错号率 0.54% → 0.66%。背景→椎间盘 2.63 → 1.47，两条预设都通过，保留细化头。层号规则改为默认 `component`（`+edge-cc`，只继承连通的原预测层号）：86.72（+0.96 [+0.69, +1.24]），比最近规则多 +0.08 [+0.04, +0.12]，跨间隙碎块 532 → 16；剩余代价 HD95 +0.20 mm [+0.07, +0.37]、条件错号率 +0.14 个百分点，ASSD 持平。待办：`--ceiling` 看细化头能否越过 224 上限（≥ 96.86 则暂缓 384 重训）；整块删除统计；测试集与另一种子复现。
- [x] **[椎间盘边界与文本提示实验](docs/disc_boundary_prompts_20261214.md)。** 在 edge-cc 后加纯视觉逐点细化，21 例 valid 的 1 mm 轮廓匹配率从 87.96% 提到 88.38%，主 Dice 从 86.72% 提到 86.87%。加入 BiomedCLIP 分级提示后轮廓匹配率为 88.34%，与打乱病例提示的结果接近。保留为研究工具，默认推理不变。
- [x] **[E1 逐盘等级对齐验证](docs/disc_text_alignment_plan_20261215.md#6-第一批结果)。** 在 10% 标注、seed 42 的 21 例 valid 上，原 TA、正确等级、同节段错排的主 Dice 分别为 85.768%、85.550%、85.810%。正确等级组相对原 TA 的椎间盘 1 mm 轮廓匹配率下降 0.488 个百分点。第一批未通过，按计划停止，未训练医学短句组。
- [ ] **缺失的对照。** 把冻结 A 的概率直接拼到输入的级联模型（最关键），以及同计算量的两个 A 集成。如果它们与 JOINT-pos-TA 持平，参考分支只能算消融。
- [ ] **错号的证据面太窄。** 旧划分上 A 的 5 次严重错号全部来自 SPIDER_126 和 SPIDER_170 两个病人，需要更多种子或更多病例确认。
- [x] **教师生成文本模块（已停）。** 冻结 A 写整卷层级摘要，注入 CRF 之后的 stride 16/8。`tools/teacher_summary_gates.py` 在 `for_next` seed 42 10% 标注上全部门槛未过：真值层级集合对 JOINT-pos-TA 主 Dice 的上限 −0.00，真值逐片类别 +0.19，A 的摘要当约束 −0.90（删掉 TA 已检出的顶层），整列错开一节的病例为 0。不做摘要文本，也不做编号参照模块。
- [ ] **test 集。** 主结论都来自 21 例 valid，JOINT-pos-TA 还没有 test 结果。`scripts/score.py` 只评 valid；`scripts/evaluate.py --split test` 只给 Dice/IoU。

**稳定性（暂缓）**

- [ ] **组织锚定的验证。** 目前只有种子 42、10% 标注一次。还缺：20% 标注（对原研究目录重跑长程入口即补训 JOINT-pos-TA）、种子 43 和第三个种子（加 `--with-no-anchor`，确认无锚版本在新种子上也崩溃）、JOINT-pos-TA 对 MT 的配对 CI。主表用最后一轮；`best.pt` 是在同一验证集上选的，偏乐观。T9（valid 仅 1 例）在 JOINT-pos-TA 的最后一轮仍从第 100 轮的 53.1 降到 27.4。
- [ ] **A-200e 对照**（`--with-a200`）：判断后期崩溃是不是参考分支特有。

**工程**

- [ ] 目录重构只在 CPU 上核对过，CUDA 未核。
- [x] 论文主图按 2b7f39d 的代码重画，新增数据与部署路径面板 (d)：`figures/levelkey_main_20261214/`（2026-12-14）。12-09 版留在 `figures/levelkey_main_20261209/`。
- [x] K2 系列及 RC、DS 已于 2026-12-25 结项。主方法 JOINT-pos-TA 已采用 K0 的选片规则。[整卷结果及归档说明](docs/k2v2_rc_ds_20261225.md)列出各组差值。旧图保留在 `figures/levelkey_k2v2_main_20261224/` 和 `figures/jointpos_main_20261201/`。

对照实验的入口、历史资料和训练产物的保留位置见 [对照实验索引](docs/comparison_experiments.md)。

## 目录结构

```text
levelkey/                    可导入的包（全部实现）
  config.py                    实验配置、旧配置键兼容
  paths.py                     配置里 ${变量} 的展开
  utils.py                     JSON 读写、文件哈希、随机种子、设备选择
  data/
    dataset.py                   PNG 切片数据集、标注优先采样、训练划分
    volume.py                    2D → 3D 整卷重建、Dice/IoU 计数、病例聚合
    geometry.py                  矢状位几何
    case_context.py              PNG 片序与几何清单核对
    reference_cache.py           冻结 A 的概率缓存、参考片选择
    level_ruler.py               B1：整卷节段标尺（冻结 A 锚定片或全卷多数票）校正伪标签
    tissue_anchor.py             F1：伪标签只保留与冻结 A 组织类别一致的像素
  models/
    unet.py                      U-Net 骨干、Mean Teacher 学生/教师
    slice_context.py             三片共享编码 + 中心残差融合（A）
    reference.py                 位置键参考分支（KV-pos / NB-pos / JOINT-pos / JOINT-pos-TA）
  training/
    engine.py                    训练循环、检查点、续训、源码快照
    losses.py                    监督损失与伪标签损失
    augment.py                   强视图与 CutMix
    reference_step.py            参考组的一步训练（含 B1 标尺、组织锚定）
  inference/
    predictor.py                 新影像整卷分割
    context_cache.py             三片滑窗缓存
    reference.py                 参考模型整卷推理
    profiling.py                 前向计算量统计
  evaluation/
    upsample.py                  224 网格 → 原尺寸（V7 offset_linear；验证、评分、推理共用）
    volumes.py                   训练期整卷验证（选模用的 Dice/IoU）
    numbering.py                 错号指标
    scoring.py                   训练后评分：HD95/ASSD、检出、分组、配对比较
  cli/                         各命令的实现，由 scripts/ 调用
scripts/                     命令行入口
  train.py  build_reference_cache.py  evaluate.py  score.py  predict.py
  run_jointpos_mt_long.py      10%/20% 标注长程研究（MT / A / JOINT-pos-TA；--with-no-anchor 加无锚 JOINT-pos 消融）
  run_pseudo_ruler.py          在长程研究上加跑 B1 臂（A-B1 / JOINT-pos-B1）
  run_pseudo_anchor.py         给只有 JOINT-pos 的旧研究补训 JOINT-pos-TA，并写出两者的对比
  run_disc_alignment.py        按 B、O、O-shuffle 的配对结果决定是否启动医学短句及后续对照
  run_fixed_reference.py       为历史随机片研究补训固定片 K0
  summarize_reference_joint.py 三种子汇总
tools/                       实验分析、预检和辅助模型训练
  prepare_geometry_manifest.py 生成几何清单（data/ 里的清单由它产生）
  resolution_ceiling.py  evaluate_upsampling.py   用真实标签计算分辨率上限，比较上采样方式（A1）
  anchor_diagnostics.py        参考片（锚定片）零训练诊断 Z0–Z5，含 B1 预检
  rare_level_audit.py          T9、T9/T10 稀有节段审计
  case_trajectory.py           指定病例和结构在各次验证中的保持、丢失和去向，用来区分训练波动
  seed_variance.py             跨种子标准差拆到病例和结构，并按预先写定的规则比较 K0 与 JOINT-pos-TA 的种子差异
  cross_source.py              学生种子 × 冻结 A 种子的交叉推理（不训练），区分差异来自推理时的 A 还是学生已学到的内容
  b1_breakdown.py  ruler_audit.py   B1 的配对拆解；B1 标尺与 GT 的对照
  jointpos_stability.py        JOINT-pos 后期崩溃诊断（history / inputs / probe）
  error_decomposition.py       把丢掉的 Dice 拆成错号、整块结构、远处、边界带，并按离参考片的距离分层
  boundary_bias.py             V7 放大后扫背景系数（留一法选系数），检验边界外扩是否只是校准偏差；另报不确定点细化的上限
  boundary_sources.py          边界误差来源：外扩随训练的变化、按界面拆分、毫米偏移、位置与对比度、前后片投票上限
  interface_ledger.py          “背景判成椎间盘”的边界损失按位置分账（两结构之间的窄带、前缘、其他），以及边缘细化上完美选择器的空间；附不用文本的“留缝”规则对照；门槛预先写定，可同时读多个种子
  edit_selector.py             按病例留一训练小选择器，检验“对侧结构”信息能否选对边缘细化的改动（置信度 / 单侧 / 双侧 / 打乱对照）；门槛预先写定
  relation_query.py            双向关系文本查询 + 边缘细化的 6000 步小测试（6 组 × 3 种子，一条命令训练、评估、出报告，可续跑）；门槛预先写定
  grading_gates.py             分级文本解码器的零训练门槛 G1/G2
  disc_prompts.py              椎间盘与背景交界点的视觉特征、分级提示和局部分类器
  train_disc_prompts.py        用标注训练病例训练纯视觉、直接分级、随机编码、文本四组分类器
  evaluate_disc_prompts.py     在已有 edge-cc 验证预测上做配对比较，含病例提示错排对照
  prepare_disc_alignment.py    E1 辅助监督的距离矩阵、训练集分级与错排表、冻结检查点回放和历史梯度裁剪统计
  e1_alignment_checks.py       E1 三组实验的训练轨迹、边界校准与伪标签诊断
  probe_disc_boundary_directions.py   Q21 椎间盘边界两侧的图文差分
  edge_refiner.py              原生分辨率边缘带细化（冻结臂之后；train / evaluate，输出 score.py 格式的 <arm>+<name>[-cc]，并拆分改动体素和新增碎块）
  teacher_summary_gates.py     教师整卷层级摘要的零训练门槛：摘要准确率、掩码 argmax 上限、与 LevelKey 已读信息的冗余
configs/
  reference_joint/seed{42,43,44}/{A,KV-pos,NB-pos,JOINT-pos,JOINT-pos-TA}.yaml
  plans/                       预先写定的判定规则
data/                        几何清单及其审计记录（随仓库提交）
tests/                       CPU 合成数据测试
docs/  figures/              对照实验索引、历史实验依据与论文图源
pyproject.toml  requirements.txt
```

## 启动训练入口

**环境。** 项目记录的环境是 Python 3.10、PyTorch 2.0.1，依赖见 [`requirements.txt`](requirements.txt)。所有脚本都从仓库根目录运行，不需要安装；`pip install -e .` 之后也可以用 `levelkey-train` 等命令或 `python -m levelkey.cli.<命令>`。

**数据与路径。** 新训练统一使用 `for_next` 数据。配置里的路径支持 `${变量}` 和 `${变量:-默认值}`。

| 环境变量 | 作用 | 未设置时 |
|---|---|---|
| `SPIDER_PNG_ROOT` | 同一套 `for_next` 数据在当前机器的 PNG 根目录 | `/data/zhp/dataset_spine_for_next/spider/slice_png_order` |
| `REPO_ROOT` | 仓库目录，用于定位输出、冻结 A 和缓存 | 代码所在的仓库目录 |

```text
<root_path>/<split>/image/SPIDER_<病例号>_<切片索引>_<总片数>.png
<root_path>/<split>/label/SPIDER_<病例号>_<切片索引>_<总片数>.png
<root_path 的同级>/mha/<split>/{image,label}/      整卷评估用的 MHA
<root_path 的同级>/spider_image_geometry_manifest.json
<root_path 的同级>/splits/pct{10,20}.json       长程实验的病例划分
```

**训练。** 每个种子三步，以 seed42 为例：

```bash
python -m pytest -q tests/test_smoke.py        # 正式训练前先跑

# 1. 冻结 A（输出目录就是参考配置里 reference_teacher 所在目录）
python scripts/train.py --config configs/reference_joint/seed42/A.yaml

# 2. 冻结 A 的概率缓存（224² 全池约 8 GB），所有参考组共用，用哪个参考配置建都一样
python scripts/build_reference_cache.py --config configs/reference_joint/seed42/JOINT-pos-TA.yaml

# 3. 主方法 LevelKey（无锚消融 JOINT-pos、KV-pos、NB-pos 换成对应配置）
python scripts/train.py --config configs/reference_joint/seed42/JOINT-pos-TA.yaml

# 中断后续训
python scripts/train.py --resume outputs/reference_joint_for_next/training/seed42/JOINT-pos-TA/last.pt

# 10%/20% 标注的长程研究（依次跑 MT、A、缓存、JOINT-pos-TA；重跑同一命令即续训）
# --with-no-anchor 再加无锚 JOINT-pos 消融，--with-a200 再加 200 轮的 A 对照
# 新目录默认固定片。复现随机片时在新目录加 --reference-sampling random。
# 已有预算沿用保存的选片设置，缺少 reference_sampling 的旧配置仍按 random 读取。
python scripts/run_jointpos_mt_long.py --output-dir outputs/jointpos_mt_long_200e_seed42_for_next

# B1（实验性，未叠加到主方法）：在长程研究上加跑标尺校正伪标签的臂（复用该预算的 A/last.pt 与 cache，与同预算的 A / JOINT-pos 配对比较）
python scripts/run_pseudo_ruler.py --study outputs/jointpos_mt_long_200e_seed42_for_next --budget 10 --arm A [--ruler volume] [--sigma 4]

# 给只有 JOINT-pos 的旧研究补训 JOINT-pos-TA（与同预算 JOINT-pos 配对比较；for_next 研究直接重跑长程入口即可）
python scripts/run_pseudo_anchor.py --study <长程研究目录> --budget 10 [--checkpoint-every 1720]
```

- 输出目录非空时拒绝启动，日志不要写进训练输出目录。
- 续训会核对源码哈希，训练期间不要 `git pull`。
- 参考臂使用 `outputs/reference_joint_for_next` 下同种子的 A 和缓存，缓存记录 A 的文件哈希。
- `scripts/train.py --smoke-test` 跑 8 步加一次整卷验证；不带 `--config` 时读 seed42 的 JOINT-pos-TA 配置。

## 测试评估入口

**测试**（CPU、合成数据，不覆盖 CUDA 和真实数据）：

```bash
python -m pytest -q tests                      # 全部
python -m pytest -q tests/test_smoke.py        # 正式训练前
```

- `test_smoke.py`：加载全部配置；A、KV-pos、NB-pos、JOINT-pos、JOINT-pos-TA 在 32×32 合成数据上训 1 步、暂停、续训到第 2 步并做一次整卷验证。
- `test_data_and_scoring.py`：无标注样本不打开掩膜、train/test 隔离、缓存的教师哈希、手算的 Dice、病例聚合和编号映射。
- `test_config_compat.py`：旧配置和旧检查点里已删除方案的键。
- `test_pseudo_ruler.py`：B1 标尺拟合、校正公式（组织概率不变、非作用像素逐位不变）、标尺字段与目标同一仿射，A / JOINT-pos × anchor / volume 训练启动与续训。
- `test_pseudo_anchor.py`：组织锚定只比组织不比节段、CutMix 搬运、带与不带保留掩膜的损失、A 组织随目标片同一仿射、训练启动与续训；JOINT-pos-TA.yaml 与 JOINT-pos.yaml 只差锚定开关；长程入口默认训练 JOINT-pos-TA，且配置与 `run_pseudo_anchor.py` 写出的一致。

**评估：**

```bash
# 单个检查点的整卷 Dice / IoU（与训练期验证相同；默认 valid，test 要显式写 --split test）
python scripts/evaluate.py --checkpoint outputs/reference_joint_for_next/training/seed42/JOINT-pos-TA/last.pt --network teacher1

# 研究目录下所有完成的 run 的完整评分（valid）
python scripts/score.py --output-dir outputs/jointpos_mt_long_200e_seed42_for_next \
  --geometry-manifest /data/zhp/dataset_spine_for_next/spider/spider_image_geometry_manifest.json

# 分割一份新的 3D MHA / NIfTI；冻结 A 移动过位置时加 --reference-teacher
python scripts/predict.py --checkpoint <JOINT-pos-TA last.pt> --input /path/to/spine.mha --output outputs/pred.mha
```

- **主 Dice**：先在病例内对 GT 中出现的前景类取平均，再对病例等权平均。`union-present` 还计入预测出但 GT 中没有的前景类。背景不计分。
- **`scripts/score.py`** 的指标定义在 [`levelkey/evaluation/scoring.py`](levelkey/evaluation/scoring.py) 的 `POLICY`：Dice、IoU（体素计数必须与训练日志一致）、HD95（MedPy 合并写法，另附 MONAI 写法）、双向 ASSD、漏检惩罚版距离、检出率、椎体/椎管/椎间盘分组、错号、224 往返上限，以及组间配对差（bootstrap 95% CI）。默认 `--upsample offset_linear`（上面的 V7 口径），结果写在 `<研究目录>/evaluation/<检查点>_valid_offset_linear/`；`--upsample nearest` 写在 `<检查点>_valid/`。体素计数按训练日志自己记录的方式核对（旧日志按最近邻），所以新旧 run 都能用任一方式评分。训练日志里的 Dice 只在同一口径的 run 之间可比；跨 12-11 前后的 run 比较一律用 `score.py`。

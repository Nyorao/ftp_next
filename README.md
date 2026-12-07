# LevelKey：SPIDER 脊柱 MRI 半监督分割

> LevelKey: Craniocaudal Position-Keyed Cross-Slice Attention for Semi-Supervised Level-Aware Spine Segmentation in Sagittal MRI

本仓库（`ftp_next`）是研究原型。它用有限的矢状位切片标注和额外的无标注切片，训练脊柱 MRI 的 **20 类 2D 分割模型**，再按整卷重建 3D 掩膜。当前主方法是 **LevelKey**，实验代号 **JOINT-pos**（配置、输出目录、脚本参数和图中都用这个代号，下文也沿用）：在三片上下文 Mean Teacher（下称 A）的 stride 8/16 特征上，并联两个位置键参考分支，一个读同病例参考片（KV-pos），一个读前后片 i−1/i+1（NB-pos）。

输出标签：`0` 背景，`1–9` 椎体，`10` 椎管，`11–19` 椎间盘。椎体和椎间盘使用数据集的相对编号。

## 先看缺陷

1. **结果只来自开发验证集（21 例），没有读 test。** 三种子、第 6000 步 EMA 教师（用户回传，见[合并实验说明 §0](docs/reference_merge_20261201.md)）。严重错号指一次病例预测的条件错号率超过 5%：

   | 组 | 主 Dice % | union-present % | 严重错号次数（63 次病例预测中） |
   |---|---|---|---|
   | A | 79.752 | 76.816 | 5 |
   | KV-pos | 80.200 | 78.398 | 3 |
   | NB-pos | 80.439 | 78.389 | 2 |
   | JOINT-pos | 80.898 | 79.194 | 0 |

2. **JOINT 相对单分支的均值增益几乎全部来自 SPIDER_126 一例的错号修复。** 去掉这一例，JOINT − NB-pos 为 −0.12pp，区间 [−0.35, +0.07]。能说的是“严重错号更少”，而这条证据也只依赖 1–2 个病人。
3. **容量没有对照。** 每个参考分支 +610,994 参数（+10.74%），JOINT +21.48%。其中每个分支有 66,560 个参数（`key`、`key_norm`）从不影响输出，见[位置键](#位置键注意力)。同容量的单分支合并版（MERGE-pos）输给了 JOINT，但它同时改了“独立分支”和“容量”两件事。
4. **部署需要两套权重：** 冻结的 A 先预测整卷，参考模型再分割。
5. **实验结果不在仓库中。** `outputs/` 被 `.gitignore` 排除。冻结 A 的权重和参考缓存要在集群上另外同步或重新生成。

## 2026-12-07 目录重构

代码按标准训练项目重新组织：所有实现放进可导入的包 `levelkey/`（原 `freqssl/` 与根目录的 `spider_volume.py`），命令行入口放进 `scripts/`，一次性的数据审计和诊断脚本放进 `tools/`，配置路径去掉 `v3/`。只搬移文件、改导入和路径，训练、评估、推理逻辑不变。

| 原位置 | 新位置 |
|---|---|
| `train.py`、`evaluate.py`、`predict_spine.py`、`score.py` | `scripts/train.py`、`scripts/evaluate.py`、`scripts/predict.py`、`scripts/score.py`（实现在 `levelkey/cli/`） |
| `experiments/build_reference_cache.py` | `scripts/build_reference_cache.py`（实现 `levelkey/cli/build_cache.py`） |
| `experiments/run_jointpos_mt_long.py`、`summarize_reference_joint.py` | `scripts/` 同名文件 |
| `experiments/` 其余脚本（审计、诊断、分辨率上限、上采样对比、几何清单） | `tools/` 同名文件 |
| `configs/v3/reference_joint/seed*/` | `configs/reference_joint/seed*/` |
| `freqssl/config.py`、`paths.py` | `levelkey/config.py`、`levelkey/paths.py` |
| `freqssl/data.py`、`geometry.py`、`case_context.py`、`reference_data.py`、`spider_volume.py` | `levelkey/data/dataset.py`、`geometry.py`、`case_context.py`、`reference_cache.py`、`volume.py` |
| `freqssl/models.py`、`slice_context.py`、`reference_conditioning.py` | `levelkey/models/unet.py`、`slice_context.py`、`reference.py` |
| `freqssl/engine.py`、`objectives.py`、`augment.py`、`reference_training.py` | `levelkey/training/engine.py`、`losses.py`、`augment.py`、`reference_step.py` |
| `freqssl/inference.py`、`context_cache.py`、`reference_inference.py` | `levelkey/inference/predictor.py`、`context_cache.py`、`reference.py` |
| `freqssl/evaluation.py`、`reference_metrics.py` | `levelkey/evaluation/volumes.py`、`numbering.py`（计算量统计移到 `levelkey/inference/profiling.py`） |
| `score.py` 的指标部分 | `levelkey/evaluation/scoring.py` |
| `write_json`、`file_hash`、`seed_everything` 等重复的小函数 | `levelkey/utils.py`（各处统一引用） |
| `tests/smoketest.py`、根目录 `conftest.py`、`pytest.ini` | `tests/test_smoke.py`；pytest 设置在 `pyproject.toml` |

核对方法同 12-02：同一份合成数据上 A、KV-pos、NB-pos、JOINT-pos 各训 4 步，重构前（提交 `7eadc94`）后的每步 loss、验证结果、全部模型与优化器张量、RNG、参考缓存、`evaluate`、`predict`、`score` 输出逐位相同；新代码读取旧代码写出的检查点，评估和推理结果也相同。28 个测试全部通过。只在 CPU 上核对。

兼容性：已有检查点、参考缓存、YAML 内容和输出目录都不用改。重构前开始、尚未完成的训练不能用新代码续训（续训时按文件路径核对源码哈希，路径变了就会拒绝），请检出开始该 run 时的提交续训（重构前最后一个提交是 `7eadc94`，例如 `git worktree add ../ftp_next_7eadc94 7eadc94`）。`docs/` 和 `figures/*/README.md` 中的 `freqssl/...` 路径和行号对应重构前的代码，按上表找新位置。

## 2026-12-02 整理

`main` 和 `claud_research` 只保留 JOINT-pos 主线：A、KV-pos、NB-pos、JOINT-pos 的训练、缓存、评估、推理和汇总。以下内容已删除，代码在整理前的提交 **`0061779`** 上（标签 `pre-jointpos-cleanup-20261202` 指向它；用 `git checkout 0061779 -- <路径>` 取回）：

- 历史 FTP v2（`trainer.py`、`dataset.py`、`config.py`、`losses.py`、`model/`、`prompt_teacher/`）。
- 频率双学生与其他双学生方法、OAR 序数分支、N7 等文本分支、提示教师、病例上下文 B/C。
- 参考条件 v2 的行先验 P1、图像键 KV、固定参考、GT 课程、循环一致性变体（KV-pos 保留）。
- 这些方案的配置、55 个实验脚本和 2 份实验协议说明。

整理不改变保留部分的训练和推理。核对方法：用同一份合成数据，A、KV-pos、NB-pos、JOINT-pos 各训 4 步（第 2、4 步各做一次整卷验证），整理前后每步 loss、验证结果、每个模型参数和优化器状态张量、RNG 状态、参考缓存、`evaluate.py` 和 `predict_spine.py` 的输出全部逐位相同。整理前写出的检查点仍能被新代码加载，评估和推理结果与旧代码相同。这些核对只在 CPU 上做过，CUDA 未核。

旧检查点和旧 YAML 中已删除方案的开关（如 `internal_text`、`reference_gt`）只有在“关闭”取值时才能加载，被删方案的参数直接忽略（[`ExperimentConfig.from_dict`](levelkey/config.py)）。用旧代码开始的训练不能用新代码续训（源码哈希不同），请在它自己的 `sources/` 快照里续训。

## 路径配置（换机器或上集群）

配置文件中的路径支持 `${变量}` 和 `${变量:-默认值}`，由 [`levelkey/paths.py`](levelkey/paths.py) 在读取配置时展开。

| 环境变量 | 作用 | 未设置时的值 |
| --- | --- | --- |
| `SPIDER_PNG_ROOT` | 所有配置的 `root_path`（SPIDER PNG 根目录） | `/data/zhp/dateset_spine copy/spider/slice_png_order` |
| `REPO_ROOT` | 仓库内的 `data/`、`outputs/` 路径（几何清单、冻结 A、缓存） | 当前代码所在的仓库目录 |

在集群上一般只需要 `export SPIDER_PNG_ROOT=/cluster/path/to/slice_png_order`。引用了未设置又没有默认值的变量会直接报错。检查点里保存的是展开后的路径，评估时换了数据位置可用 `scripts/evaluate.py --root-path` 覆盖。

## 目录结构

```text
levelkey/                    可导入的包（全部实现）
  config.py  paths.py  utils.py    配置与旧键兼容、${变量} 展开、JSON/哈希/随机种子等公用函数
  data/                      数据
    dataset.py                 PNG 切片数据集、标注优先采样、训练划分
    volume.py                  2D→3D 整卷重建、Dice/IoU 计数、病例聚合
    geometry.py  case_context.py   矢状位几何、PNG 片序与几何清单核对
    reference_cache.py         冻结 A 的概率缓存与参考片采样
  models/                    模型
    unet.py                    U-Net 骨干与 Mean Teacher 学生/教师
    slice_context.py           三片共享编码 + 中心残差融合（A）
    reference.py               位置键参考分支（KV-pos / NB-pos / JOINT-pos）
  training/                  训练
    engine.py                  训练循环、检查点、续训与源码快照
    losses.py  augment.py      监督与伪标签损失；强视图与 CutMix
    reference_step.py          参考组的一步训练
  inference/                 推理
    predictor.py               新影像整卷分割
    context_cache.py  reference.py  三片滑窗缓存；参考模型整卷推理
    profiling.py               前向计算量统计
  evaluation/                评估
    volumes.py                 训练期整卷验证（选模用的 Dice/IoU）
    numbering.py               错号指标
    scoring.py                 训练后评分：HD95/ASSD、检出、分组、配对比较
  cli/                       各命令的实现（scripts/ 调用它们）
scripts/                     命令行入口：train、build_reference_cache、evaluate、score、predict、长程实验与三种子汇总
tools/                       一次性的数据审计、几何清单、分辨率上限、上采样对比、并集下降诊断
configs/reference_joint/seed{42,43,44}/   A、KV-pos、NB-pos、JOINT-pos
configs/plans/               预先写定的判定规则
data/                        几何清单及其审计记录（随仓库提交）
tests/                       CPU 合成数据测试
docs/  figures/              按日期记录的设计与结论；论文主图
pyproject.toml  requirements.txt   依赖与 pytest 设置（可选 pip install -e .）
```

所有脚本都从仓库根目录直接运行，无需安装；`pip install -e .` 之后也可以用 `levelkey-train`、`levelkey-score` 等命令或 `python -m levelkey.cli.<命令>`。

## 环境与数据

项目记录的环境是 Python 3.10、PyTorch 2.0.1，依赖见 [`requirements.txt`](requirements.txt)。数据目录：

```text
<root_path>/<split>/image/SPIDER_<病例号>_<切片索引>_<总片数>.png
<root_path>/<split>/label/SPIDER_<病例号>_<切片索引>_<总片数>.png
<root_path 的同级>/mha/<split>/{image,label}/      整卷评估用的 MHA
```

train、valid、test 在病例层面互斥。标注预算按切片计算（排序后前 1496 张），标注池和无标注池可以共享病例。三片输入要求每个入选病例都有完整片序。

## 流程

每个种子三步：训练冻结的 A → 用 A 建概率缓存 → 训练参考模型。以 seed42 为例：

```bash
python -m pytest -q tests/test_smoke.py         # 正式训练前的检查（AGENTS.md）

# 1. 冻结 A。输出目录就是参考配置里 reference_teacher 所在目录；目录非空时拒绝启动，已有的 A 不会被覆盖
python scripts/train.py --config configs/reference_joint/seed42/A.yaml

# 2. 冻结 A 的概率缓存（224² 全池约 8 GB），KV-pos/NB-pos/JOINT-pos 共用
python scripts/build_reference_cache.py --config configs/reference_joint/seed42/JOINT-pos.yaml

# 3. 参考模型
python scripts/train.py --config configs/reference_joint/seed42/JOINT-pos.yaml
python scripts/train.py --resume outputs/reference_joint_20261127/training/seed42/JOINT-pos/last.pt   # 中断后续训

# 4. 汇总三种子（第 6000 步 teacher1，判定规则见 configs/plans/reference_joint_20261127.yaml）
python scripts/summarize_reference_joint.py

# 整卷评估（默认 valid；test 必须显式写 --split test）
python scripts/evaluate.py --checkpoint outputs/reference_joint_20261127/training/seed42/JOINT-pos/last.pt --network teacher1

# 训练结束后的完整评分（四指标 + 每类 + 检出 + 错号 + 配对比较；valid）
python scripts/score.py --output-dir outputs/jointpos_mt_long_200e_seed42 [--checkpoint best]

# 分割一份新的 3D MHA / NIfTI；参考模型会按配置找到冻结 A，移动过位置时传 --reference-teacher
python scripts/predict.py --checkpoint <JOINT-pos last.pt> --input /path/to/spine.mha --output outputs/pred.mha
```

- seed42 的参考配置固定了原 A 的文件哈希。重新训练的 A 哈希不同，需要把参考配置里的 `reference_teacher_sha256` 清空。seed43/44 本来就没有固定哈希，缓存清单会记录实际哈希。
- `scripts/train.py` 不带 `--config` 时读取 seed42 的 JOINT-pos 配置。`--smoke-test` 跑 8 步加一次完整验证。
- 日志不要写进训练输出目录（目录非空会拒绝启动）。训练期间不要 `git pull`，续训会核对源码哈希。

## 模型

### 骨干与 A

从零训练的单通道 2D U-Net（[`levelkey/models/unet.py`](levelkey/models/unet.py)）：编码器每级两组 `3×3 Conv → GroupNorm → LeakyReLU`，四次 `2×2 MaxPool`；解码器最近邻上采样、卷积投影和跳接。224²、基础宽度 32 时 E0–E4 为 `32×224²`、`64×112²`、`128×56²`、`256×28²`、`256×14²`。

A（`slice_context: adaptive`，[`levelkey/models/slice_context.py`](levelkey/models/slice_context.py)）每个样本取同一病例的 `[i−1, i, i+1]`，首尾复制最近片，三片过同一编码器。E0/E1 只取中心片，E2/E3/E4 各做一次中心残差融合（CRF）：

```text
F_out = F_center + gamma * (sum_j(w_j * F_j) - F_center)
```

`w_j` 由 `1×1 Conv(3C,3)` 加沿切片维 softmax 得到，`gamma` 每级一个、初值 0。之后只解码中心片。

### 参考分支

实现见 [`levelkey/models/reference.py`](levelkey/models/reference.py)。在 CRF 后的 stride 8（E3）和 stride 16（E4）特征 `F` 上加残差：

```text
F_out = F + tanh(g_case) · Conv1x1(Attn_case) + tanh(g_nb) · Conv1x1(Attn_nb)
```

| 组 | `reference_sources` | 分支 |
|---|---|---|
| KV-pos | `case` | 只有病例分支 |
| NB-pos | `neighbors` | 只有前后片分支 |
| JOINT-pos | `case_neighbors` | 两个分支都有，各自独立的掩膜编码器、注意力和门 |

- **病例参考片。** 训练时从“冻结 A 预测前景面积 > 0 且 ≥ 本病例最大值 10%”的片中随机抽一张（尽量排除目标片）；评估和部署时取冻结 A 预测椎管面积最大的片，并列取靠近中点者。
- **前后片。** i−1 和 i+1 两张，按 AP 方向拼成一个 key 集合、共用一个 softmax。病例两端缺的那一侧有效性为 0，不复制目标片。
- **V** 由各分支自己的 `MaskEncoder` 从“参考原图 + 冻结 A 的 20 类概率”得到。冻结 A 的概率来自缓存（训练、验证）或现场预测（部署），以 FP16 往返保存。
- 每个分支 4 头、128 维，窗口 stride 8 为 ±2 行、stride 16 为 ±1 行；门零初始化，所以初始输出与 A 相同。
- **CutMix。** 混入区域使用供体样本自己的参考残差。

#### 位置键注意力

K 只有 SI 坐标的正弦位置编码，不读参考片外观。因此注意力权重只取决于查询内容和 SI 坐标差，同一 SI 高度上所有 AP 位置权重相同：分支实际是“按 SI 高度汇总参考掩膜特征”。前后片两张的 key 完全相同，等价于两张 V 的加权平均。

病例分支保留了原实现的 `key(key_norm(参考特征)) * 0 + PE`：结果与只用 PE 相同，但 `key`、`key_norm` 的参数会收到全零梯度，AdamW 的权重衰减仍作用在它们上；前后片分支也建了这两个层，只是从不调用。删掉它们会改变初始化随机流和检查点键名，所以保留。它们每个分支 66,560 个参数，计入了上面的参数量。

### 一次训练迭代

入口：`scripts/train.py → levelkey.cli.train.main() → levelkey.training.engine.run_experiment()`；A 用 `engine.train_step()`，参考组用 [`reference_step.train_reference_step()`](levelkey/training/reference_step.py)。batch 为 4 张标注 + 4 张无标注。

1. **取样。** 读取 PNG，影像双线性、标签最近邻缩放，三片与参考片、前后片及其概率共用同一个空间增强，再逐片标准化。无标注片的标签为 `-100`，不打开标注文件。
2. **教师。** EMA 教师在无梯度下处理无标注样本（参考组同时给它未扰动的参考），输出 softmax 概率。
3. **学生强视图。** 加增益与噪声（参考图、前后片各自独立的随机流），无标注部分按概率做 CutMix，影像和教师概率使用相同的供体和矩形。
4. **损失**（[`levelkey/training/losses.py`](levelkey/training/losses.py)）。标注片 `0.5 × CE + 0.5 × soft Dice`。无标注片用教师 argmax 硬伪标签，前景置信阈值 0.80、背景 0.95，接受的背景像素权重 0.25；权重在 600 步预热后经 1200 步线性升到 1。
5. **更新。** 只对学生反传，梯度裁剪 12，AdamW 后更新 EMA 教师（首次直接复制，之后衰减升到 0.99）。

## 推理与评估

- **分割新影像**（[`scripts/predict.py`](scripts/predict.py)，核心在 [`levelkey/inference/predictor.py`](levelkey/inference/predictor.py)）：按影像头或与体素哈希绑定的几何清单确定矢状位；每片复现训练 PNG 的灰度量化，再缩放、标准化；整卷滑窗缓存，每片只编码一次；参考模型先用冻结 A 预测整卷再分割。输出保留 spacing/origin/direction 的 `uint8` MHA 和同名 JSON 记录。推理用 FP32。
- **有标注数据评分**（[`scripts/evaluate.py`](scripts/evaluate.py)，核心在 [`levelkey/evaluation/volumes.py`](levelkey/evaluation/volumes.py)）：按完整病例重建 3D 掩膜，计算 Dice 和 IoU，与训练期验证相同。主 Dice 先在病例内对 GT 中出现的前景类取平均，再对病例等权平均；`dice_union_present` 还计入被预测出但 GT 中没有的前景类。错号指标见 [`levelkey/evaluation/numbering.py`](levelkey/evaluation/numbering.py)。
- **训练后完整评分**（[`scripts/score.py`](scripts/score.py)，指标定义在 [`levelkey/evaluation/scoring.py`](levelkey/evaluation/scoring.py) 的 `POLICY`）：自动找到研究目录下所有完成的 run，体素计数必须与训练日志一致；输出 Dice、IoU、HD95（MedPy 合并写法，另附 MONAI 写法）、双向 ASSD、漏检惩罚版距离、检出率、椎体/椎管/椎间盘分组、错号、224 往返上限和臂间配对差（bootstrap 95% CI）。背景不计分。`--checkpoint best` 是在同一验证集上选出的，偏乐观。

## 测试

```bash
python -m pytest -q tests                          # 全部
python -m pytest -q tests/test_smoke.py             # 正式训练前
```

- [`tests/test_smoke.py`](tests/test_smoke.py)：加载全部配置；用合成 32×32 数据让 seed42 的 A、KV-pos、NB-pos、JOINT-pos 从第 1 步暂停、续训到第 2 步并完成一次整卷验证（参考组先训 1 步 A 并建缓存）。
- [`tests/test_data_and_scoring.py`](tests/test_data_and_scoring.py)：无标注样本不打开掩膜、train/test 隔离、缓存的教师哈希、手算的 Dice、病例聚合和编号映射。
- [`tests/test_config_compat.py`](tests/test_config_compat.py)：旧配置和检查点中已删除方案的键。

这些测试只用 CPU 和合成数据，不覆盖 CUDA 和真实数据，也不说明分割质量。CI 见 [`.github/workflows/tests.yml`](.github/workflows/tests.yml)。

## 文档索引

- 总结：[docs 目录总结（12-01）](docs/docs_summary_20261201.md)，含 11-12 之前已删文档的结论和取回方法。
- 参考分支：[KV-pos 的来源（参考条件 v2）](docs/reference_conditioning_20261125.md)、[前后片 + 病例参考片联合（JOINT-pos）](docs/reference_joint_20261127.md)、[合并为单分支（MERGE-pos，未采用）](docs/reference_merge_20261201.md)、[文献新颖性核查](docs/reference_novelty_20261201.md)
- 规划：[下一步模块](docs/next_modules_20261202.md)、[历史方向排序](docs/history_directions_20261201.md)、[创新路线图](docs/innovation_roadmap_20261127.md)、[ContextUNet 多源与少标注](docs/contextunet_multisource_lowlabel_20261130.md)、[两个新模块 TODO](docs/todo_two_modules_20261127.md)
- 更早的方案（N7 文本、病例上下文 B/C）：[N7 架构与损失调研](docs/architecture_and_loss_research_20261112.md)、[病例参考片](docs/case_reference_20261112.md)、[补充实验](docs/case_reference_followup_20261116.md)。这些文档提到的代码已删除，在提交 `0061779` 上。
- 主图：[`figures/jointpos_main_20261201/`](figures/jointpos_main_20261201)。

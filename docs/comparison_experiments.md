# JOINT-pos-TA 对照实验索引

新研究的 LevelKey 主方法为固定参考片 JOINT-pos-TA。后续训练、数据路径及评估口径见 [AGENTS.md](../AGENTS.md)。

[外部对比模型调研](comparison_models_20261228.md)列出首轮复现建议、PromptFix 的提示来源、SSHSNet 的划分调整和 10% 标注下三种子末步结果。

[12 月 9 日至 22 日双周总结](experiment_summary_20261223.md)汇总了统一 V7 评分后的长程对照、边界细化、分级提示与行内语义实验，并补入 12 月 23 日上午的 K0 末步结果和当时的 K2 进度。

| 保留的对照 | 用途 | 入口 |
| --- | --- | --- |
| MT、A | 单片与三片上下文基线，冻结 A 同时供参考臂建缓存 | [长程入口](../scripts/run_jointpos_mt_long.py)，用 `--with-a200` 加同训练长度的 A |
| JOINT-pos | 关闭组织锚定，检验 F1 的作用 | 长程入口加 `--with-no-anchor` |
| KV-pos、NB-pos | 分别验证病例参考片和前后邻片 | [各种子训练配置](../configs/reference_joint/) |
| A-B1 | 节段标尺校正伪标签的实验对照 | [B1 训练](../scripts/run_pseudo_ruler.py) · [配对拆解](../tools/b1_breakdown.py) · [标尺审计](../tools/ruler_audit.py) |

整卷结果和配对区间由 [score.py](../scripts/score.py) 输出。查看单例逐类训练轨迹用 [case_trajectory.py](../tools/case_trajectory.py)，复核冻结 A 的参考片用 [anchor_diagnostics.py](../tools/anchor_diagnostics.py)。[分辨率上限](../tools/resolution_ceiling.py)和[放大方式对照](../tools/evaluate_upsampling.py)保留独立的复核入口。

[行内组织语义实验](row_semantics_plan_20261221.md#7-空间关系监督对齐)在 17 例训练病例中将 T3 相对 T1 的组织检索覆盖率差值从 −0.310 提高到 +2.874 个百分点。K2、K2-A、K2-B 的末步主 Dice 均低于[固定参考片 K0](../scripts/run_fixed_reference.py)。[结项记录](k2v2_rc_ds_20261225.md)汇总 K2 系列和 RC、DS 的配对评分。这些实验已于 2026-12-25 关闭。

## 当前三种子结果

SPIDER `for_next` 的 10% 标注实验使用同一批 17 例标注病例和 21 例验证病例。汇总来自种子 42、43、44 各自的 `teacher1`。V7 将 224 网格的概率放大，恢复切片顺序和方向后在原始 3D 体积上评分，距离使用几何清单的三轴间距。对同一病例跨种子平均配对差后，重采样 21 个病例。表中标准差为种子间的样本标准差。

| 历史 run | 训练选片 | 末步 Dice % | 同集选模 best Dice % | 末步 HD95 mm | 末步条件错号率 % | 严重错号例数 42 / 43 / 44 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MT | 无 | 82.74 ± 0.59 | 83.54 ± 0.53 | 7.81 | 3.22 | 4 / 3 / 3 |
| JOINT-pos-TA | 随机 | 84.00 ± 1.53 | 84.55 ± 1.27 | 7.78 | 2.20 | 1 / 3 / 4 |
| JOINT-pos-TA-K0 | 固定 | **84.49 ± 1.28** | 85.01 ± 0.90 | 6.32 | 1.71 | 1 / 2 / 5 |

以末步 `last.pt` 为主。`best.pt` 由同一验证集选出。严重错号指单例条件错号率超过 5%。各种子重复评估同一批病例。以下差值均为 Dice 百分点。

| 末步比较 | 平均差 | 病例 bootstrap 95% 区间 | 三种子 t 区间 | 提高 / 下降 | 病例中位差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 固定片 − MT | +1.74 | [+0.45, +3.35] | [−2.55, +6.04] | 17 / 4 | +0.77 |
| 固定片 − 随机片 | +0.48 | [−0.22, +1.43] | [−0.46, +1.43] | 9 / 12 | −0.04 |
| 随机片 − MT | +1.26 | [−0.04, +2.82] | [−3.47, +5.99] | 14 / 7 | +0.87 |

固定片相对随机片在三个种子下均值分别增加 0.186、0.35、0.91 个百分点。病例间差异较大，尚不能认定为普遍改善。种子数只有三个，种子区间较宽。固定片与随机片均有组织锚定，估计锚定本身的贡献仍需与相同选片策略的 JOINT-pos 配对。

本机报告在 `outputs/project_review_20261229_2suTj1/`。`last/report.md` 和 `best/report.md` 分开存放，`fixed_check.json` 记录逐种子的几何和计数核验。三组固定片每组均有 21 例、106,573,414 个体素，补评的是种子 43 和 44 的末步。恢复种子 42 的原研究评分后，可从仓库根目录复算三种子汇总，`PYTHON` 见 [AGENTS.md](../AGENTS.md)。

```bash
"$PYTHON" tools/seed_variance.py \
  --study 42=outputs/jointpos_mt_long_200e_seed42_for_next_20261207 \
  --study 43=outputs/jointpos_mt_long_200e_seed43_for_next_20261225 \
  --study 44=outputs/jointpos_mt_long_200e_seed44_for_next_20261225 \
  --group pct10 --checkpoint last --arms MT JOINT-pos-TA JOINT-pos-TA-K0 \
  --output-dir "$(mktemp -d outputs/seed_check_XXXXXX)"
```

## 实验产物

- 种子 43 和 44 的 10% 研究分别在 `outputs/jointpos_mt_long_200e_seed43_for_next_20261225/` 和 `outputs/jointpos_mt_long_200e_seed44_for_next_20261225/`。
- 2026-12-30 复核时，本机未找到种子 42 的原研究目录 `outputs/jointpos_mt_long_200e_seed42_for_next_20261207/`，其中包括两个预算的冻结 A、验证缓存和 10% 训练概率归档。三种子整卷评分报告仍可查阅。
- 另有部分旧研究目录未在原路径找到。当前可用产物见本机 `outputs/INDEX.md`，缺失路径及原权重校验值见 `outputs/_storage_20261230/inventory_change.md`。
- 原始 `for_next` 数据在 `/data/zhp/dataset_spine_for_next/spider/`。仓库 `data/` 保留旧数据复核、评分和推理所需的几何清单及审计记录。

## 2026-12-30 清理记录

### 第二轮空间清理

本轮清理结束时，本机 `outputs/` 从约 44.76 GiB 降至 32.52 GiB，按文件实际占用计算，硬链接只计一次。清单和校验记录在 `outputs/_storage_20261230/`。下表为当时的记录。后续复核时，另有 83 个权重路径未找到，目录占用约 18.64 GiB，详见[实验产物](#实验产物)。本机产物不随 Git 分发。

| 产物 | 处理与影响 |
| --- | --- |
| 10% 训练概率 | 三个种子各保留一个无损压缩包。42、43、44 分别约 3.37、2.78、3.59 GiB。每包 3,732 份概率和两份元数据，在移除解压副本前逐文件对照 SHA256。原冻结 A、所有验证缓存、E1 模型和验证预测保留。 |
| 重复检查点 | 3 个种子下随机片 TA、固定片 K0 的 `step_17200.pt` 分别链接到同组 `last.pt`，种子 43 随机片 TA 的 `step_15480.pt` 链接到同组 `best.pt`。已逐项比较所有内部数据并验证加载。保留 185 个原路径，178 份独立文件。 |
| 历史输出 | 两套已关闭的 K2 响应缓存有 3,961 对内容相同的文件，改用硬链接，按只读归档使用。删除了 30 份可复算的辅助 CSV、546 份选模中间预测和 63 份选择器特征。现用 V7 评分表、逐病例配对和报告保留。 |

`checkpoint_deltas/manifest.json` 保存上述 7 个阶段文件的原始哈希和恢复来源。PyTorch 文件内部目录名不同，所以链接后的文件哈希会变化。要按原 SHA256 复核时，用同目录的差分文件和清单中 `reference` 指向的文件还原到新路径，命令为 `zstd -d --patch-from="$REFERENCE" "$PATCH" -o "$NEW_FILE"`。原位链接只用于读取，避免向链接写入数据。

`rebuildable.tsv` 记录辅助表和缓存的重建入口。历史最近邻评分表可用 `scripts/score.py --upsample nearest` 配合原研究、检查点及几何清单重建，逐类明细可由原报告脚本重导出。`tools/edit_selector.py` 再次运行时会从已有 K0 和精修器提取特征。复算 `selection/reselect.py` 的临时体积时，使用新的工作目录并保留相对位置的 `inputs.json`，避免已有 `epoch_*.json` 让脚本跳过推理。

### 恢复 10% 训练缓存

目前本机可直接恢复种子 43 和 44 的训练概率。各包包含原始 `train/manifest.json`、`status.json` 和 `probabilities/`。在仓库根目录设置 `STUDY` 为对应种子的研究目录，并在目标盘预留至少 7 GiB。下例为 seed 43，先校验再解到独立目录。若已有 `train/`，先检查其清单，不要覆盖。

```bash
STUDY=outputs/jointpos_mt_long_200e_seed43_for_next_20261225
(
  set -eu
  export PATH="/home/zhp/.conda/envs/mamba/bin:$PATH"
  cd "$STUDY/pct10/cache"
  test ! -e train
  sha256sum -c train.tar.zst.sha256
  tmp=$(mktemp -d .restore.XXXXXX)
  tar --zstd -xf train.tar.zst -C "$tmp"
  test -f "$tmp/train/manifest.json"
  test "$(find "$tmp/train/probabilities" -type f -name '*.npy' | wc -l)" -eq 3732
  mv -T "$tmp/train" train
  rmdir "$tmp"
)
```

### 影响实验解读的修复

- 种子 42 的 K0 旧 `comparison.json` 直接将 V7 固定片分数与最近邻随机片分数相减，误报 +6.693 个百分点。统一用 V7 后，固定片减随机片为 **+0.186**。原回执备份在本机复核目录的 `before/seed42/comparison.json`，原位回执保留两份训练分数、差值留空并给出警告。B1 拆解也默认 V7，`--upsample nearest` 可复核旧报告。
- 长程入口单独重跑一个预算时保留另一预算的记录。配置按检查点规则补齐缺省字段再比较，旧配置不重写。分组汇总区分随机和固定参考片，核对病例、种子和划分。评分核对完整病例清单和三轴几何，已知头信息异常仅豁免清单指定字段。
- 11 月切片研究的本机目录带 `——切片研究` 后缀。旧汇总入口兼容两种目录，拒绝用病例交集替代完整配对。原 4 组、3 种子结果已复核。

### 已移除的内容与恢复

- 清理前版本为 `f9cd4e7`。`tools/jointpos_stability.py` 和 `tools/rare_level_audit.py` 的推理诊断只支持旧最近邻口径。`tools/prepare_geometry_manifest.py` 属于已退役的原始数据审计流程。旧 `run_experiment.bash` 固定启动 GPU 1 上的 Q21，复核请用 [Q21 正式工具](../tools/probe_disc_boundary_directions.py)。旧文件可用 `git show f9cd4e7:tools/rare_level_audit.py` 等方式查看。
- `docs/row_ranking_plan_20261223.md` 与 `docs/cluster_experiments_20261224.md` 的排期已结束。保留[结项结果](k2v2_rc_ds_20261225.md)和[有标注面积监督方案](area_supervision_20261224.md)。原方案、原 README 和命令均可在上述提交查阅。
- 本机 `outputs/_archive_20261230/manifest.tsv` 逐文件记录路径、操作、大小、SHA256 和恢复来源。`archive` 对应 43 个文件，含六个关闭组的 `metrics.jsonl`、旧稳定性与稀有节段报告、行对齐特征缓存和独立作业启动脚本。压缩包内的路径从仓库根目录开始。关闭组的训练与评分回执、逐步验证及 3D 结果仍在原位。
- `git` 对应两份临时源码目录中的 357 个已逐文件比对的 Git 文件。`duplicate` 对应 21 份与种子 42 的随机片 TA 整卷预测完全一致的复核副本。`cache` 对应 225 个 Python 和 pytest 缓存文件。扣除归档约净释放 **199 MiB**。未移除模型权重、冻结 A 缓存或训练源码快照。

以下命令先校验，再解到单独目录。两份临时源码可在各自的 `src/` 下用 `git archive` 展开清单记录的提交 `6c235e9` 和 `6dcfe06`。

```bash
ARCHIVE=outputs/_archive_20261230
(cd "$ARCHIVE" && sha256sum -c SHA256SUMS) &&
  RESTORE=$(mktemp -d) &&
  tar -xzf "$ARCHIVE/closed_logs.tar.gz" -C "$RESTORE" &&
  printf '%s\n' "$RESTORE"
```

## 2026-12-22 清理记录

已从 11 月的 13 个淘汰实验中删除 26 份权重（每组的 `best.pt` 和 `last.pt`，合计 2.30 GiB）。权重未归档，原目录保留训练日志和验证记录，可复核历史指标。

| 研究目录 | 删除权重的实验臂 |
| --- | --- |
| `case_reference_20261112/screen` | B、C |
| `case_reference_followup_20261116/training` | seed 43、44 的 B |
| `reference_conditioning_20261125/training` | seed 42、43、44 的 P1、KV，以及 seed 42 的 P1-GT、KV-GT、KV-fixed |

12 月 E1 的 B、O、O-shuffle 保留全部检查点和诊断。Q21 的 `outputs/q21_s42_oUmSL4/` 保留锚点、Z1 分数、锁定的验证预测、哈希及报告。删除 114 份 `embeddings/` 缓存后，在临时目录运行 `score`，汇总、三份 CSV 和报告均与原结果逐字节一致。重新提取特征时会重建缓存。

本机 `outputs/_archive_20261222/manifest.tsv` 记录原路径、处理方式、大小和 SHA256。只有标为 `archive` 的文件进入 `retired_outputs.tar.gz`，包括早期数据审计、探索性分析、未完成的预检和淘汰分支的诊断明细。压缩包内的路径相对于 `outputs/`。从仓库根目录校验并查看清单可用以下命令。

```bash
(cd outputs/_archive_20261222 && sha256sum -c SHA256SUMS)
tar -tzf outputs/_archive_20261222/retired_outputs.tar.gz
```

SPIDER 原始发布审计、并集 Dice 下降拆解和 G3 轮廓偏移检验的历史脚本可从清理前的提交恢复。

```bash
git restore --source=19df129 --worktree -- tools/audit_spider_sources.py \
  tools/audit_spider_followup.py tools/diagnose_union_drop.py tools/grading_offset_gate.py
```

### 重建 20% 训练缓存

已删除本机 seed 42 研究的 `pct20/cache/train/` 下 3,732 份概率数组及临时压缩包，释放约 6.99 GiB。原清单、状态和回执移至 `outputs/_archive_20261222/pct20_cache/`，供核对原数据和冻结 A。当时验证使用原位的 418 份 `pct20/cache/valid/` 概率。10% 训练概率按[归档说明](#恢复-10-训练缓存)恢复。

恢复种子 42 的原研究目录、配置和冻结 A 后，如需补训 20% 参考臂、运行 B1 或读取训练概率，从仓库根目录用原配置重建。选择空闲的物理 GPU 并替换示例中的编号。

```bash
STUDY=outputs/jointpos_mt_long_200e_seed42_for_next_20261207
CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/build_reference_cache.py \
  --config "$STUDY/pct20/configs/JOINT-pos.json" --device cuda:0
```

构建入口会复用验证缓存，完成后写入新回执。请保留旧回执在归档中，避免长程入口误判缓存已齐。长程入口已兼容旧配置中缺失的 `pseudo_ruler` 默认字段。

重建可供新实验使用。原始清单包含运行时间，重建后的哈希会变化。CPU 抽查一例时，1,053,696 个像素中有 5 个的最大概率类别与原 GPU 缓存不同，参考片选择一致。

## 2026-12-09 归档记录

以下路径曾从 `outputs/` 移到 `outputs/_archive_20261209/`。2026-12-22 核对时，本机已无该归档目录。复评旧实验前需确认原缓存另有备份，或根据原配置和冻结 A 重建缓存。

| 相对路径 | 内容 |
| --- | --- |
| `jointpos_mt_long_200e_seed42/pct10/cache` | 旧数据 10% 的冻结 A 概率缓存 |
| `jointpos_mt_long_200e_seed42/pct20/cache` | 旧数据 20% 的冻结 A 概率缓存 |
| `reference_joint_20261127——切片研究/cache` | 旧三种子切片研究缓存 |
| `anchor_diag_pct10_v2`、`anchor_diag_pct20_v2` | 早期参考片诊断输出 |
| `hierarchical_text_assets_20261108`、`hierarchical_text_balanced_probe_20261109` | 早期固定文本实验的资产与探查结果 |

## 旧数据切片研究

加入组织锚定之前、旧数据划分上的结果（开发验证集 21 例，种子 42/43/44，第 6000 步 EMA 教师）：

| 组 | 主 Dice % | union-present Dice % | 严重错号次数（63 次病例预测中） |
|---|---|---|---|
| A | 79.752 | 76.816 | 5 |
| KV-pos | 80.200 | 78.398 | 3 |
| NB-pos | 80.439 | 78.389 | 2 |
| JOINT-pos | 80.898 | 79.194 | 0 |

这些数字有两个限制。第一，没有读 test。第二，JOINT 相对单分支的均值增益几乎全部来自 SPIDER_126 一例的错号修复：去掉这一例，JOINT − NB-pos 为 −0.12pp，区间 [−0.35, +0.07]。严重错号指一次病例预测的条件错号率超过 5%。

## 历史出处

旧三种子对照及单分支合并实验见 [参考分支配对设计](reference_joint_20261127.md) 和 [MERGE-pos 消融结果](reference_merge_20261201.md)。[下一步模块](next_modules_20261202.md) 和 [文本融合调研](text_fusion_papers_20261202.md) 保留后续实验的设计依据。更早的病例参考、N7 结构、旧 TODO、文档总览和合成分辨率脚本可在清理前的提交 `b1708bf` 中查阅，例如 `git show b1708bf:docs/docs_summary_20261201.md`。

# JOINT-pos-TA 对照实验索引

JOINT-pos-TA 是 LevelKey 主方法。后续训练、数据路径及评估口径见 [AGENTS.md](../AGENTS.md)。

| 保留的对照 | 用途 | 入口 |
| --- | --- | --- |
| MT、A | 单片与三片上下文基线，冻结 A 同时供参考臂建缓存 | [长程入口](../scripts/run_jointpos_mt_long.py)，用 `--with-a200` 加同训练长度的 A |
| JOINT-pos | 关闭组织锚定，检验 F1 的作用 | 长程入口加 `--with-no-anchor` |
| KV-pos、NB-pos | 分别验证病例参考片和前后邻片 | [各种子训练配置](../configs/reference_joint/) |
| A-B1 | 节段标尺校正伪标签的实验对照 | [B1 训练](../scripts/run_pseudo_ruler.py) · [配对拆解](../tools/b1_breakdown.py) · [标尺审计](../tools/ruler_audit.py) |

整卷结果和配对区间由 [score.py](../scripts/score.py) 输出。解释后期退化时用 [jointpos_stability.py](../tools/jointpos_stability.py)，研究稀有节段与错号时用 [rare_level_audit.py](../tools/rare_level_audit.py) 和 [anchor_diagnostics.py](../tools/anchor_diagnostics.py)。真实标签的分辨率上限和仅改推理的对照分别用 [resolution_ceiling.py](../tools/resolution_ceiling.py) 和 [evaluate_upsampling.py](../tools/evaluate_upsampling.py)。

[行内组织语义匹配实验](row_semantics_plan_20261221.md#7-空间关系监督对齐)先完成冻结 BiomedCLIP 的方向诊断和整行检索。17 例 T3 减 T1 的覆盖率差值在零训练时为 −0.310 个百分点，监督对齐后按病例留出评估为 +2.874 个百分点。分割阶段比较[固定参考片 K0](../scripts/run_fixed_reference.py)和[加入 E3 行内语义的 K2](../scripts/run_row_semantics.py)。

## 实验产物

- 当前 `for_next` 对照研究位于 `outputs/jointpos_mt_long_200e_seed42_for_next_20261207/`。在此目录保留全部训练臂的权重、冻结 A、两个预算的缓存、训练曲线、评分和 `evaluation/for_next_checkpoint_metrics.xlsx`。
- 旧数据长程研究和三种子对照的 A、KV-pos、NB-pos、JOINT-pos、MERGE-pos 权重仍在原目录。保留原配置、训练日志和评分，供历史复核。
- 原始 `for_next` 数据在 `/data/zhp/dataset_spine_for_next/spider/`。仓库 `data/` 保留旧数据复核、评分和推理所需的几何清单及审计记录。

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

## 2026-12-09 归档记录

以下路径曾从 `outputs/` 移到 `outputs/_archive_20261209/`。2026-12-22 核对时，本机已无该归档目录。复评旧实验前需确认原缓存另有备份，或根据原配置和冻结 A 重建缓存。

| 相对路径 | 内容 |
| --- | --- |
| `jointpos_mt_long_200e_seed42/pct10/cache` | 旧数据 10% 的冻结 A 概率缓存 |
| `jointpos_mt_long_200e_seed42/pct20/cache` | 旧数据 20% 的冻结 A 概率缓存 |
| `reference_joint_20261127——切片研究/cache` | 旧三种子切片研究缓存 |
| `anchor_diag_pct10_v2`、`anchor_diag_pct20_v2` | 早期参考片诊断输出 |
| `hierarchical_text_assets_20261108`、`hierarchical_text_balanced_probe_20261109` | 早期固定文本实验的资产与探查结果 |

## 历史出处

旧三种子对照及单分支合并实验见 [参考分支配对设计](reference_joint_20261127.md) 和 [MERGE-pos 消融结果](reference_merge_20261201.md)。[下一步模块](next_modules_20261202.md) 和 [文本融合调研](text_fusion_papers_20261202.md) 保留后续实验的设计依据。更早的病例参考、N7 结构、旧 TODO、文档总览和合成分辨率脚本可在清理前的提交 `b1708bf` 中查阅，例如 `git show b1708bf:docs/docs_summary_20261201.md`。

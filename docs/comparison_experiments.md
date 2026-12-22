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
- 旧数据长程研究及三种子参考分支研究的权重、配置、日志和评分留在各自的研究目录。它们用于历史复核，后续配对实验按同一数据划分重新比较。
- 原始 `for_next` 数据在 `/data/zhp/dataset_spine_for_next/spider/`。仓库 `data/` 保留旧数据复核、评分和推理所需的几何清单及审计记录。

## 本机归档

以下路径已从 `outputs/` 移到 `outputs/_archive_20261209/`，并保留各自的相对路径。历史检查点仍记录原缓存位置。需要复评或续训旧实验时，先把对应缓存移回原位置。

| 相对路径 | 内容 |
| --- | --- |
| `jointpos_mt_long_200e_seed42/pct10/cache` | 旧数据 10% 的冻结 A 概率缓存 |
| `jointpos_mt_long_200e_seed42/pct20/cache` | 旧数据 20% 的冻结 A 概率缓存 |
| `reference_joint_20261127——切片研究/cache` | 旧三种子切片研究缓存 |
| `anchor_diag_pct10_v2`、`anchor_diag_pct20_v2` | 早期参考片诊断输出 |
| `hierarchical_text_assets_20261108`、`hierarchical_text_balanced_probe_20261109` | 早期固定文本实验的资产与探查结果 |

## 历史出处

旧三种子对照及单分支合并实验见 [参考分支配对设计](reference_joint_20261127.md) 和 [MERGE-pos 消融结果](reference_merge_20261201.md)。[下一步模块](next_modules_20261202.md) 和 [文本融合调研](text_fusion_papers_20261202.md) 保留后续实验的设计依据。更早的病例参考、N7 结构、旧 TODO、文档总览和合成分辨率脚本可在清理前的提交 `b1708bf` 中查阅，例如 `git show b1708bf:docs/docs_summary_20261201.md`。

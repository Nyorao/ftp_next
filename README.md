# LevelField：SPIDER 脊柱 MRI 半监督分割

> LevelField: A Case-Level Coordinate Field for Semi-Supervised, Level-Aware Spine Segmentation in Sagittal MRI

用少量有标注的矢状位 T2 切片和更多无标注切片，训练 20 类 2D 分割模型，再按病例把切片结果重建成 3D 掩膜评估。数据是 SPIDER 腰椎 MRI。标签：`0` 背景，`1–9` 椎体，`10` 椎管，`11–19` 椎间盘。

**状态：研究原型。目前只有 CPU 合成数据检查，没有真实数据结果，也没有在 CUDA 上跑过。**

这是在 `claud_research` 之外单独重构的一条线，数据输入、划分、训练步数和评估口径与原长程研究相同。原来的 LevelKey（参考分支、K2 系列、B1、E1 等）仍在 `claud_research`，本分支删掉了它们的代码。`docs/` 和 `figures/` 保留原样，描述的是旧代码。

## 方法

```text
无标注病例的目标片 i ── EMA 教师 ─┐
同病例另外 4 片 ────── EMA 教师 ─┴─ 病例坐标场 u(x) ─ 每个结构的节段是否被全病例支持 ─ 伪标签
目标片 i 的强视图 ──── 学生 ─────────────────────────────── 组织损失 + 节段损失（分开过门）

推理：逐片各预测一次，再用同病例其余各片拟合坐标场，给本片每个结构重新定节段号
```

1. **组织 × 节段的解码器**（[`models/parity.py`](levelfield/models/parity.py)、[`anatomy.py`](levelfield/anatomy.py)）。椎体和椎间盘沿脊柱交替出现，排成一条 18 位的链：盘 11、椎体 1、盘 12、椎体 2……网络输出全分辨率的 4 类组织和 1/8 分辨率的 18 位节段，类别概率 = 组织概率 × 该组织内的节段概率。节段的分界落在另一种组织里，所以节段图分辨率低不影响轮廓。
2. **病例坐标场**（[`models/field.py`](levelfield/models/field.py)）。同一次扫描的各片共用扫描仪坐标，所以一个病例只需一条平滑函数 `u(SI, AP, 片)`，表示每个位置对应链上的第几位。它没有可训练参数：对其他片的节段概率做闭式贝叶斯回归，先验来自有标注切片，同时估计该病例的离群比例。再按连通结构把“本片自己的判断”和“坐标场”合成一个节段。它只改节段，不改组织。
3. **解耦的伪标签损失**（[`training/losses.py`](levelfield/training/losses.py)）。组织和节段各有置信门槛。节段拿不准的像素仍然监督组织，组织项对节段没有梯度。默认 `field_training: agree`：本片和坐标场一致时才教节段，不一致时只教组织；`relabel` 则直接用坐标场的节段替换。

只有一个网络，每片一次前向，不需要冻结的 A 和概率缓存。

已知限制：

- 坐标场跟随多数片。病例里大多数片都错成同一个号时，它会把对的片也改错。
- 它只能影响编号，不能改善轮廓。
- 各部件都有先例：可微最小二乘拟合曲线（arXiv 1902.00293）、分割中的高斯过程（2110.03674）、把伪标签看作 EM（2305.01747）。目前能主张的只是任务层面的组合：把整个病例的节段写成一条共享的隐函数，用它检查伪标签和重编号。组织与节段分开输出在本项目早先试过，单独不算创新。

| 代号 | 配置 | 内容 |
|---|---|---|
| LevelField | `configs/levelfield.yaml` | 解码器 + 解耦损失 + 坐标场 |
| LevelField-nofield | `configs/levelfield_nofield.yaml` | 去掉坐标场 |
| MT | `configs/mt.yaml` | 单片 Mean Teacher，与旧代码在合成数据上逐位一致 |

## 目录

```text
levelfield/
  anatomy.py        组织、节段链与 20 类之间的换算
  models/           unet.py  parity.py  field.py  system.py（学生/教师、整卷重编号）
  data/             PNG 数据集与划分、几何、整卷重建
  training/         训练循环与续训、损失、增强
  evaluation/       放大口径、整卷验证、评分、错号指标
  inference/        新影像整卷分割
  cli/              命令实现，由 scripts/ 调用
scripts/            run_study.py（正式训练入口） train.py evaluate.py score.py predict.py
tools/              field_check.py（零训练检查） prepare_geometry_manifest.py
configs/  data/  tests/
```

## 使用

命令、路径和注意事项见 [AGENTS.md](AGENTS.md)。

```bash
python -m pytest -q tests                                                  # CPU 合成数据
python scripts/run_study.py --output-dir outputs/levelfield_s42 --budget 10   # 依次训练 LevelField 和 LevelField-nofield
python scripts/score.py --output-dir outputs/levelfield_s42                # 完整评分
```

主 Dice 先在病例内对 GT 中出现的前景类取平均，再对病例等权平均。指标定义在 [`evaluation/scoring.py`](levelfield/evaluation/scoring.py) 的 `POLICY`，与旧代码相同。

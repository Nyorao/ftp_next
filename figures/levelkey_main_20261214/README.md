# LevelKey 主图（2026-12-14 重画）

按 `claud_research` 上 2b7f39d 的代码画。主方法 LevelKey，实验代号 JOINT-pos-TA（`configs/reference_joint/seed*/JOINT-pos-TA.yaml` = JOINT-pos + `pseudo_anchor: tissue`）。由 `../levelkey_main_20261209/` 的生成程序改来，旧图没动。

与 12-09 版的差别：

- 新增 (d) 数据与部署路径。上行是训练：PNG 切片缩到 224²、几何增强、逐片 z-score；冻结 A 在未增强的切片上算一次 20 类概率，存成 FP16 缓存，训练时按目标片读出 *r*、*x*<sub>i±1</sub>、*x*<sub>i</sub>，并随目标片做同一仿射。下行是部署：原生 MHA → 每片 gray8、224²、z-score → 冻结 A 整卷跑一次 → 选 *r*（A 预测椎管面积最大）组成两个参考库 → LevelKey 的 EMA 教师逐片推理 → V7（概率线性插值回原网格再 argmax）→ 原网格标签。边缘细化头画成虚线框，表示可选的事后步骤，它不在 `scripts/predict.py` 里。
- (a) 冻结 A 框的第二行由 “ContextUNet” 改为 “cached *P*, see (d)”：训练时 A 不在线前向，读的是缓存。置信阈值写进框里（前景 0.8、背景 0.95，背景像素权重 0.25），EMA 写出衰减 0.99。
- (b)、(c) 和 (a) 网络框里的实验代号 “JOINT-pos” 换成 “Ref. attn / Ref. attention”，(c) 标题改为 “Position-keyed reference attention”。
- (c) 注释加一行 “→ equal weight along AP”：键只由 SI 位置决定，同一行的所有键相同，所以每个查询对同一行的 *V* 取等权平均；i−1 和 i+1 在同一 SI 位置的键也相同。

```sh
python3 figures/levelkey_main_20261214/gen_levelkey_figure.py
node figures/levelkey_main_20261214/render.js
```

文件：`levelkey_main.svg`（可编辑，文字保留为文本）、`levelkey_main.png`（4000 × 3460）、`levelkey_main.pdf`（内嵌 Liberation Sans）、`gen_levelkey_figure.py`（只用 Python 标准库）、`render.js`（Playwright 自带 Chromium）。

## 图中模块与代码对应（2b7f39d）

| 图中模块 | 代码位置 | 说明 |
|---|---|---|
| (a) Unlabeled / Labeled triplets | `levelkey/data/dataset.py:93-111`、`:156-190`、`:193-238` | `[i-1, i, i+1]`，体积两端复制端点片；batch 8 = 4 标注 + 4 未标注 |
| (a) Weak view | `levelkey/data/dataset.py:121-148`、`:180-181` | 只有几何增强 |
| (a) Strong view / CutMix *M* / Target CutMix | `levelkey/training/augment.py:6-44`；`levelkey/training/reference_step.py:42-60` | CutMix 只作用于未标注样本，教师概率、*k* 与学生的参考库用同一矩形和同一供体 |
| (a) Same-case slices：*r* | `levelkey/data/reference_cache.py:38-42`、`:171-200` | 训练时随机取（前景面积 ≥ 病例最大值 10%，尽量不取目标片） |
| (a) Same-case slices：*x*<sub>i±1</sub> | `levelkey/data/reference_cache.py:205-227` | 体积外的槽位图像、概率、有效性都为 0 |
| (a) Same-case slices：*x*<sub>i</sub> → *P*<sub>i</sub> | `levelkey/data/tissue_anchor.py:31-63`；`levelkey/data/dataset.py:325-332` | 目标片自己的 A 概率，按组织求和，随目标片仿射 |
| (a) Frozen A：cached *P* | `levelkey/data/reference_cache.py:96-141` | 训练前算一次；训练循环里没有 A 的前向 |
| (a) Tissue anchor → *k* | `levelkey/data/tissue_anchor.py:18-28`、`:66-100`；`levelkey/training/reference_step.py:34-40` | 只比 4 种组织，不比节段号；无 A 支撑或有标注为中性 |
| (a) *k* 经 Target CutMix | `levelkey/data/tissue_anchor.py:103-107`；`levelkey/training/reference_step.py:51-54` | |
| (a) Confidence filter ∩ *k*，fg ≥ 0.8，bg ≥ 0.95 | `levelkey/training/losses.py:43-112`（`:80-84` 是 ∩ *k*）；`JOINT-pos-TA.yaml:40-41` | |
| (a) Masked CE, bg × 0.25 | `levelkey/training/losses.py:85-87`；`levelkey/training/reference_step.py:65-66`；`JOINT-pos-TA.yaml:42` | 分母是全部像素 |
| (a) 0.5 CE + 0.5 Dice | `levelkey/training/losses.py:17-40`；`levelkey/training/reference_step.py:64` | |
| (a) *L* = *L*<sub>sup</sub> + *λ*(*t*) *L*<sub>u</sub> | `levelkey/training/reference_step.py:67-69`；`levelkey/training/losses.py:115-123`；`JOINT-pos-TA.yaml:37-38` | 600 步预热后 1200 步线性升到 1 |
| (a) EMA update (0.99) | `levelkey/models/unet.py:122-191`；`levelkey/training/reference_step.py:73-77`；`JOINT-pos-TA.yaml:36` | AdamW 只更新学生 |
| (a) 两组参考输入 | `levelkey/training/reference_step.py:27-31`；`levelkey/models/reference.py:312-314` | 两组输入进两个分支，不合并 |
| (b) Shared encoder、Center only、CRF2–4 | `levelkey/models/unet.py:89-108`；`levelkey/models/slice_context.py:13-33`、`:79-82`；`levelkey/models/reference.py:274-276` | 与 A 相同 |
| (b) Ref. attention（1/8、1/16） | `levelkey/models/reference.py:279-303` | 两个残差加在同一个 CRF 输出上 |
| (b) Mask encoder（*r*, *P*<sub>r</sub>） | `levelkey/models/reference.py:38-59`、`:173-177`、`:195-215` | 输入 21 通道 = 参考原图 + 20 类 A 概率 |
| (b) Mask encoder（*x*<sub>i±1</sub>, *P*<sub>i±1</sub>） | `levelkey/models/reference.py:183-193`、`:217-263` | 独立的 `neighbor_mask_encoder` |
| (b) Decoder、1×1 head | `levelkey/models/unet.py:45-54`、`:77`、`:104-108` | |
| (c) LN + Linear + PE → *Q* | `levelkey/models/reference.py:74-75`、`:126` | |
| (c) *K*: SI position；→ equal weight along AP | `levelkey/models/reference.py:22-35`、`:127-135` | 病例分支编码器内容 ×0 + PE，前后片分支只有 PE |
| (c) Mask encoder + Linear → *V* | `levelkey/models/reference.py:77`、`:136` | |
| (c) \|Δ*s*\| ≤ *w*、4 heads、row bias | `levelkey/models/reference.py:70-81`、`:84-120`；`JOINT-pos-TA.yaml:15-17` | *w*：1/8 层 2 行，1/16 层 1 行 |
| (c) 1×1 conv × tanh(*g*)、⊕ | `levelkey/models/reference.py:78-79`、`:138-144`、`:297-301` | 两个门初值 0 |
| (d) Slice PNGs | `levelkey/data/dataset.py:42-52` | PNG 由 MHA 转来，部署端用 `legacy_gray8` 复现 |
| (d) Resize to 224² | `levelkey/data/dataset.py:173-179` | 图像双线性，标签最近邻（向下取整） |
| (d) Augment | `levelkey/data/dataset.py:121-148`、`:180-187`、`:303-307` | 概率 0.7：旋转 ±10°、缩放 0.9–1.1、平移 ±0.08；不翻转 |
| (d) Frozen A（训练缓存） | `levelkey/data/dataset.py:150-154`；`levelkey/data/reference_cache.py:96-141` | 未增强切片、z-score；softmax 后存 FP16 |
| (d) 每个目标片读 *r*、*x*<sub>i±1</sub>、*x*<sub>i</sub> | `levelkey/data/reference_cache.py:171-227`；`levelkey/data/tissue_anchor.py:31-63` | 与目标片同一仿射（`_geometry`，概率用双线性） |
| (d) Native MHA → canonical (AP, SI) | `levelkey/inference/predictor.py:62-93`、`:163` | |
| (d) Each slice：gray8 → 224²，z-score | `levelkey/inference/predictor.py:96-112` | |
| (d) Frozen A whole volume，FP16 | `levelkey/inference/predictor.py:177-190`；`levelkey/inference/reference.py:113-147` | 先核对 A 的 SHA-256 |
| (d) Reference banks：*r* = max A canal area | `levelkey/data/reference_cache.py:29-35`；`levelkey/inference/reference.py:18-61` | 并列取离中间最近；无椎管时取中间片；*r* 只编码一次，前后片编码结果缓存复用 |
| (d) LevelKey EMA teacher | `levelkey/inference/predictor.py:126-150`；`levelkey/inference/reference.py:62-110` | `teacher1` |
| (d) To native grid (V7) | `levelkey/evaluation/upsample.py:28-100`；`levelkey/inference/predictor.py:205-208` | 与训练期验证、`evaluate.py`、`score.py` 同一算法 |
| (d) Label map | `levelkey/inference/predictor.py:231`、`:234` | 无结构后处理 |
| (d) Edge refiner（虚线） | `tools/edge_refiner.py:81-83`、`:99-104`、`:134-180`、`:432-482` | 0.5 mm 网格，只改 ±2 mm 带内的组织；编号按连通分量继承（默认 `component`） |

## 图里简化或没画的地方

- (a) 把冻结 A 画在训练图里，是为了说明 *P* 的来源；训练时它只读缓存，部署时才在线跑（见 (d)）。
- 训练时 *r* 随机抽取，部署时按 A 预测椎管面积最大来选，两者规则不同。
- 学生端的病例片和前后片各自做独立的强视图增强，教师端不做（`reference_step.py:43-50`）。
- 病例分支仍会对 *r* 做一次编码器前向再把内容乘 0（`reference.py:134-135`），不影响输出，但多花算力。
- 没有合法参考位置的查询残差置零（`reference.py:139-144`）。
- 部署需要冻结 A 和 LevelKey 两个网络；加细化头是三个，而细化头要单独训练、单独评估（`<arm>+edge-cc`）。
- 架构梳理、缺陷和未核实项不在仓库里，见项目里的 Claude Doc “LevelKey 当前架构梳理（2026-12-14）”。

# MERGE-pos 主图（2026-12-01）

按 `claud_research` 上的 MERGE-pos 代码（提交 47de30e，配置 `configs/v3/reference_joint/seed*/MERGE-pos.yaml`，`reference_sources: merged`）画的方法图。版式、配色和半监督部分沿用 `../kvpos_main_20261130/`（KV-pos 版，保留未改）。参考分支里，病例参考片 *r* 用杏色，目标片的前后片 *x*<sub>i−1</sub>、*x*<sub>i+1</sub> 用浅金色。

**MERGE-pos 截至本图提交时尚未训练**（见 `docs/reference_merge_20261201.md`），图只说明结构，不代表效果。

**历史版本（2026-12-01 更新）。** MERGE-pos 三种子结果未通过预设判定，代码已在 e73565a 移除。当前主图是 `../jointpos_main_20261201/`（JOINT-pos）。下文行号以 47de30e 为准，与当前代码不再对应。

## 与 KV-pos 版的差别

| | KV-pos 版 | MERGE-pos 版（本图） |
|---|---|---|
| 参考库 | 只有病例参考片 *r* | 一个库：*r* + 目标片的 *x*<sub>i−1</sub>、*x*<sub>i+1</sub>，按 AP 方向拼接 |
| 冻结 A 的输出 | *P*<sub>r</sub> | 三张片各自的 *P* |
| Mask encoder | 1 个，读 *r* | 同 1 个，三张片共用 |
| 键 K | PE(SI)（内容 ×0） | PE(SI) + 来源嵌入 *e*<sub>src</sub>（病例 / 前后片各一个 128 维向量，每层一套，初值 0） |
| 注意力 | 1 套，读 *r* | 同 1 套，三张片在同一个 softmax 里 |
| 病例片编码器前向 | 跑一次后乘 0 | 跳过 |

## 文件

- `mergepos_main.svg`：可编辑矢量图（文字保留为文本，字体 Helvetica / Arial / Liberation Sans）。
- `mergepos_main.png`：4000 × 2600 导出。
- `mergepos_main.pdf`：矢量 PDF，内嵌 Liberation Sans。
- `gen_mergepos_figure.py`：SVG 源程序，只用 Python 标准库。
- `render.js`：Playwright 自带 Chromium 导出 PNG 和 PDF。

```sh
python3 figures/mergepos_main_20261201/gen_mergepos_figure.py
node figures/mergepos_main_20261201/render.js
```

## 图中模块与代码对应

行号以本图提交时的 `claud_research` 为准。

| 图中模块 | 代码位置 | 说明 |
|---|---|---|
| (a) Unlabeled / Labeled triplets | `freqssl/data.py:103-120`、`:225-270`、`:288` | `[i-1, i, i+1]`，两端复制端点片；batch 8 = 4 标注 + 4 未标注 |
| (a) Weak view | `freqssl/data.py:134-161`、`:200-204` | 只有几何增强；目标片、参考片、前后片共用同一仿射 |
| (a) Strong view / CutMix *M* / Target CutMix | `freqssl/augment.py:6-44`；`freqssl/reference_training.py:42`、`:61-69` | CutMix 只作用于未标注样本，教师概率用同一矩形和供体 |
| (a) Confidence filter + Masked CE | `freqssl/objectives.py:91-125`；`freqssl/reference_training.py:74-75` | 前景 0.8；背景 0.95、权重 0.25 |
| (a) 0.5 CE + 0.5 Dice | `freqssl/objectives.py:65-88`；`freqssl/reference_training.py:73` | |
| (a) *L* = *L*sup + λ(t) *L*u | `freqssl/reference_training.py:76-78`；`freqssl/objectives.py:153-161` | |
| (a) EMA teacher / EMA update | `freqssl/models.py:227-229`、`:288-306`；`freqssl/reference_training.py:39-40`、`:102` | |
| (a) Reference slices：*r* | `freqssl/reference_data.py:37-50`、`:174-186` | 同病例另一片；训练随机取前景片，验证/部署取冻结 A 预测椎管面积最大的片 |
| (a) Reference slices：*x*<sub>i±1</sub> | `freqssl/reference_data.py:226-227`、`:230-252` | 目标片的前后片，同一仿射；在体积两端缺失时有效性为 0，不复制 |
| (a) Frozen A → *P* | `freqssl/reference_data.py:103-149`（训练缓存）；`freqssl/reference_inference.py:117-140`（部署在线计算）；`MERGE-pos.yaml:16-17` | 同种子 A 的 teacher1，无梯度 |
| (a) Merged bank | `freqssl/reference_conditioning.py:317-335`、`:400-403`；`freqssl/reference_inference.py:89-103` | 病例片行在前、前后片行在后，按 AP 拼接；每个样本一个库，不跨病人 |
| (a) Inference: EMA teacher + frozen A | `freqssl/config.py:260-262`；`freqssl/inference.py:197-206` | |
| (b) Shared encoder、Center only、CRF2–4 | `freqssl/models.py:90`、`:112-125`；`freqssl/reference_conditioning.py:359-360`；`freqssl/slice_context.py:13-33` | 与 A 相同 |
| (b) MERGE-pos（1/8、1/16） | `freqssl/reference_conditioning.py:217`、`:220-229`、`:386` | 只有一套注意力，残差加在 CRF3、CRF4 输出上 |
| (b) Shared mask encoder | `freqssl/reference_conditioning.py:36-57`、`:263-273`、`:280-296` | 三张片共用 `mask_encoder`；病例片的编码器前向被跳过（`:263`） |
| (b) Decoder、1×1 head | `freqssl/models.py:68-77`、`:100`、`:127-131` | |
| (c) LN + Linear + PE → *Q* | `freqssl/reference_conditioning.py:156` | |
| (c) SI *s* → Sinusoidal PE | `freqssl/reference_conditioning.py:16-19`、`:30-33`、`:157-162` | 键不读图像内容 |
| (c) *e*<sub>src</sub> ⊕ → *K* | `freqssl/reference_conditioning.py:86-89`、`:166-169`、`:188-191` | 每层 2 × 128，初值 0；初始化时与 KV-pos 逐位配对 |
| (c) Mask encoder + Linear → *V* | `freqssl/reference_conditioning.py:170` | |
| (c) SI-window attention：\|Δs\| ≤ w、one softmax、4 heads、row bias | `freqssl/reference_conditioning.py:74`、`:84-85`、`:101-131`；`MERGE-pos.yaml:19-21` | w：1/8 层 2 行，1/16 层 1 行 |
| (c) 1×1 conv、× tanh(g)、⊕ | `freqssl/reference_conditioning.py:82-83`、`:172-178` | g 初值 0 |
| 配置开关 | `MERGE-pos.yaml:22`；`freqssl/config.py:140-141` | `reference_sources: merged` |

## 图里没有画的代码细节

- CutMix 区域内，学生改用供体样本的合并库（`reference_conditioning.py:376-383`）。
- 学生端的病例片和两张前后片各自做独立的强视图增强，教师端不做（`reference_training.py:43-50`）。
- 没有合法参考位置的查询，残差被置零（`reference_conditioning.py:173-178`）。
- 两张前后片的键完全相同（同一 SI 图、同一来源嵌入），所以它们在 softmax 里始终是平均关系；来源嵌入只能整体调节“病例片”与“前后片”两组的权重。
- 训练日志会记录每层两个来源嵌入的范数（`reference_training.py:116-119`）。

## 需要注意的问题

- MERGE-pos 未训练。判定规则已在看结果前写进 `configs/plans/reference_merge_20261201.yaml`。
- 部署仍需冻结 A 和本模型两个网络。
- 前后片 *x*<sub>i±1</sub> 同时出现在目标三联片（经编码器和 CRF）和参考库（经冻结 A 的概率和 mask encoder）里，读者可能会问为什么同一张片用两次，正文需要交代。
- CRF 指 center-residual fusion，容易被读成条件随机场。

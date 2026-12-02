# KV-pos 主图（2026-11-30）

当前记录中的最优配置 KV-pos（`configs/v3/reference_conditioning/KV-pos.yaml`）的论文方法图。图中文字全部为英文，白底、淡色扁平矢量，配色沿用 `../mean_teacher_main_20261106_v2/` 的 A 基线主图，新模块（参考片分支）统一用杏色标出。

## 文件

- `kvpos_main.svg`：可编辑矢量图（文字保留为文本，字体 Helvetica / Arial / Liberation Sans）。
- `kvpos_main.png`：4000 × 2600 导出（Chromium 渲染，2×）。
- `kvpos_main.pdf`：矢量 PDF，内嵌 Liberation Sans（与 Arial 等宽），适合 LaTeX 直接插入。
- `gen_kvpos_figure.py`：SVG 源程序，只用 Python 标准库。
- `render.js`：用 Playwright 自带的 Chromium 把 SVG 导出为 PNG 和 PDF。

再生成：

```sh
python3 figures/kvpos_main_20261130/gen_kvpos_figure.py
node figures/kvpos_main_20261130/render.js   # 需要 Node 与 playwright
```

## 图中模块与代码对应

行号以 `claud_research` 分支提交本图时的代码（5a48c26）为准。2026-12-02 代码整理后行号已不再对应；当前代码位置见 [JOINT-pos 主图的对应表](../jointpos_main_20261201/README.md)（KV-pos 即其中的病例分支）。

| 图中模块 | 代码位置 | 说明 |
|---|---|---|
| (a) Unlabeled / Labeled triplets | `freqssl/data.py:103-120`、`:174-178`、`:225-270`、`:288` | 每个中心片读入 `[i-1, i, i+1]`，体积两端复制端点片；batch 8 = 4 标注 + 4 未标注；标注预算为排序后前 `labelnum=1496` 个文件 |
| (a) Weak view | `freqssl/data.py:134-161`、`:200-204` | 只有几何增强（p=0.7，±10°、0.9–1.1 缩放、±0.08 平移），图像、标签、参考片共用同一仿射 |
| (a) Strong view / CutMix *M* | `freqssl/augment.py:6-15`、`:18-44`；`freqssl/reference_training.py:42`、`:61-69` | 每片独立增益与噪声；CutMix 只作用于未标注样本 |
| (a) Target CutMix *M* | `freqssl/reference_training.py:62-63` | 教师概率与学生输入用同一矩形和同一供体 |
| (a) Confidence filter + Masked CE | `freqssl/objectives.py:91-125`；`freqssl/reference_training.py:74-75` | 前景阈值 0.8，背景阈值 0.95 且权重 0.25，分母为全部像素 |
| (a) Supervised loss 0.5 CE + 0.5 Dice | `freqssl/objectives.py:65-88`；`freqssl/reference_training.py:73` | Dice 按 batch 汇总，含背景类 |
| (a) *L* = *L*sup + λ(t) *L*u | `freqssl/reference_training.py:76-78`；`freqssl/objectives.py:153-161` | λ 在第 600 步后 1200 步内线性升到 1.0 |
| (a) EMA teacher / EMA update | `freqssl/models.py:227-229`、`:288-306`；`freqssl/reference_training.py:39-40`、`:102` | 教师是学生的深拷贝、不求梯度；decay = min(0.99, 1−1/(n+1)) |
| (a) Student / Trainable | `freqssl/engine.py:83-85`；`freqssl/reference_training.py:71-72`、`:97-99` | AdamW 只优化学生参数，梯度裁剪 12 |
| (a) Reference triplet *r* (same case) | `freqssl/reference_data.py:37-50`、`:174-186`、`:206-211` | 同病例另一片；训练时从前景面积 ≥ 最大值 10% 的片中随机取，验证/部署时取冻结 A 预测椎管面积最大的片 |
| (a) Frozen A + *P*r | `freqssl/reference_data.py:103-149`；`freqssl/reference_inference.py:112-136`；`configs/v3/reference_conditioning/KV-pos.yaml:14-15` | A 为同种子 6000 步的三片 CRF 模型（teacher1），不带参考条件；训练时预测离线缓存为 FP16，部署时在线计算；无梯度 |
| (a) Inference: EMA teacher + frozen A | `freqssl/config.py:260-262`；`freqssl/engine.py:447-453`；`freqssl/evaluation.py:133-135`；`freqssl/inference.py:197-206` | 选模和部署都用 teacher1，部署时需要第二个网络 A |
| (b) Shared encoder E0–E4 | `freqssl/models.py:90`、`:112-125`；`freqssl/slice_context.py:47-62`；`freqssl/reference_conditioning.py:354-355` | 三片共享同一个 2D 编码器，通道 32/64/128/256/256 |
| (b) Center only（E0、E1） | `freqssl/reference_conditioning.py:318` | 高分辨率跳连只取中心片 |
| (b) CRF2–CRF4 | `freqssl/slice_context.py:13-33`、`:44-45`；`freqssl/reference_conditioning.py:319` | 1×1 卷积 + softmax 三片权重，`center + γ(fused − center)`，γ 初值 0 |
| (b) KV-pos（1/8、1/16） | `freqssl/reference_conditioning.py:205-212`、`:322-348` | 残差加在 CRF3、CRF4 的输出上；CRF4 + KV-pos 即解码起点 |
| (b) Mask encoder (*r*, *P*r) | `freqssl/reference_conditioning.py:36-57`、`:243-245` | 21 通道输入，4 级 stride-2 卷积，在 1/8、1/16 各出一路 V；两层共用一个编码器 |
| (b) Decoder D0–D3、1×1 head | `freqssl/models.py:68-77`、`:100`、`:127-131`；`freqssl/slice_context.py:90-101` | 四级上采样解码，输出中心片 20 类 |
| (c) LN + Linear → *Q*（加 PE） | `freqssl/reference_conditioning.py:78-79`、`:152` | |
| (c) SI *s* + Sinusoidal PE → *K* | `freqssl/reference_conditioning.py:16-19`、`:30-33`、`:158-161` | 键只含 SI 位置编码，图像内容乘 0 |
| (c) Mask encoder + Linear → *V* | `freqssl/reference_conditioning.py:81`、`:162` | |
| (c) SI-window attention：\|Δs\| ≤ w、4 heads、row bias | `freqssl/reference_conditioning.py:74-77`、`:84-85`、`:97-127`；`KV-pos.yaml:17-19` | 只取 SI 距离在 w 行内的参考位置（1/8 层 w=2，1/16 层 w=1）；每个样本只看自己的参考片 |
| (c) 1×1 conv、× tanh(g)、⊕ | `freqssl/reference_conditioning.py:82-83`、`:164-170`、`:345` | g 初值 0，所以训练开始时分支输出为 0 |

## 图里没有画的代码细节

- CutMix 区域内，学生的参考残差改用供体样本的参考片（`reference_conditioning.py:335-342`、`reference_training.py:65-69`）。
- 学生端的参考图像也做强视图增强，教师端不做（`reference_training.py:43-44`）。
- 没有合法参考位置的查询，残差被置零（`reference_conditioning.py:166-170`）。
- 位置键路径仍会先对参考片做一次编码器前向，再乘 0（`reference_conditioning.py:243`、`:160-161`），对输出无影响，但会多花算力。
- 学习率按 poly 衰减（`engine.py`），推理时的固定 microbatch 处理。

## 需要注意的问题

- “最优”依据的是用户回传的数字（`docs/innovation_roadmap_20261127.md` 第 10 节）：三种子 KV-pos − A 平均 +0.448pp，但病例 bootstrap 95% 区间跨 0，seed43 为 −0.632pp。仓库里没有 `outputs/`，P1、KV 等其他参考臂的三种子结果也没有记录，无法在仓库内复核。
- 部署需要冻结 A 和 KV-pos 两个网络，与单个 A 比较算力不对等。图 (a) 右上角已注明。
- 代码里的 CRF 指 center-residual fusion，读者容易误读为条件随机场。图 (b) 底部给了全称；论文正文建议换名。

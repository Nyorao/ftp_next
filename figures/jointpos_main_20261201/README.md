# JOINT-pos 主图（2026-12-01）

按 `claud_research` 上 e73565a 的 JOINT-pos 代码（`configs/v3/reference_joint/seed*/JOINT-pos.yaml`，`reference_sources: case_neighbors`）画的论文方法图。版式、配色和半监督部分沿用 `../kvpos_main_20261130/`（KV-pos 版）和 `../mergepos_main_20261201/`（MERGE-pos 版，作历史保留），两者都没改。病例参考片 *r* 和它的分支用杏色，目标片的前后片 *x*<sub>i−1</sub>、*x*<sub>i+1</sub> 和它们的分支用浅金色。

JOINT-pos 有两个互相独立的参考分支：病例片分支和前后片分支各有一个 mask encoder、一套注意力和一个 tanh 门。两个残差加在同一个 CRF 输出上：

*F*′ = *F*<sub>crf</sub> + tanh(*g*<sub>1</sub>)·Conv(Attn<sub>case</sub>) + tanh(*g*<sub>2</sub>)·Conv(Attn<sub>i±1</sub>)

这个结构在 1/8 和 1/16 两层各有一份。

## 结果（用户回传，三种子，21 例开发验证集）

| 组 | 主 Dice % | union-present % | 严重错号次数（63 次病例预测中） |
|---|---|---|---|
| A | 79.752 | 76.816 | 5 |
| KV-pos | 80.200 | 78.398 | 3 |
| NB-pos | 80.439 | 78.389 | 2 |
| **JOINT-pos** | **80.898** | **79.194** | **0** |
| MERGE-pos | 80.653 | 78.641 | 2 |

来源：`docs/reference_merge_20261201.md` 第 8–14 行。数字由用户回传，仓库里没有 `outputs/`，无法在仓库内复核。

## 与 KV-pos 版、MERGE-pos 版的差别

| | KV-pos | MERGE-pos（已移除） | JOINT-pos（本图） |
|---|---|---|---|
| 参考来源 | 只有病例片 *r* | *r* 和 *x*<sub>i±1</sub> 合成一个库 | *r* 一个分支，*x*<sub>i±1</sub> 另一个分支 |
| Mask encoder | 1 个 | 1 个，三张片共用 | 2 个，每个分支一个 |
| 注意力 | 1 套 | 1 套，三张片在同一个 softmax 里 | 2 套，两个 softmax；两张前后片在同一个 softmax 里 |
| 键 *K* | PE(SI)（内容 ×0） | PE(SI) + 来源嵌入 *e*<sub>src</sub> | 病例分支 PE(SI)（内容 ×0）；前后片分支只有 PE(SI)；没有来源嵌入 |
| 门 | tanh(*g*) | tanh(*g*) | tanh(*g*<sub>1</sub>)、tanh(*g*<sub>2</sub>)，初值都为 0 |
| 每个学生的参数 | 6,299,634（+10.74%） | 6,300,146（+10.75%） | 6,910,628（+21.48%） |
| 相对 A 的计数 MAC | 1.184× | 1.052× | 1.220× |

参数和 MAC 来自 `docs/reference_merge_20261201.md` 第 59–60 行。

## 文件

- `jointpos_main.svg`：可编辑矢量图（文字保留为文本，字体 Helvetica / Arial / Liberation Sans）。
- `jointpos_main.png`：4000 × 2600 导出。
- `jointpos_main.pdf`：矢量 PDF，内嵌 Liberation Sans。
- `gen_jointpos_figure.py`：SVG 源程序，只用 Python 标准库。
- `render.js`：用 Playwright 自带的 Chromium 导出 PNG 和 PDF。

```sh
python3 figures/jointpos_main_20261201/gen_jointpos_figure.py
node figures/jointpos_main_20261201/render.js
```

## 图中模块与代码对应

行号以本图提交时的 `claud_research`（e73565a）为准。下表未列出的文件与 KV-pos 版 README 的行号相同（`freqssl/data.py`、`models.py`、`slice_context.py`、`objectives.py`、`augment.py`、`engine.py`、`evaluation.py`、`inference.py` 自 5a48c26 起没有改动）。

| 图中模块 | 代码位置 | 说明 |
|---|---|---|
| (a) Unlabeled / Labeled triplets | `freqssl/data.py:103-120`、`:225-270`、`:288` | `[i-1, i, i+1]`，体积两端复制端点片；batch 8 = 4 标注 + 4 未标注 |
| (a) Weak view | `freqssl/data.py:134-161`、`:200-204`；`freqssl/reference_data.py:210`、`:243-244` | 只有几何增强；目标片、病例片、前后片用同一仿射 |
| (a) Strong view / CutMix *M* / Target CutMix | `freqssl/augment.py:6-44`；`freqssl/reference_training.py:42`、`:61-69` | CutMix 只作用于未标注样本，教师概率用同一矩形和同一供体 |
| (a) Confidence filter + Masked CE | `freqssl/objectives.py:91-125`；`freqssl/reference_training.py:74-75` | 前景阈值 0.8；背景阈值 0.95、权重 0.25 |
| (a) 0.5 CE + 0.5 Dice | `freqssl/objectives.py:65-88`；`freqssl/reference_training.py:73` | |
| (a) *L* = *L*<sub>sup</sub> + λ(t) *L*<sub>u</sub> | `freqssl/reference_training.py:76-78`；`freqssl/objectives.py:153-161` | |
| (a) EMA teacher / EMA update | `freqssl/models.py:227-229`、`:288-306`；`freqssl/reference_training.py:39-40`、`:97-102` | AdamW 只更新学生，教师由 EMA 得到 |
| (a) Reference slices：*r* | `freqssl/reference_data.py:37-50`、`:181-186` | 同病例另一片；训练时从前景面积 ≥ 最大值 10% 的片中随机取，验证/部署取冻结 A 预测椎管面积最大的片 |
| (a) Reference slices：*x*<sub>i±1</sub> | `freqssl/reference_data.py:226-227`、`:230-252` | 目标片的前后片；在体积两端缺失时图像、概率、有效性都为 0，不复制 |
| (a) Frozen A → *P* | `freqssl/reference_data.py:104-149`（训练缓存）；`freqssl/reference_inference.py:113-136`（部署在线计算）；`JOINT-pos.yaml:16-17` | 同种子 A 的 teacher1，不带参考条件，无梯度 |
| (a) 两个参考输入（*r*, *P*<sub>r</sub>）与（*x*<sub>i±1</sub>, *P*<sub>i±1</sub>） | `freqssl/reference_training.py:31`、`:34-37`；`freqssl/reference_conditioning.py:358-360` | 两组输入分别进入两个分支，不合并 |
| (a) Inference: EMA teacher + frozen A | `freqssl/config.py:260-262`；`freqssl/inference.py:197-206`；`freqssl/reference_inference.py:21`、`:95-100` | |
| (b) Shared encoder、Center only、CRF2–4 | `freqssl/models.py:90`、`:112-125`；`freqssl/slice_context.py:13-33`；`freqssl/reference_conditioning.py:318-319`、`:354-355` | 与 A 相同 |
| (b) JOINT-pos（1/8、1/16） | `freqssl/reference_conditioning.py:322-348` | 两个残差依次加在同一个 CRF 输出 `original` 上（`:343-347`），两个分支的查询都读 `original` |
| (b) Mask encoder（*r*, *P*<sub>r</sub>） | `freqssl/reference_conditioning.py:36-57`、`:205-212`、`:230-258` | 病例分支，模块名 `mask_encoder` |
| (b) Mask encoder（*x*<sub>i±1</sub>, *P*<sub>i±1</sub>） | `freqssl/reference_conditioning.py:216-228`、`:260-306` | 前后片分支，独立的 `neighbor_mask_encoder`；两张前后片按 AP 方向拼成一个库（`:278-294`） |
| (b) Decoder、1×1 head | `freqssl/models.py:68-77`、`:100`、`:127-131` | |
| (c) LN + Linear + PE → *Q* | `freqssl/reference_conditioning.py:78-79`、`:152` | 每个分支有自己的 LN 和 Linear |
| (c) *K*: SI position | `freqssl/reference_conditioning.py:16-19`、`:30-33`、`:153-161` | 病例分支走 `:160-161`（编码器内容 ×0 + PE）；前后片分支走 `:158`（只有 PE） |
| (c) Mask encoder + Linear → *V* | `freqssl/reference_conditioning.py:81`、`:162` | |
| (c) Case / Neighbor attention：\|Δs\| ≤ w、4 heads、row bias | `freqssl/reference_conditioning.py:74-77`、`:84-85`、`:97-146`；`JOINT-pos.yaml:19-21` | w：1/8 层 2 行，1/16 层 1 行；每个样本只看自己的库 |
| (c) 1×1 conv、× tanh(*g*<sub>1</sub>)、× tanh(*g*<sub>2</sub>)、⊕ | `freqssl/reference_conditioning.py:82-83`、`:164`、`:343-347` | 两个门的初值都为 0 |
| 配置开关 | `JOINT-pos.yaml:22`；`freqssl/config.py:140-146`；`freqssl/reference_conditioning.py:179` | `reference_sources: case_neighbors` |

## 图里没有画的代码细节

- CutMix 区域内，学生的两个分支都改用供体样本的库（`reference_conditioning.py:335-342`）。
- 学生端的病例片和两张前后片各自做独立的强视图增强，教师端不做（`reference_training.py:43-50`）。
- 没有合法参考位置的查询，残差被置零（`reference_conditioning.py:166-170`），两个分支各自处理。
- 病例分支仍会先对 *r* 做一次编码器前向，再把内容乘 0（`reference_conditioning.py:243`、`:161`），对输出无影响，但多花算力；前后片分支不跑这一步（`:158`）。
- 两张前后片的键完全相同（同一 SI 图，没有来源区分），所以在同一 SI 行上两者的注意力权重相等，分支输出相当于两张前后片 *V* 的平均，分不出 i−1 和 i+1。
- 前后片分支的初始化用独立随机流（`reference_conditioning.py:216-225`、`:181`），使 NB-pos 与 JOINT-pos 的前后片分支初值相同。
- 部署时每张片的前后片 *V* 只算一次并缓存复用（`reference_inference.py:28-41`、`:88-99`）。
- 训练日志记录两个分支每层的 tanh(*g*)（`reference_training.py:111-115`）。

## 需要注意的问题

- JOINT 的优势集中在一个病人。相对 NB-pos 的 +0.458pp 全部来自 SPIDER_126；去掉这一例是 −0.120pp，区间 [−0.35, +0.07]。“零次严重错号”只建立在 SPIDER_126 和 170 两个病人上（`docs/reference_merge_20261201.md` 第 28–37 行）。
- 容量没有控制。JOINT 多 21.48% 参数、1.220× 计数 MAC。同容量的 MERGE-pos 没过判定，但它同时改了“独立分支”和“容量”两件事，所以 JOINT 的稳定性来自哪一件仍然分不开（同文件第 21 行）。
- 部署需要冻结 A 和本模型两个网络，与单个 A 比较算力不对等。图 (a) 右上角已注明。
- 前后片 *x*<sub>i±1</sub> 同时出现在目标三联片（经编码器和 CRF）和前后片分支（经冻结 A 的概率和 mask encoder）里，正文需要交代为什么同一张片用两次。
- CRF 指 center-residual fusion，容易被读成条件随机场。图 (b) 底部给了全称，论文正文建议换名。

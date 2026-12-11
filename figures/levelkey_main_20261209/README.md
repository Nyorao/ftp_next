# LevelKey 主图（JOINT-pos-TA，2026-12-09）

按 `claud_research` 上 a252bc6 的代码画：主方法 LevelKey，实验代号 JOINT-pos-TA（`configs/reference_joint/seed*/JOINT-pos-TA.yaml` = JOINT-pos + `pseudo_anchor: tissue`）。由 `../jointpos_main_20261201/` 的生成程序改来，旧图没动，作为无锚消融 JOINT-pos 的图保留。

与旧图的差别只在 (a)：

- 新增 F1 组织锚定（青色）。冻结 A 在目标片 *x*<sub>i</sub> 本身上的概率 *P*<sub>i</sub> 进入 “Tissue anchor”，与 EMA 教师输出 *p*<sup>t</sup><sub>u</sub> 比较组织，得到保留掩膜 *k*。*k* 与教师概率经过同一个 Target CutMix *M*，再和置信阈值取交（“Confidence filter ∩ *k*”）。
- “Reference slices” 改为 “Same-case slices”，多了一张青色的 *x*<sub>i</sub>：冻结 A 在训练时提供四张片的概率，*r* 和 *x*<sub>i±1</sub> 给两个参考分支，*x*<sub>i</sub> 只给组织锚定。
- 页脚加了 *τ* 的定义（背景 / 椎体 / 椎管 / 椎间盘）和青色图例。用 *τ* 而不用 *t*，因为 *λ*(*t*) 里的 *t* 是训练步。
- (b)、(c) 没改：JOINT-pos-TA 的网络、参数量和推理与 JOINT-pos 完全相同。

*k* 的定义：

*k* = 1，若 *τ*(argmax *p*<sup>t</sup><sub>u</sub>) = argmax<sub>τ</sub> Σ<sub>c∈τ</sub> *P*<sub>i,c</sub>，或该像素没有 A 支撑；否则 *k* = 0

无标注损失只用 *k* = 1 且过置信阈值的像素，节段号始终取教师的 argmax。

## 结果（用户回传，单种子）

`for_next` 划分，种子 42，10% 标注，200 轮，valid 21 例，teacher1：

| 组 | 最后一轮 Dice % | 最好 Dice %（轮） | 最好到最后的下降 |
|---|---|---|---|
| MT（单片） | 76.08 | 76.80（135） | 0.72 |
| JOINT-pos（无锚消融） | 60.69 | 79.61（35） | 18.92 |
| **JOINT-pos-TA（LevelKey）** | **79.26** | **79.63（155）** | **0.37** |

来源：仓库 `README.md` 第 21 行。`outputs/` 不在仓库里，这些数字无法在仓库内复核。20% 标注下 JOINT-pos 从 81.91 降到 77.78，JOINT-pos-TA 还没训练。“最好”一列由同一验证集选出，偏乐观。

## 文件

- `levelkey_main.svg`：可编辑矢量图（文字保留为文本，字体 Helvetica / Arial / Liberation Sans）。
- `levelkey_main.png`：4000 × 2600 导出。
- `levelkey_main.pdf`：矢量 PDF，内嵌 Liberation Sans。
- `gen_levelkey_figure.py`：SVG 源程序，只用 Python 标准库。
- `render.js`：用 Playwright 自带的 Chromium 导出 PNG 和 PDF。

```sh
python3 figures/levelkey_main_20261209/gen_levelkey_figure.py
node figures/levelkey_main_20261209/render.js
```

## 图中模块与代码对应（a252bc6）

| 图中模块 | 代码位置 | 说明 |
|---|---|---|
| (a) Unlabeled / Labeled triplets | `levelkey/data/dataset.py:93-111`、`:156-190`、`:193-238` | `[i-1, i, i+1]`，体积两端复制端点片；batch 8 = 4 标注 + 4 未标注 |
| (a) Weak view | `levelkey/data/dataset.py:121-148`、`:180-181` | 只有几何增强；目标片、*r*、*x*<sub>i±1</sub> 和锚定用的 A 组织用同一仿射 |
| (a) Strong view / CutMix *M* / Target CutMix | `levelkey/training/augment.py:6-44`；`levelkey/training/reference_step.py:42-60` | CutMix 只作用于未标注样本，教师概率、*k* 用同一矩形和同一供体 |
| (a) Same-case slices：*r* | `levelkey/data/reference_cache.py:29-42`、`:171-200` | 训练时从前景面积 ≥ 最大值 10% 的片中随机取（尽量不取目标片）；验证/部署取冻结 A 预测椎管面积最大的片 |
| (a) Same-case slices：*x*<sub>i±1</sub> | `levelkey/data/reference_cache.py:205-227` | 体积两端缺失时图像、概率、有效性都为 0，不复制 |
| (a) Same-case slices：*x*<sub>i</sub> → *P*<sub>i</sub> | `levelkey/data/tissue_anchor.py:31-63`；`levelkey/data/dataset.py:327-334` | 读缓存里目标片自己的 A 概率，按组织求和，随目标片仿射变换；支撑 ≤ 0.5 或有标注样本为 −1（中性） |
| (a) Frozen A → *P* | `levelkey/data/reference_cache.py:79-141`（训练缓存）；`levelkey/inference/reference.py:112-135`（部署现场算） | 同种子 A 的 teacher1，不带参考条件，无梯度 |
| (a) Tissue anchor：*τ*(*p*<sup>t</sup>) = *τ*(*P*<sub>i</sub>) → *k* | `levelkey/data/tissue_anchor.py:18-28`、`:66-100`；`levelkey/training/reference_step.py:34-40` | 四种组织：0 背景，1–9 椎体，10 椎管，11–19 椎间盘；只比组织，不比节段号 |
| (a) *k* 经 Target CutMix | `levelkey/data/tissue_anchor.py:103-107`；`levelkey/training/reference_step.py:51-54` | 代码先算 *k* 再搬运；*k* 是逐像素的，与“先 CutMix 再比较”结果相同 |
| (a) Confidence filter ∩ *k* + Masked CE | `levelkey/training/losses.py:43-112`（`:80-84` 是 ∩ *k*）；`levelkey/training/reference_step.py:65-66` | 前景阈值 0.8；背景阈值 0.95、权重 0.25；分母是全部像素 |
| (a) 0.5 CE + 0.5 Dice | `levelkey/training/losses.py:17-40`；`levelkey/training/reference_step.py:64` | |
| (a) *L* = *L*<sub>sup</sub> + *λ*(*t*) *L*<sub>u</sub> | `levelkey/training/reference_step.py:67-69`；`levelkey/training/losses.py:115-123` | 600 步预热后 1200 步线性升到 1 |
| (a) EMA teacher / EMA update | `levelkey/models/unet.py:122-191`；`levelkey/training/reference_step.py:35`、`:73-77` | AdamW 只更新学生，衰减 0.99 |
| (a) 两个参考输入（*r*, *P*<sub>r</sub>）与（*x*<sub>i±1</sub>, *P*<sub>i±1</sub>） | `levelkey/training/reference_step.py:27-31`；`levelkey/models/reference.py:312-314` | 两组输入分别进入两个分支，不合并 |
| (a) Inference: EMA teacher + frozen A | `levelkey/inference/predictor.py:141-151`；`levelkey/inference/reference.py:17-109` | 推理不读 `pseudo_anchor`，与 JOINT-pos 相同 |
| (b) Shared encoder、Center only、CRF2–4 | `levelkey/models/unet.py:89-108`；`levelkey/models/slice_context.py:13-33`、`:79-82`；`levelkey/models/reference.py:274-276` | 与 A 相同 |
| (b) JOINT-pos（1/8、1/16） | `levelkey/models/reference.py:279-303` | 两个残差依次加在同一个 CRF 输出 `original` 上，两个分支的查询都读 `original` |
| (b) Mask encoder（*r*, *P*<sub>r</sub>） | `levelkey/models/reference.py:38-59`、`:173-177`、`:195-215` | 输入 21 通道 = 参考原图 + 20 类 A 概率 |
| (b) Mask encoder（*x*<sub>i±1</sub>, *P*<sub>i±1</sub>） | `levelkey/models/reference.py:183-193`、`:217-263` | 独立的 `neighbor_mask_encoder`；两张前后片按 AP 方向拼成一个库 |
| (b) Decoder、1×1 head | `levelkey/models/unet.py:45-54`、`:77`、`:104-108` | |
| (c) LN + Linear + PE → *Q* | `levelkey/models/reference.py:74-75`、`:126` | 每个分支有自己的 LN 和 Linear |
| (c) *K*: SI position | `levelkey/models/reference.py:22-35`、`:127-135` | 病例分支 `:134-135`（编码器内容 ×0 + PE）；前后片分支 `:129`（只有 PE） |
| (c) Mask encoder + Linear → *V* | `levelkey/models/reference.py:77`、`:136` | |
| (c) \|Δ*s*\| ≤ *w*、4 heads、row bias | `levelkey/models/reference.py:70-81`、`:84-120`；`JOINT-pos-TA.yaml:15-17` | *w*：1/8 层 2 行，1/16 层 1 行；每个样本只看自己的库 |
| (c) 1×1 conv、× tanh(*g*<sub>1</sub>)、× tanh(*g*<sub>2</sub>)、⊕ | `levelkey/models/reference.py:78-79`、`:138-144`、`:297-301` | 两个门初值都为 0 |
| 配置开关 | `JOINT-pos-TA.yaml:18-19`；`levelkey/config.py:62-67`、`:152-155` | `reference_sources: case_neighbors`，`pseudo_anchor: tissue` |

## 图里没有画的代码细节

- 两边的“组织”算法不同：教师取 20 类 argmax 再归到组织；A 先把 20 类概率按组织求和，再在 4 种组织里取 argmax（`tissue_anchor.py:24-28`、`:60`、`:75-77`）。图里两边都写 *τ*(·)。
- 没有 A 支撑的像素（仿射填充区，支撑 ≤ 0.5）*k* = 1，照旧参与置信阈值（`tissue_anchor.py:61`、`:79-80`）。
- *P*<sub>i</sub> 来自缓存：A 在未增强的三联片上预测，再随目标片仿射变换（双线性）。图里画成 A 直接看对齐后的片，两者只差插值顺序。
- “Same-case slices” 下面的 images 箭头只送 *r* 和 *x*<sub>i±1</sub> 的原图进 mask encoder，*x*<sub>i</sub> 的原图不进参考分支（它走目标三联片）。
- CutMix 区域内，学生的两个分支都改用供体样本的库（`reference.py:289-296`）。
- 学生端的病例片和两张前后片各自做独立的强视图增强，教师端不做（`reference_step.py:43-50`）。
- 没有合法参考位置的查询，残差置零（`reference.py:139-144`）。
- 病例分支仍会先对 *r* 做一次编码器前向，再把内容乘 0（`reference.py:202`、`:134-135`），对输出无影响，但多花算力。
- 两张前后片的键完全相同（同一 SI 图，没有来源区分），分支输出相当于两张前后片 *V* 的平均，分不出 i−1 和 i+1。
- 训练日志记录锚定剔除的像素比例（`tissue_anchor.py:81-99`）和两个分支每层的 tanh(*g*)（`reference_step.py:84-87`）。

## 需要注意的问题

- 组织锚定的证据只有一次运行：种子 42、10% 标注、21 例 valid。20% 标注、种子 43、对 MT 的配对 CI 都还没有（README TODO“组织锚定的验证”，用户 2026-12-09 决定暂缓）。图把 F1 画成方法的一部分，依据就是这一次。
- “只用与另一个模型一致的伪标签像素”是已有思路。图里只给了一个模块，没有单独成面板，正文宜把它写成稳定性措施，不作为主要创新。
- 组织锚定的上限是冻结 A 的组织判断，A 认错组织的像素拿不到伪标签信号；它不改编号。T9（valid 1 例）在 JOINT-pos-TA 最后一轮仍从第 100 轮的 53.1 降到 27.4。
- 两个分支的 *V* 都由“参考原图 + 冻结 A 概率”经 mask encoder 得到，不只是 A 概率；*K* 只有 SI 位置。把 A 概率直接拼到输入的级联对照还没做（README TODO“缺失的对照”）。
- 部署需要冻结 A 和本模型两个网络，与单个 A 比较算力不对等；参数比 A 多 21.48%，没有同容量对照。
- 网络框里仍写实验代号 JOINT-pos（JOINT-pos-TA 的网络与它相同）。论文若改用 LevelKey 的模块名，改 `gen_levelkey_figure.py` 里的文字即可。
- CRF 指 center-residual fusion，容易被读成条件随机场。图 (b) 底部给了全称。

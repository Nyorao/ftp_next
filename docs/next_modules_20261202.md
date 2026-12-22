# 下一步模块方向（2026-12-02）

依据：`claud_research`（head 4b5a71e）的代码与文档、JOINT-pos 主图（`figures/jointpos_main_20261201/`）、本次检索的 2024–2026 文献，以及一次合成数据估算。**没有训练，没有读 `outputs/`，没有接触 SPIDER 真实数据**（Zenodo 和 Hugging Face 在本环境的网络策略下不可达）。本次新增两个只读脚本：`tools/resolution_ceiling.py`（真实标签上的分辨率上限，零训练）和 `b1708bf:tools/simulate_resolution_ceiling.py`（本文第 2 节数字的来源，合成数据）。两者都不在 `engine.snapshot_sources` 里，拉取后不影响任何续训哈希。

> **2026-12-02 更新（真实 valid 标签）**：`resolution_ceiling.py` 已在集群上跑完，结果见第 2.4 节。224 上即使预测完美，现有转换也只剩 85.39% 主 Dice，触发第 2.3 节预先写定的规则：在任何新模块之前先做 A1/A2。A1 的配对推理脚本 `tools/evaluate_upsampling.py` 已写好，命令见第 2.4 节。

标记：**[已核]** 我在仓库代码或文档原文里确认；**[合成估算]** 来自合成数据，不是 SPIDER；**[文献已读]** 读过相应段落；**[文献部分]** 只读到部分正文或摘要；**[推断]**；**[提案]**。

---

## 0. 先说结论和缺陷

**推荐顺序（理由见第 4 节）：**

| 优先 | 方向 | 针对的实测问题 | 第一步 | 训练 |
|---|---|---|---|---|
| 1 | A 椎间盘的分辨率与边界 | 椎间盘占 A 剩余 Dice 损失的 58%，主图完全没有针对它 | 跑 `resolution_ceiling.py`（CPU 几分钟） | 第一步不需要 |
| 2 | B 单网络的卷级计数解码与卷一致伪标签 | 灾难性错号；JOINT 修它需要第二个网络 | 解码器作用在已有 A/KV/NB/JOINT 预测上 | 第一步不需要 |
| 3 | C 参考分支只进教师，部署单网络 | 主图部署要两套网络、级联混杂 | 仅当 B 的第一步显示锚点片信息不可替代 | 3 种子 |
| 4 | D 逐层分级报告引导的文本模块（替代固定类名文本） | 你计划的文本像素级模块；固定提示对每例都是常量 | 先过三道零训练门槛 | 3 种子 × 3 组 |

**缺陷，按严重程度：**

1. **第 2 节最重要的数字是合成估算，不是 SPIDER。** 它显示现有“224 上 nearest 缩小、nearest 放大”的转换本身可能让一张完美的 224 预测在 4–12mm 高的椎间盘上只剩约 73–94% Dice、在椎体上约 95%。如果真实标签上也是这样，主 Dice 的天花板远低于 100%，而且所有组都受影响。真实数字要等 `resolution_ceiling.py` 在集群上跑完；若真实上限接近 99%，方向 A 的大部分动机就不成立。
2. **四个方向的新颖性都只有中或中偏低。** 检索范围内没有找到与 B、D 完全相同的做法，但它们的组成部分都有先例（第 3 节逐项列出）。能写成论文的仍是“失败模式分析 + 针对性模块 + 严格对照”，不是新结构。
3. **编号相关的结论仍由两个病人决定。** A 的 5 次灾难性错号全部来自 SPIDER_126 和 170 [已核，`docs/reference_merge_20261201.md`]。B、C 在 21 例开发集上的任何比较都会再次由它们决定，所以第 3.2 节加了一个零训练的视野压力测试来扩大样本。
4. **噪声底不变。** 三种子下主 Dice 只能分辨约 1pp 以上的差异（路线图第 10 节：A 种子间标准差约 0.62pp，KV−A 配对差标准差约 0.96pp）。所以每个方向的第一步都尽量设计成**同一检查点上的配对推理**，没有训练噪声。
5. **方向 D 的核心前提没有核实。** “退变（Pfirrmann 4–5）的椎间盘更难分割”这一点，我找到的直接相关论文（PMC11372286）被人机验证拦截，没有读到；SPIDER 原文也没有报告观察者间一致性。D 必须先用零训练相关分析确认。

---

## 1. 主图覆盖了哪些失败模式

| 实测问题 | 大小 | 来源 | JOINT 主图是否针对 |
|---|---|---|---|
| 椎间盘 Dice 损失 | A 剩余 19.84pp 中占 11.60pp（58%）；L5/S1、L4/L5 两个就占 4.2pp；所有参考组的腰椎间盘 Dice 与 A 相差都不到 1pp | [已核] `docs/history_directions_20261201.md` 第 0 节第 4 条 | **否** |
| 灾难性错号（条件错号率 > 5%） | A 5/63 次运行，KV 3，NB 2，JOINT 0，MERGE 2；全部在 SPIDER_126/170 | [已核] `docs/reference_merge_20261201.md` | 是，但需要冻结 A，+21.48% 参数、1.220× MAC |
| GT 编号上端的误检类 | 每多一个误检类，该例 union 约降 4–5pp，平摊到 21 例约 0.2–0.3pp；A seed42 去掉 <1000 体素误检的 union 上界只 +0.65pp | [已核] 路线图第 10 节 | 间接（参考组 union 上升） |
| 位置捷径 | 画布平移 32 像素，A 有 6.44% 的 GT 前景改变同组织编号 | [文档称] `b1708bf:docs/docs_summary_20261201.md` 第 3 节 | 否 |
| 级联混杂、部署两网络 | 两个分支的 V 都含冻结 A 的概率 | [已核] `docs/reference_novelty_20261201.md` 第 0 节 | 这是主图自身的问题 |
| 少标注 | 从未测过；现有预算 = 68/168 病例全标 | [已核] `docs/contextunet_multisource_lowlabel_20261130.md` | — |

SPIDER 原文的 3D 全分辨率基线也是椎间盘最低：IIS 椎体 0.93、椎间盘 0.84、椎管 0.92；nnU-Net 0.92、0.86、0.92（表 5）[文献已读]。原文只提到标注时“the annulus of the IVDs”经常需要人工修正，没有报告观察者间一致性 [文献已读]。所以椎间盘的误差里有多少是标注噪声，目前无法估计。

---

## 2. 新核对：224 网格的转换可能吃掉不小的 Dice

### 2.1 代码事实 [已核]

- 训练标签：`freqssl/data.py:193` 用 `F.interpolate(..., mode="nearest")` 把原生标签缩到 224。
- 评估：`freqssl/evaluation.py:146`、`:209` 和 `freqssl/inference.py:216` 先在 224 上 argmax，再用 `mode="nearest"` 放大回原生切片尺寸，然后与原生 `.mha` 比较。
- 输入图像用 `bilinear, align_corners=False`（`data.py:190`）。
- PyTorch 文档写明 `mode='nearest'` “matches buggy OpenCV's INTER_NEAREST”，`'nearest-exact'` 才与 scikit-image / PIL 一致 [文献已读，PyTorch 2.1 文档]。`'nearest'` 取源索引 `floor(dst × in/out)`。按这个公式，512→224→512 往返后每个原生像素取到的是它前面平均 1.5 个原生像素（约 0.88mm）处的值 [已核，本地计算]。也就是说，除了量化误差，还有一个两轴同向的系统性平移。训练端的偏移网络可以学到，评估端放大时的偏移学不到。

### 2.2 合成估算 [合成估算]

`b1708bf:tools/simulate_resolution_ceiling.py`：椎间盘用矢状面上的椭圆（前后半轴 20mm，高 h，倾斜 0° 或 30°；L5/S1 通常明显倾斜），椎体用 35×25mm 椭圆；原生 512 像素、0.586mm（300mm 视野）。V1–V4 是四种转换：

- V1：现有管线，nearest 缩小、nearest 放大。
- V2：训练不变，推理时把概率双线性放大后再 argmax。
- V3：两端都用 nearest-exact，需要重新训练。
- V4：面积平均缩小，双线性放大，相当于完美软预测。

表中数字是一张**完美复现训练标签**的 224 预测还能得到的 Dice（%）：

| 网格 | 结构 | 高 mm | 倾斜 | V1 现有 | V2 只改推理 | V3 nearest-exact | V4 完美软预测 |
|---|---|---:|---:|---:|---:|---:|---:|
| 224（1.34mm） | 椎间盘 | 4 | 0° | 72.9 | 81.3 | 89.4 | 98.8 |
| 224 | 椎间盘 | 8 | 0° | 84.9 | 89.1 | 94.1 | 99.5 |
| 224 | 椎间盘 | 8 | 30° | 91.8 | 93.9 | 94.1 | 99.6 |
| 224 | 椎间盘 | 12 | 0° | 90.1 | 92.9 | 96.0 | 99.7 |
| 224 | 椎体 | 25 | 15° | 94.6 | 96.1 | 97.6 | 99.9 |
| 384（0.78mm） | 椎间盘 | 8 | 0° | 92.5 | 95.3 | 97.4 | 100.0 |
| 384 | 椎体 | 25 | 15° | 97.1 | 98.0 | 98.8 | 100.0 |

（完整表由脚本输出，含 4/8/12mm × 0°/30° 和两个网格。）

我用解析估计核过椎体这一行：平移约 0.88mm、两轴同向，对 35×25mm 的椭圆，异或面积约 74mm²，Dice ≈ 1 − 74/(2×687) ≈ 94.6%，与模拟一致。

**解读 [推断]：**

- 如果真实标签上 V1 的上限也在这个范围，A 剩余 19.84pp 损失中可能有好几个 pp 来自转换本身，椎间盘受影响最大。这会改变“椎间盘还差 11.6pp”的含义。
- V2 只改推理，在同一检查点上配对比较，没有训练噪声；V3 只需改两处 `mode` 并重新训练。这两项都是管线修正，不是创新点，必须对所有组一起做并如实报告。
- 真实形状、层厚、各向异性缩放（原生切片不一定是方形，两轴分别缩到 224）都会改变数字。**这只说明“值得量一下”，不说明“一定有这么大”。**

### 2.3 真实标签上的零训练核查（脚本已写）

```sh
python tools/resolution_ceiling.py --root "$SPIDER_PNG_ROOT" \
    --split valid --sizes 224 320 384 \
    --output-dir outputs/resolution_ceiling_20261202
# 可选：在标注预算内的 68 个训练病例上再跑一次（不打开无标注病例的掩膜）
python tools/resolution_ceiling.py --root "$SPIDER_PNG_ROOT" \
    --split train --labelnum 1496 --sizes 224 384 \
    --output-dir outputs/resolution_ceiling_train_20261202
```

它只读标签 PNG（拒绝 test），对每张切片做 V1–V4，按病例堆叠后算逐类 3D Dice、主 Dice、union，以及椎体、椎管、椎间盘各自占的 Dice 损失（与历史文档“椎间盘 11.60/19.84pp”同一口径）。输出 `report.md`、`per_case.csv`、`per_class.csv`。我在本地合成 PNG 上跑通了 valid 和 train 两种模式，test 会被拒绝；**没有在真实 SPIDER 文件上跑过**。V1 的索引公式按 PyTorch 文档写成 numpy，没有在 torch 上逐位核对；集群上可以用下面一行确认：

```sh
python -c "import torch,sys;sys.path.insert(0,'tools');from resolution_ceiling import floor_index,exact_index;x=torch.arange(512.)[None,None,:,None];f=lambda m:torch.nn.functional.interpolate(x,size=(224,1),mode=m).flatten().long().numpy();assert (f('nearest')==floor_index(512,224)).all() and (f('nearest-exact')==exact_index(512,224)).all();print('ok')"
```

**预先写定的判读：**

- 224 上 V1 的主 Dice 上限损失 ≥ 3pp，或椎间盘类平均上限 ≤ 93%：在任何新模块之前先做方向 A 的 A1/A2，所有组重新评估。
- V1 上限损失 < 1pp：转换不是问题，椎间盘误差来自别处（退变对比度、标注、倾斜），方向 A 降级，方向 D 的相关分析变得更重要。
- 介于两者之间：做 A1（只改推理），不急着重训。

---

### 2.4 2026-12-02 真实 valid 标签的结果 [用户回传，21 例]

| 网格 | 变体 | 主 Dice 上限 % | 损失 pp | 其中椎体 | 椎管 | 椎间盘 |
|---|---|---:|---:|---:|---:|---:|
| 224 | V1 现有管线 | 85.39 | 14.61 | 4.22 | 0.52 | 9.88 |
| 224 | V2 只改推理（双线性） | 90.35 | 9.65 | 2.85 | 0.35 | 6.45 |
| 224 | V3 nearest-exact（需重训） | 94.22 | 5.78 | 1.79 | 0.24 | 3.75 |
| 224 | V4 完美软预测 | 98.90 | 1.10 | 0.31 | 0.03 | 0.76 |
| 384 | V1 现有管线 | 93.62 | 6.38 | 1.82 | 0.21 | 4.36 |
| 384 | V3 nearest-exact | 98.71 | 1.29 | 0.40 | 0.05 | 0.85 |

224 V1 下逐类上限：L5/S1 椎间盘 73.26%、L4/L5 74.34%，其余椎间盘 75–83%（T9/T10 只有 1 例，66.23%）；腰椎椎体约 91–92%，椎管 92.58%。

**解读。**

1. **比合成估算更严重。** 历史文档里 A 剩余约 19.84pp 的 Dice 损失中，椎间盘占 11.60pp；现有转换在完美预测下就要丢 14.61pp，其中椎间盘 9.88pp。A 的三种子主 Dice 79.752% 离 224 V1 上限只差约 5.6pp。Dice 损失不能严格相加，这只是量级判断，但“椎间盘差得多主要是模型问题”这一说法不再成立 [推断]。
2. **组间比较仍然有效。** 所有组用同一条管线，之前的组间差值不受影响；变的是绝对数字和“误差主要在哪里”。在模型自身约 5.6pp 的误差里，SPIDER_126 这类整卷错号的占比相对变大。
3. **valid 原生切片大多是 384–448 宽**（报告列出的转置后形状有 384×293、384×610、448×448 等），不是第 2.2 节假设的 512。所以 384 网格对部分病例几乎就是原生分辨率，384 的数字不能直接外推到更大的原生切片。
4. **脚本的一处小误差已修正。** torch 的 `nearest` 用 float32 计算源坐标；回传这次用的是 float64，放大方向上在少数整数点会差一个像素（例如 224→384 的 384 行里有 3 行）。已改为 float32，并在本地对 180–720 与 224/256/320/384/448 之间的 5410 组尺寸逐一与 torch 2.15 核对完全一致。对 85.39% 的影响应在小数点后两位以内 [推断]，重跑可得准确值。
5. 新增 V5–V7 三种**只改推理**的对齐变体：按训练标签的实际采样位置 `floor(j·in/out)` 做 nearest（V5）或线性插值（V6），或只校正一个常数平均偏移（V7）。在合成数据上它们比 V2 更接近 V3。真实上限可以用同一命令重跑 `resolution_ceiling.py` 得到。

**A1：在现有检查点上配对推理（零训练）。**

```sh
python tools/evaluate_upsampling.py \
  --run A:42=outputs/case_reference_20261112/screen/A/last.pt \
  --run A:43=outputs/case_reference_followup_20261116/training/seed43/A/last.pt \
  --run A:44=outputs/case_reference_followup_20261116/training/seed44/A/last.pt \
  --run JOINT:42=outputs/reference_joint_20261127/training/seed42/JOINT-pos/last.pt \
  --run JOINT:43=outputs/reference_joint_20261127/training/seed43/JOINT-pos/last.pt \
  --run JOINT:44=outputs/reference_joint_20261127/training/seed44/JOINT-pos/last.pt \
  --output-dir outputs/upsampling_paired_20261202
```

路径按配置里的 `output_dir` 和 `reference_teacher` 写；如果检查点不在这些位置，换成实际路径（需要第 6000 步的 `last.pt`，和之前的比较一致）。脚本对每个检查点跑一次 valid，得到同一 logits 的 V1、V2、V5、V6、V7 五种放大结果，再用现有的 `evaluate_volumes` 跑一遍并断言 V1 与它逐例完全一致，不一致就报错退出。它只读 valid，不读 test，不改 `freqssl/`。本地验证（在合并 12-02 仓库精简 3b71158 之后重跑）：用仓库 smoketest 的合成数据训练 1 步的 A 和 2 步的 JOINT，V1 与 `evaluate_volumes`、与训练时写出的 `valid_step_*.json` 都一致；网格等于原生尺寸时五种变体都退化为恒等。`--network` 只接受 `teacher1`/`student1`（精简后评估只保留这两个），默认用检查点的主网络。**没有在真实数据和 GPU 上跑过**，本地用的是 torch 2.15，不是集群的 2.0.1。

输出 `report.md`：每个检查点每种变体的主 Dice、union、椎间盘 Dice、灾难性错号例数，以及相对 V1 的配对差值（按病例 bootstrap）。

**预先写定的判读。**

- 某个只改推理的变体在 A 和 JOINT 的 6 个检查点上主 Dice 都高于 V1，且两组的区间都不跨 0：今后所有评估改用它（对所有组同样适用，论文里作为评估管线说明，不作为贡献）。
- 只改推理的增益明显小于第 2.4 节同名变体的上限：说明网络并没有学到 floor 采样的偏移，A2（nearest-exact 标签重训）更值得做。
- A 与 JOINT 的组间差随变体明显改变（例如差值缩小一半以上）：之前的组间结论需要在新管线下重新报告。

## 3. 四个方向

每个方向按同一格式：动机、设计、与已有工作的差异、最小实验与成本、风险、判定规则。

### 3.1 方向 A：椎间盘的分辨率与边界

**动机。** 第 1 节第一行；第 2 节的转换问题。主图的所有新组件（KV-pos、前后片分支）都在 stride 8/16，对一个 4–12mm 高、在 224 上只有 3–9 个像素的结构几乎无能为力 [推断]。

**设计（分两层，前一层不是创新）。**

1. **A1 只改推理（零训练）**：在现有 A 和 JOINT 检查点上，把 logits 双线性放大到原生尺寸再 argmax，与现在的结果配对比较。需要一个新的推理脚本（不改 `freqssl/`，避免哈希变化）。
2. **A2 管线修正（重训）**：训练标签和评估都改用 `nearest-exact`；另外跑一个 `image_size: 384` 的 A（只改配置，`config.py:214` 要求能被 16 整除）。这两项回答“提高分辨率本身值多少”。
3. **A3 椎间盘带状细化头（候选模块，只在 A1/A2 后仍有明显差距时做）[提案]**：主干仍在 224（或 384）上跑；在原生分辨率上，只在预测为椎间盘及其上下相邻椎体的边界带里取不确定点（按 224 上的 top-2 概率差），用一个很小的头把“原生图像的浅层特征（一个 2–3 层的卷积茎，只跑在带内）+ 双线性放大的粗 logits”映射成该点的细化 logits。有标注片在原生 GT 上监督；无标注片用 EMA 教师在同一点上的细化预测做置信度掩码伪标签（与现有 `masked_pseudo_loss` 同一阈值）。部署多一个小头，不需要第二个网络。

**与已有工作的差异。** 点式细化有 PointRend（CVPR 2020，本次未核原文）和 Sparse Refinement（arXiv 2407.19014，仅检索）；低分辨率分割引导高分辨率输出有 Learn2Upscale（arXiv 2505.21697，用低分辨率分割的三线性 one-hot 作输入、回归符号距离图，并有跨分辨率一致性损失）[文献部分]；SPIDER 上的一个 2026 年全监督工作用 3D 粗分割 + 2D 细化 [文献部分，Frontiers in Medicine 2026，数据集来源在正文中有矛盾]。A3 可能新的部分只有“半监督下在原生分辨率的边界带上做教师–学生点一致性”，**新颖性低**，价值在于它针对最大的误差来源。

**最小实验与成本。**

| 步骤 | 内容 | 训练 | 成本 |
|---|---|---|---|
| A0 | `resolution_ceiling.py` | 否 | CPU 几分钟 |
| A1 | A、JOINT 三种子检查点上 V1 vs V2 配对推理 | 否 | 一个推理脚本（我可以写）+ 6 次整卷推理 |
| A2 | A(nearest-exact)、A(384) 三种子 | 6 次 | 384 显存和时间约为 224 的 3 倍 [推断，(384/224)² ≈ 2.9] |
| A3 | A2 中较好者 + 细化头，三种子 | 3 次 | 中 |

**风险。** 真实上限可能接近 99%（第 2.3 节）；椎间盘误差可能主要来自退变造成的低对比度或标注不一致，分辨率救不了；A2 的 384 可能让 6000 步不够收敛；A3 的不确定点采样在半监督下可能被伪标签噪声主导。

**判定。** A1：腰椎间盘（L5/S1–L3/L4）平均 Dice 配对增益的病例 bootstrap 区间不跨 0 才算有效。A3：相对 A2 中较好者，椎间盘平均 Dice ≥ +1pp、3/3 种子同号，且主 Dice 不降。

### 3.2 方向 B：单网络的卷级计数解码与卷一致伪标签

**动机。** 灾难性错号是 JOINT 主图唯一能主张的改进，但它要冻结 A 和第二套权重，证据只有两个病人，还有级联混杂。SPIDER 的编号定义本身给了一个强结构：标签“labelled from the bottom up with the most caudal lumbar vertebra labelled as 1”，骶骨不标 [文献已读]。也就是说，只要椎体、椎间盘实例分得对、骶骨排除得对，编号就是**从尾端数的序号**，不需要看外观判断“这是第几节”。仓库里已有的单调 CRF（`freqssl/anatomy.py:36`）是逐片 2D、允许任意起止层级、明确“never a hard renumbering rule”[已核]，所以“卷级实例 + 从尾端起数”从来没测过。

**设计 [提案]。** 解码器 R 输入一例的 20 类概率体积，输出重新编号的标签体积：

1. 组织分解：椎体 = Σ P₁…P₉，椎间盘 = Σ P₁₁…P₁₉；按组织 argmax 得到椎体、椎间盘掩膜。
2. 实例：各自做 3D 连通域，丢掉小于 v_min 的块（v_min 用标注训练病例 GT 的统计定）；按 SI 质心从尾到头排序。头尾方向从标注训练病例中类 1 的位置自动判定并断言。
3. 序列解码：从尾到头的规范序列是 D1(L5/S1, 类 11)、V1(类 1)、D2(类 12)、V2(类 2)……对实例序列做动态规划，位置严格递增、组织类型必须对上；发射分数是实例内体素在该层级上的平均对数概率（在组织内归一化）；跳过一个位置有罚分（漏检）；**第一个椎体实例取 V1 用一个可调罚分 λ_start 实现软约束**，λ_start = 0 时退化成纯一致性解码（与 VERIDAH 式约束同类）。
4. 用途：(i) 推理后处理；(ii) 训练时每 N 步让 EMA 教师对无标注卷整卷推理，用 R 的输出替换在线伪标签中的**编号**部分（组织部分仍用在线伪标签和原阈值）。

**与已有工作的差异。** 推理期序列约束：VERIDAH（动态规划，处理 6 节腰椎等变异）[文献已读，方法部分]；SpineCLUE（序列 DP 损失）[文献已读，路线图引用]；Tomography 2026 的半监督 CT 方法用连通域保证编号连续 [文献部分]。TotalSpineSeg 是两步 nnU-Net：第一步分组织并标出 C2–C3、C7–T1、T12–L1、L5–S 等地标椎间盘，第二步以“图像 + 第一步提取的奇数椎间盘”为输入，再用算法给每个结构编号 [文献已读，README]；它的训练数据**包含 SPIDER 的人工标签**，所以不能拿来当教师或初始化，否则 valid/test 泄漏。B 可能新的部分是“利用相对编号的定义（尾端为 1）在**半监督**里生成卷一致的编号伪标签”。**新颖性中偏低。**

**最小实验与成本。**

| 步骤 | 内容 | 训练 | 成本 |
|---|---|---|---|
| B0 | R 作用在 A、KV-pos、NB-pos、JOINT 三种子的整卷预测上（λ_start = 0 和 > 0 两档） | 否 | 一个推理 + 解码脚本（我来写，约 300 行）；12 次整卷推理 |
| B0s | 视野压力测试：推理时把画布上下平移 ±16/±32 像素、或裁掉上端（相对编号不变，GT 同样裁），每例生成多个扰动卷，统计灾难性错号次数 | 否 | 复用 `experiments/probe_fov_equivariance.py` 的平移思路（未逐行读）；推理量 ×4–8 |
| B1 | A + 卷一致编号伪标签，三种子 | 3 次 | 每 1000 步一次无标注整卷推理，约 5 次完整验证的计算量 [推断] |

B0 回答“JOINT 的第二个网络是否必要”，而且是零训练、同一检查点配对。B0s 把“两个病人”的样本扩大成几十到上百个扰动卷，是 B、C 和 JOINT 今后比较的必要口径。

**风险。**

- **一致的整体错位修不了**：如果模型把骶骨 S1 当成了椎体 1，整卷会一致地偏一级，λ_start 也只会把错误的“最下面那块”定为 1。126 的失败若属于这一类，B 无效。
- 退变、变窄的椎间盘欠分割时，相邻椎体会在 3D 连通域里粘连，实例数变少；需要按层级后验或高度把过长实例拆开。
- 腰骶移行椎下“最尾端腰椎”本身有歧义，SPIDER 原文也因此放弃解剖命名 [文献已读]。
- 126 可能是数据或预处理问题而不是模型问题（历史文档 Z1：它是 3 个需要校正方向和间距的病例之一）。B0 之前最好先看一眼 126 的图像。

**判定（预先写定）。** B0：A+R 在 63 次运行中的灾难性错号 ≤ 1 且主 Dice ≥ A − 0.1pp → 开发集上编号问题不需要第二个网络，主图的编号部分改为 R（推理）+ B1（训练），JOINT 降为对照。A+R 仍在 126 或 170 上失败而 JOINT 不失败 → 锚点片携带了 R 拿不到的信息，进入方向 C。B1：在 B0s 压力测试上灾难性错号数低于 A，且主 Dice 不降。

### 3.3 方向 C：参考分支只进教师，部署单网络（取决于 B0）

**动机。** 只有当 B0 显示锚点片信息不可替代时才做。目标是保留 JOINT 的编号稳定性，同时去掉主图最常被质疑的三点：部署两套网络（1.220× MAC 加冻结 A 的整卷推理）、级联混杂、训练时冻结 A 对见过的标注片预测得比部署时准。

**设计 [提案]。** 结构仍是 JOINT。训练时对**学生**的每个样本以概率 p（如 0.5）把两个参考残差置零（即 `reference_conditioning.py:343-347` 的两项乘 0），EMA 教师始终带参考。这样无标注样本上就有“带参考的教师 → 不带参考的学生”的伪标签监督，相当于把参考信息当作特权信息蒸馏给无参考路径。部署时只跑无参考路径：结构和计算量与 A 相同，不需要冻结 A。同一个检查点还能跑带参考路径，两条路径可以配对比较。

**与已有工作的差异。** 特权信息蒸馏是成熟思想：LUPI 用于乳腺 X 线肿瘤分割（arXiv 2402.06379，仅检索）；LAD 给教师输入加噪 GT（arXiv 2407.13254，路线图已读）；路线图 C2“宽上下文教师、窄上下文学生”是同一思路。新的只是“把病例锚点片和前后片的编号信息作为特权信息”。**新颖性低到中。**

**最小实验与成本。** JOINT-pd（p = 0.5）三种子，代码改动约 30 行（学生侧的残差置零开关和配置），训练成本同 JOINT。报告：无参考路径 vs A（三种子，有训练噪声）、带参考路径 vs 无参考路径（同检查点配对）、B0s 压力测试。

**风险。** 如果错号源于三片窗口里根本没有的信息，无参考的学生从伪标签里学不到它，最多学到更好的先验；参考丢弃可能让带参考路径变差；结果仍可能由 126/170 决定，必须同时报告 B0s。

**判定。** 无参考路径的灾难性错号 ≤ 1（63 次中）、B0s 压力测试上低于 A，且主 Dice ≥ A − 0.1pp → 主图改为“训练期参考、部署单网络”。

### 3.4 方向 D：逐层分级报告引导的文本模块（替代固定类名文本）

**动机。** 你计划的第二个模块是文本引导的像素级模块。现有文本（N7 等）每类一个固定提示，对每个病例都是同一个常量 [已核，`freqssl/encoder_text.py:32`，见多源文档 4.6]，打乱类别对应只掉 0.27pp [文档称]。近期脊柱文本工作也是类别级模板：QIMS 2025 的文本引导脊柱分割用 “This is a lumbar MRI slice showing [anatomical category]” 这类结构化提示，摘要里的消融是去掉文本模块（Visual-only）；我没读到随机向量对照，但该部分正文也没读完 [文献部分]；ATM-Net（SPIDER）和 CPS4（MICCAI 2026，半监督脊柱）也是类别级提示 [文献已读，见新颖性文档]。**SPIDER 里唯一的病例特异文本是逐椎间盘分级**：由一位肌骨放射科医生按 IVD 层级打分，包括 Modic、终板改变、滑脱、突出、变窄、膨出和 Pfirrmann；训练集 1240 个椎间盘中 Pfirrmann 4–5 占 31.5%（391/1240）[文献已读，SPIDER 表 3]。原文没写分级用的是哪个序列。

**设计 [提案]，分两种设定，论文里必须分表报告。**

1. **D-train（只训练期使用，部署不变）**：在 stride 8 特征上，按模型自己的层级后验把特征池化到每个椎间盘层级，加一个小头预测该层的 Pfirrmann（序数回归）和变窄/突出（二值）。所有 168 个训练病人都有分级，所以无标注病人也得到弱监督。这改变了问题设定（半监督 + 报告弱监督），不能和纯半监督方法并列。
2. **D-cond（推理时有报告）**：每例每层生成一句文本，如 “L4/L5 disc: Pfirrmann grade 4, narrowing, bulging”，用仓库已有的冻结 BiomedBERT/BiomedCLIP 文本编码器编码。沿用 N7 的组织路由：像素 u 的文本向量 z(u) = p_disc(u) · Σ_ℓ b(ℓ | disc, u)·e_ℓ，其中 b 是当前层级后验（截断梯度），再以零初始化门注入：F′ = F + tanh(g)·W[F; z]。这是“按层级路由的病例报告”，与固定类名文本有本质区别。

**与已有工作的差异。** 用报告监督分割：R-Super（arXiv 2507.05582）用 LLM 从报告中抽取肿瘤数量、位置、直径，转成体积损失和球形损失，只在训练期使用 [文献部分]；MS-RSuper（arXiv 2602.20994）把存在、大小、数量、位置转成损失 [文献已读，多源文档]。按层级抽取脊柱报告用于分级的有 DeepSPINE（arXiv 1807.10215）[文献已读，多源文档]。可能新的部分是“把逐层分级按模型自己预测的层级路由到像素”。**新颖性中，风险最高。**

**三道零训练门槛（任何一道不过就停）。**

1. **G1 层级对应**。用 D5b 的 C 项核对分级的 IVD 编号与掩膜椎间盘编号是否一致。历史脚本 `audit_spider_followup.py` 见[清理记录](comparison_experiments.md#2026-12-22-清理记录)。
2. **G2 退变是否影响分割**：用 A 三种子 `valid_step_6000.json` 里逐例逐类的 Dice，与分级按层级连接，看椎间盘 Dice 是否随 Pfirrmann 升高、变窄而下降（约 21 例 × 7 层 ≈ 150 个椎间盘，按病例做聚类 bootstrap）。没有明显关系，D 的动机就不成立。我找到的直接相关论文（PMC11372286，标题为 “Neural network segmentation of disc volume from magnetic resonance images and the effect of degeneration and spinal level”）没读到正文，不能引用其结论。
3. **G3 文本对照**：路线图 T0（随机向量替换文本，保持范数和类间余弦），再加“病人间打乱报告”。D-cond 相对两者都要 ≥ +0.3pp 才能主张报告语义。

**最小实验与成本。** 过门后：A、A+D-train、A+D-cond、A+D-cond（打乱报告）各三种子，约 9–12 次训练；文本编码离线缓存。

**风险。** 分级是对退变的描述，与“这块椎间盘的边界在哪里”只有间接关系；分级可能只覆盖部分层级；`overview.csv` 里的 `num_discs` 这类列很可能由掩膜数出，**绝不能**用于无标注病例（多源文档第 10 节）；推理需要报告，部署场景变窄。

---

## 4. 优先级与执行顺序

排序依据：每单位成本能改变多少决策。配对推理没有训练噪声，排在训练之前。

| 顺序 | 项 | 训练 | 谁做 | 决定什么 |
|---|---|---|---|---|
| 1 | A0 `resolution_ceiling.py`（valid；可选训练标注病例） | 否 | 你在集群上跑，回传 `report.md` | 转换是不是主要问题；所有组的绝对数字要不要重算 |
| 2 | 看一眼 SPIDER_126/170 的图像和 GT（历史文档 Z1） | 否 | 你，约半小时 | B 的风险第一条是否成立 |
| 3 | B0 + B0s 推理/解码脚本 | 否 | 我写，你跑 | JOINT 第二网络是否必要；主图编号部分怎么画 |
| 4 | A1 logit 双线性放大的配对推理 | 否 | 我可以和 B0 合成一个脚本 | 只改推理能拿回多少 |
| 5 | G2 椎间盘 Dice 与分级的相关分析（等 D5b） | 否 | 我写，你跑 | D 去留 |
| 6 | A2（nearest-exact、384）三种子 | 6 次 | 配置 + 两处 `mode` | 新基线 |
| 7 | B1 或 C（二选一，看 B0） | 3 次 | 我写代码 | 单网络编号模块 |
| 8 | A3 椎间盘细化头 | 3 次 | 视 A1/A2 | 主 Dice 的主要来源 |
| 9 | D（过三道门之后） | 9–12 次 | | 文本模块 |

另外，无论选哪个方向，**少标注协议 LS0**（8/17/34 例，`labelnum` 160/344/713，多源文档第 5 节）都是“半监督方法”主张的前提，可以和上面任何一步并行。

**如果全部顺利，论文主线可以是 [推断]：** 相对编号矢状脊柱 MRI 的半监督细粒度分割有两类主要失败，一是细薄椎间盘的边界（受网格分辨率和转换限制），二是整卷错号（平均 Dice 掩盖它）；分别用椎间盘边界细化（A3）和基于相对编号定义的卷级计数伪标签（B1，或 C 的特权参考）处理，部署单网络，并在视野压力测试和少标注设置下报告。JOINT-pos 在这条线里是对照，不是主方法。

## 5. 不建议做的

- **继续在 21 例开发集上改参考分支结构**（更多参考片、合并、同容量变体）：差异都由 SPIDER_126 决定（合并实验文档）。
- **Top-k 集成**：去掉 126/170 后只有 +0.06pp，约 3 倍 MAC（历史文档）。
- **固定类名文本的新变体**：每例输入相同，没有病例信息；要做文本就走方向 D。
- **新的序数 / 顺序结构头**：OAR 顺序链、序数头、因子化融合都已失败（多源文档 M5）。B 只用在解码和伪标签上，不加结构头。
- **把基础模型主干（DINOv3、MedSAM2 等）当作本项目的模块**：Dino U-Net（arXiv 2508.20909）、MedDINOv3（arXiv 2509.02379）、SemiSAM+（arXiv 2502.20749）、SSL-MedSAM2（arXiv 2512.11548）是近期的强基线方向 [仅检索或部分正文]，适合作为“强骨干上是否仍成立”的附加实验，但它们不针对第 1 节的失败模式；ViT 的 14/16 像素 patch 对 3–9 像素高的椎间盘可能更不利 [推断]。
- **用 TotalSpineSeg 当教师或初始化**：训练数据含 SPIDER 人工标签，会泄漏 valid/test。

## 6. 需要你回传的

1. `outputs/resolution_ceiling_20261202/report.md`（valid），以及可选的训练标注病例版本。
2. 上面那行 torch 核对命令的输出（`ok` 即可）。
3. 你看 SPIDER_126/170 的结论（视野内实际几节、是否有移行椎、方向是否正常）。
4. D5b 的 `report.md`（多源文档第 10 节，若已跑）。
5. 你倾向的论文主线：以平均 Dice 为主（先 A），还是以编号稳健性为主（先 B/C）。这决定第 3、4 步谁先写。

## 7. 参考文献与核实程度

| 文献 | 出处 | 核实 | 用在 |
|---|---|---|---|
| Lumbar spine segmentation in MR images: a dataset and a public benchmark（SPIDER） | Scientific Data 2024，[arXiv 2306.12217](https://arxiv.org/pdf/2306.12217) | 全文（本次重读：编号约定、表 3 分级统计、表 4/5 基线、无观察者间一致性） | 1、3.2、3.4 |
| torch.nn.functional.interpolate 文档 | [PyTorch 2.1](https://docs.pytorch.org/docs/2.1/generated/torch.nn.functional.interpolate.html) | 已读该注释 | 2.1 |
| Learning to Upscale 3D Segmentations in Neuroimaging | [arXiv 2505.21697](https://arxiv.org/html/2505.21697v2) | 部分正文（方法前半，结果未读） | 3.1 |
| Sparse Refinement for Efficient High-Resolution Semantic Segmentation | [arXiv 2407.19014](https://arxiv.org/pdf/2407.19014) | 仅检索 | 3.1 |
| Vertebrae and intervertebral discs segmentation using deep learning-based model in disability analysis | Frontiers in Medicine 2026，[DOI 10.3389/fmed.2026.1723191](https://public-pages-files-2025.frontiersin.org/journals/medicine/articles/10.3389/fmed.2026.1723191/xml) | 约 40% 正文（全监督，3D 粗分割 + 2D 细化；数据集来源正文与数据声明矛盾） | 3.1 |
| VERIDAH: Solving Enumeration Anomaly Aware Vertebra Labeling across Imaging Sequences | [arXiv 2601.14066](https://arxiv.org/abs/2601.14066) | 方法部分（新颖性文档已读） | 3.2 |
| SpineCLUE | [arXiv 2401.07271](https://arxiv.org/html/2401.07271v1) | 路线图已读 | 3.2 |
| Semi-Supervised Vertebra Segmentation and Identification in CT Images | Tomography 12(3):33, 2026，[MDPI](https://www.mdpi.com/2379-139X/12/3/33) | 约 40% 正文（新颖性文档） | 3.2 |
| TotalSpineSeg | [GitHub README](https://github.com/neuropoly/totalspineseg)；预印本 2025，DOI 10.13140/RG.2.2.31318.56649 | README 已读（两步设计、训练数据含 SPIDER） | 3.2、5 |
| Learning Using Privileged Information for segmenting tumors on digital mammograms | [arXiv 2402.06379](https://arxiv.org/abs/2402.06379) | 仅检索 | 3.3 |
| Make a Strong Teacher with Label Assistance（LAD） | [arXiv 2407.13254](https://arxiv.org/pdf/2407.13254) | 路线图已读 | 3.3 |
| Learning Segmentation from Radiology Reports（R-Super） | [arXiv 2507.05582](https://arxiv.org/html/2507.05582v1) | 约 40% 正文（摘要、引言、体积损失）；venue 未在正文核实 | 3.4 |
| Multimodal MRI Report Findings Supervised Brain Lesion Segmentation with Substructures（MS-RSuper） | [arXiv 2602.20994](https://arxiv.org/pdf/2602.20994) | 多源文档已读 | 3.4 |
| Text-guided multimodal deep learning in MRI for spinal structures segmentation and lumbar abnormalities identification | QIMS 2025;15(10):9710–9728，[PMC12514601](https://pmc.ncbi.nlm.nih.gov/articles/PMC12514601/) | 约 44% 正文（提示模板、数据集）；融合结构与消融细节来自摘要式提取 | 3.4 |
| ATM-Net | [arXiv 2504.03476](https://arxiv.org/html/2504.03476v1) | 新颖性文档约 75% 正文 | 3.4 |
| CPS4: Class Prompt Driven Semi-supervised Spine Segmentation | MICCAI 2026，[会议页](https://papers.miccai.org/miccai-2026/0214-Paper0946.html) | 新颖性文档读过 arXiv 全文；会议页仅检索 | 3.4 |
| Neural network segmentation of disc volume from MR images and the effect of degeneration and spinal level | [PMC11372286](https://pmc.ncbi.nlm.nih.gov/articles/PMC11372286/) | **未读**（人机验证拦截），只引用标题 | 3.4 G2 |
| Dino U-Net；MedDINOv3；SemiSAM+；SSL-MedSAM2 | [2508.20909](https://arxiv.org/html/2508.20909v1)、[2509.02379](https://arxiv.org/html/2509.02379v1)、[2502.20749](https://arxiv.org/html/2502.20749v1)、[2512.11548](https://arxiv.org/html/2512.11548v1) | 仅检索；SSL-MedSAM2 新颖性文档部分正文 | 5 |

检索时间 2026-12-02，以英文关键词为主。“没检到”只说明在这些检索里没找到。

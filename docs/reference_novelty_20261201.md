# JOINT-pos 参考片模块：文献辨识度核查

2026-12-01。对象是 `claud_research` 上 e73565a 恢复的 JOINT-pos（`reference_sources: case_neighbors`）。本文只做文献对比和写作建议，没有新实验。“没检到”只说明在第 6 节列出的检索范围内没找到，不等于不存在。

> 2026-12-28 补记。后续检索找到 [PromptFix（ICME 2026）](https://github.com/kamenrideer/PromptFix)，已在 SPIDER 上研究半监督细粒度分割。下文保留原检索记录。引用时请参照[新调研中的提示来源与划分核查](comparison_models_20261228.md#promptfix--icme-2026)。

## 0. 结论（先说缺陷）

| 候选创新点 | 最近的已有工作 | 判定 |
|---|---|---|
| ① 按 SI 高度的位置键（K 不读图像） | HANet（CVPR 2020）按行汇总 + 高度位置编码；AOT（NeurIPS 2021）局部注意力的可学习相对位置；Roy 等（MedIA）按体内相对位置配对支持片 | **部分新**。没检到“K 只含坐标、V 含标签”的跨片注意力；但它在数学上退化为按 SI 行的先验，与 HANet 及我们自己的 P1（行先验 FiLM）很接近 |
| ② 冻结教师的概率作 V | STM（ICCV 2019）记忆编码器输入“帧 + 掩膜概率”；PAM（npj Digit Med 2025）同卷引导片掩膜作 V；UniPro（arXiv 2026）`MaskEncoder(Concat[I_ref, M_ref])`；SAM 2 记忆编码器；auto-context、nnU-Net cascade；SPIDER 上的 SpineSegDiff（MIDL 2025）用预训练 nnU-Net 的预分割作输入 | **已有**。唯一的变化是“V 来自另一个冻结的同构模型”，这正是级联混杂的来源，不宜当创新点 |
| ③ 病例参考片与前后片两路独立融合 | FEELVOS（CVPR 2019）、CFBI（ECCV 2020）：首帧全局匹配 + 前一帧窗口内局部匹配，两路分开；AOT：长期注意力（参考帧）+ 短期注意力（t−1，15×15 局部窗口）两个独立注意力 | **已有**。拓扑几乎相同；我们的 MERGE < JOINT 只是在 1 个病人上重复了视频分割里已有的设计选择 |

总体判断：

1. **结构层面辨识度低。** 三点中只有 ① 没检到同构先例，而且 ① 的实际作用比“注意力”弱得多（见第 1 节第 3 条）。审稿人很可能把整个模块看成“视频目标分割的长/短期记忆 + 级联输入”在脊柱上的移植。
2. **能主张的是任务层面的组合和分析。** 在半监督、相对编号的矢状位脊柱细粒度分割中，利用“同一卷的矢状片共享 SI 坐标”这一几何事实，把病例锚点片上的编号分布按高度传给每张片，以减少整卷错号。检索范围内没找到这一组合，也没找到在 SPIDER 上做半监督的工作。但这是“适配 + 失败模式分析”型贡献，不是新结构。
3. **证据仍只有 2 个病人。** A 的 5 次严重错号（条件错号率 > 5%）全部来自 SPIDER_126 和 SPIDER_170；JOINT 在这两例的 6 次运行中都没有严重错号（`per_case.csv` 复核）。若把 63 次运行当独立样本，0/63 对 5/63 的 Fisher 单侧 p≈0.029；但同一病例的三个种子高度相关，有效样本接近 2 个病人，这个 p 值不能用。
4. **最大的归因风险是级联。** 两个分支的 V 都含冻结 A 的预测。在排除“只是把 A 的预测再喂一次”之前，参考片本身的作用无法主张。第 5 节的 C1、C2 是决定这个模块能否写成创新点的两项对照。

## 1. 代码核对：实际设计

以下逐条对照 `freqssl/reference_conditioning.py` 和 `freqssl/reference_data.py`，有几处与此前的口头描述不同。

1. **病例参考片不是固定的中间片。** 推理时取冻结 A 预测椎管（类 10）面积最大的片，并列取靠近中点者（`reference_data.py:37`）；训练时从“预测前景面积 ≥ 本例最大值 10%”的片中随机抽，尽量排除目标片（`reference_data.py:46`、`:181`，配置 `reference_sampling: random`）。这实际上近似正中矢状面，不是索引中点。
2. **V 不只是概率。** `MaskEncoder` 输入是参考原图 + 冻结 A 的 20 类概率共 21 通道（`reference_conditioning.py:36`），与 STM、UniPro 的记忆编码器输入形式相同。
3. **位置键使注意力退化为“按行汇总”。** Q = 内容投影 + SI 位置编码（`:152`），K 只有 SI 正弦位置编码（`:158`；病例分支保留 `content*0 + PE` 写法），再加按头学习的相对行偏置（`:84`，初值 `−0.5(Δ/window)²`）。因为 K 不含内容，同一 SI 行上所有 AP 位置的 logit 相同，所以输出等于“参考片 V 在每个 SI 行沿 AP 求平均，再由查询内容在 ±2 行（stride 8，28 行中取 5 行）或 ±1 行（stride 16，14 行中取 3 行）里做软选择”。传过去的是一条 SI 方向的特征剖面，AP 方向的信息完全丢失。腰椎前凸使椎间盘倾斜，同一 SI 行在前后方向可能跨两个节段，这个剖面在倾斜处会被平均模糊 [推断，未量化]。
4. **前后片分支等价于两片 V 的平均。** i−1、i+1 的 K 完全相同，放进同一个 softmax 后两片权重相等（`neighbor_bank`，`:278`；联合实验文档第 1.4 条已核）。
5. **两路独立。** 两个 `MaskEncoder`、两套注意力、两个 softmax，残差分别乘 `tanh(g)` 后加到 CRF 输出上（`:345`、`:347`），门零初始化（`:83`）。
6. **训练与部署。** 冻结 A 不是 Mean Teacher 的 EMA 教师，是另一个已训练好的 A（同 seed）；部署需要 A 和 JOINT 两套权重；训练时 A 对训练片的预测比部署时准（见过其中的标注片）。

## 2. 逐点对比

### 2.1 ① SI 位置键

**我们做的：** 跨片注意力的 K 只含目标与参考共享的 SI 坐标，不读参考片外观；V 携带参考片（冻结 A 的）编号概率。

**最近的已有工作：**

- **HANet**（Choi 等，CVPR 2020）。原文动机是 “the class distribution has significant dependency on a vertical position”（§1）。做法是沿宽度方向池化成每行一个向量，加位置编码，输出“每行一组通道缩放系数”（§3.1）。与我们的共同点是“类别分布依赖高度，按行汇总 + 高度位置编码”；不同点是 HANet 用同一张图的特征、乘性通道注意力，我们从另一张片的标签特征按高度读取、加性残差。[方法部分已读]
- **Coordinate Attention**（Hou 等，CVPR 2021）沿 H、W 分别做一维池化以保留位置信息。[方法部分已读] 与按行汇总同类。
- **Synthesizer**（Tay 等，ICML 2021）表明不依赖 query–key 内容交互的注意力权重也能有竞争力。[仅摘要] 可用来解释“位置键”不必然弱，但也说明“去掉内容键”本身不新。
- **AOT** 的短期注意力在 15×15 局部窗口内使用可学习相对位置编码（§5），K 仍来自外观。[方法部分已读] 我们的“窗口 + 相对行偏置”与此同类。
- **Roy 等，“Squeeze & Excite” Guided Few-Shot Segmentation of Volumetric Images**（MedIA）把体积沿扫描方向等分成若干组，按组号（即体内相对位置）配对支持片与查询片，支持片图像 + 标签作为条件臂的输入。[§3.2 已读；分组配对细节仅来自摘要式提取，组内是否还按外观挑选未核] 这是“按体内位置建立对应、标签作条件”的较早先例，但对应是跨病例、片级的。
- **CAT-Net**（IEEE TMI，venue 来自 CSAM 的参考文献）对切片索引加位置编码，在整卷切片间做注意力，Q/K/V 全是图像特征。[方法部分已读] 位置编码的是切片轴，不是片内 SI 高度。
- **Anatomical Positional Embeddings**（arXiv 2024）自监督学习体素级解剖坐标，用于定位和检索，未见用作分割注意力的键。[摘要 + 部分正文]
- 仓库自己的 **P1 行先验 FiLM**（`RowFiLM`，2026-11-25 v2）就是“沿 AP 平均参考片概率、按 SI 广播后 FiLM”，与 KV-pos 退化后的形式非常接近。

**判定：部分新。** 没检到“K 只含片内坐标、V 含参考片标签”的跨片注意力。但审稿人会问：既然退化为行先验，为什么要注意力？这需要 KV-pos 明显优于 P1 和图像键 KV（v2 协议包含这三组，但仓库里没有它们的结果，是否训练过需要确认），以及 SI 平移干预使收益消失（第 5 节 C6）。

**写法：** 不要写“提出位置键注意力”。可以写“利用同卷矢状片共享 SI 坐标，以坐标而非外观建立对应，把锚点片的编号剖面传到每张片；外观对应在相邻片之间几乎恒等、在远离锚点的片上又不可靠，坐标对应避开了这两点”。后半句是动机假设，需要用 KV 对 KV-pos 的结果支撑。

### 2.2 ② 冻结教师概率作 V

**最近的已有工作：**

- **STM**（Oh 等，ICCV 2019）：记忆编码器输入 “an RGB frame and the object mask”，掩膜是 0 到 1 的概率图；V 来自该编码器，K 来自骨干特征；先前帧用的是网络自己的未阈值化概率（§3.1、§3.5）。[全文已读] 我们的 `MaskEncoder(image, probabilities)` 与此同构。
- **PAM**（npj Digital Medicine 8:753, 2025）：同一卷内，K 来自引导片图像、Q 来自相邻片、引导片掩膜经 mask encoder 作 V，逐片传播（Fig. 2b）。[约 40% 正文已读] 这是医学体积里“同卷参考片掩膜作 V”的直接先例。
- **UniPro**（arXiv 2610.06938，未印出 venue）：`V^ref = MaskEncoder(Concat[I_ref, M_ref])`，K 为参考片编码器特征，传播模式下支持集来自同一卷已分割的片，并有回到种子片的循环一致（§3.2、§3.3）。[部分正文已读] v2 文档已注明借鉴它。
- **SAM 2**（arXiv 2408.00714）：记忆编码器把预测掩膜下采样后与帧嵌入逐元素相加（§4）。[约 1/3 正文已读] **Medical SAM 2**（arXiv 2408.00874）、**MedSAM2**（arXiv 2504.03600）把 3D 切片当视频，MedSAM2 在中间片给框再双向传播。[部分正文已读]
- **AOT** 把掩膜的身份嵌入加到 V 上（Eq. 4），K 只来自视觉特征。[方法部分已读]
- **级联输入**：auto-context（Tu & Bai，TPAMI 2010；所读 PDF 为作者预印本）在后续阶段同时输入图像特征和上一阶段概率图（§3.3）[已读]；nnU-Net cascade 把低分辨率阶段的分割以 one-hot 通道输入第二阶段（arXiv 1809.10486，§2.1）[已读]；FEELVOS 把前一帧预测直接作输入（§3，Table 6 “PFP”）[全文已读]。
- **脊柱 / SPIDER 上**：SpineSegDiff（MIDL 2025）在 SPIDER 上用预训练 nnU-Net 的预分割作扩散模型输入 [全文已读]；MorphSAM（arXiv 2506.13094）先用预训练 U-Net 得到粗掩膜，再配准跨受试者图谱标签作提示 [部分正文]。
- **半监督里用冻结模型**：SSL-MedSAM2（arXiv 2512.11548）用冻结 MedSAM2 从标注片传播掩膜生成伪标签，再训练 nnU-Net；冻结模型的输出是伪标签目标，不是学生的条件输入。[部分正文已读] MICCAI 2025 的 Spatial Aggregation for Semi-supervised Active Learning 在半监督中从相邻已标注片做跨片交叉注意力，K/V 由图像 + GT 标签构成（据作者 rebuttal）。[仅页面摘要、审稿与 rebuttal]

**判定：已有。** “参考片的掩膜或概率经掩膜编码器作 V”在 2019 年的 STM 已是标准做法，医学同卷版本有 PAM、UniPro。“上一阶段模型的预测作输入”是 auto-context 和 nnU-Net cascade。我们唯一的变化是“V 来自另一个冻结的同构模型，而学生自己是 Mean Teacher”，这在写作上只能算实现选择。更重要的是，它恰好是级联混杂的来源：收益可能来自“两个模型的集成”，而不是参考片。

**写法：** 正面承认借鉴 STM/UniPro 的记忆编码器，明确说 V 来自冻结 A，并把“自参考 / 输入拼接级联 / 集成”三项对照（第 5 节 C1–C3）放进主表。

### 2.3 ③ 两路独立分支

**最近的已有工作：**

- **FEELVOS**（CVPR 2019）：对首帧做全局匹配、对前一帧在 k=15 的窗口内做局部匹配，两路距离图分别送入分割头；把前一帧局部匹配换成全局匹配，J&F 从 69.1 降到 64.2（Table 6）。[全文已读]
- **CFBI**（ECCV 2020）：沿用 FEELVOS 的全局（首帧）+ 局部（前一帧，多窗口）匹配，并加入背景匹配（§3.1）。[约 80% 正文已读]
- **AOT**（NeurIPS 2021）：LSTT 中 “long-term attention” 聚合参考帧和存储帧，“short-term attention” 只看 t−1 帧的 λ×λ 邻域（λ=15），两者是各自独立的注意力（§4.2、§5）。[方法部分已读] 这与 JOINT 的“病例参考片分支 + 前后片窗口分支”拓扑几乎一致。
- **STM** 则把所有记忆帧拼进一个 softmax（§3.1–3.2）[全文已读]，对应我们的 MERGE-pos。
- **CSA-Net**（arXiv 2405.00130）对前一片、后一片各用一个交叉注意力模块，Q/K/V 都是图像特征。[主体已读]

**判定：已有。** “全局参考 + 局部邻帧、分开融合”是视频目标分割 2019–2021 年的成熟设计。JOINT 优于 MERGE 与这条文献线一致，可以引用 FEELVOS/AOT 作为先验支持，但不能作为新发现；而且我们的差异只来自 SPIDER_126 一例。

## 3. 任务与数据集层面的相近工作

| 工作 | 数据 | 维度 / 监督 | 与本模块相关的点 |
|---|---|---|---|
| SPIDER 数据集与基准（Sci Data 2024） | SPIDER | 3D，全监督 | 椎体编号是相对编号：“labelled from the bottom up with the most caudal lumbar vertebra labelled as 1”。基线 IIS 把已分出的椎体和椎间盘掩膜作为额外输入通道逐节推进，nnU-Net 3D 与之接近 |
| ATM-Net（arXiv 2504.03476） | MRSpineSeg、SPIDER | 2D，全监督 | SPIDER 19 类 Dice 79.39%；文本提示里编码“切片位于上/中/下三分之一”和层级名。“位置先验 + SPIDER 细粒度”已有人用文本形式做过 |
| SpineSegDiff（MIDL 2025） | SPIDER | 2D 为主，全监督 | 预训练 nnU-Net 预分割作输入 |
| Pioneering Precision（arXiv 2409.06018） | SPIDER | 2D，全监督 | 只分 4 类（不分节段），与细粒度任务不可比 |
| SSHSNet（arXiv 2203.12151；期刊版 ScienceDirect 2023） | MRSpineSeg | 2.5D + 3D，半监督（CPS） | 20 类细粒度；有片间注意力（CTAM）；无标注数据用的是测试集（直推式） |
| CPS4（arXiv 2606.15802） | MRSpineSeg | 2D，Mean Teacher | 用视觉-语言模型生成类别图作伪标签；无跨片、无参考片 |
| Tomography 2026, 12(3):33 | VerSe（CT） | 3D，半监督 | 识别率 97.5%；用连通域后处理保证编号连续 |
| VERIDAH（European Radiology，2026） | 内部 CT、NAKO T2w | 3D，全监督 | 推理期动态规划保证编号序列合法，处理 6 节腰椎等变异 |
| Windsor 等，Context-Aware Transformers（arXiv 2206.13173） | 内部 MR、Genodisc | 2D 编码 + 跨椎体注意力 | 给每个椎体加“节段”嵌入 |

要点：

- 检索范围内**没找到在 SPIDER 上做半监督分割的工作**，也没找到在 2D/2.5D 半监督细粒度脊柱分割里专门报告“整卷错号”的工作。这是本模块能占的位置，但它属于任务设定与分析，不属于结构。
- 编号合法性的**推理期约束**（VERIDAH 的动态规划、Tomography 2026 的连通域）是我们必须对比的廉价替代：如果对 A 做卷级编号一致化后处理就能消掉同样的严重错号，模块的必要性就不成立。
- SPIDER 官方基线是 3D 的。2.5D 方法要回答“为什么不直接用 3D”，至少需要同划分上的 3D nnU-Net 对照。

## 4. 建议的贡献表述

**推荐（如果第 5 节 C1–C4 支持）：** 把论文重心放在“失败模式 + 针对性模块”上，而不是“新注意力结构”。

1. 分析：半监督 2D/2.5D 细粒度脊柱分割的主要灾难性失败是整卷错号（相对编号整体偏移），平均 Dice 掩盖了它；预先登记“严重错号次数”为第二主指标。
2. 方法：以病例锚点片（冻结 A 预测椎管面积最大的片）为编号来源，利用同卷矢状片共享 SI 坐标，以坐标键而非外观键把锚点片的编号剖面传到每张片；另一路传前后片信息。明确写出借鉴 STM/UniPro 的记忆编码器和 FEELVOS/AOT 的长短期分离。
3. 证据：在 test 上报告严重错号的病例数（不是运行次数），附自参考、级联、集成、后处理四类对照。

**不要写的说法：**

- “提高平均 Dice”（区间跨 0，增益几乎全来自 SPIDER_126）。
- “首次提出参考片 / 跨片注意力 / 双分支记忆”（第 2 节均有先例）。
- “位置键注意力”作为通用结构贡献（退化为行先验，见 2.1）。
- “部署代价小”（需要两套权重，计数 MAC 为 A 的 1.22 倍，另加冻结 A 的整卷推理）。

**如果 C1（自参考）或 C2（输入拼接级联）与 JOINT 持平：** 那么收益主要来自级联，模块应降为消融或工程组件，论文的主创新需要放在别处（例如路线图里的 L1/L2 卷级编号约束）。

## 5. 审稿人会要求的对照

按“先零训练、后训练”排序。已知的三项是 C1、C10、C11。

| # | 对照 | 排除什么 | 成本 | 现状 |
|---|---|---|---|---|
| C5 | 推理时关闭分支（门置 0，单独关病例分支 / 前后片分支） | 收益是否真来自分支输出 | 零训练 | v2 的 `analyze_reference_conditioning.py` 有 `disabled`，只覆盖病例分支；JOINT 需扩展 [未核能否直接加载 JOINT] |
| C6 | 推理时 SI 平移参考坐标、换成其他病例参考片、同例随机参考片、索引中点 | 是否用到“同一病例”和“同一高度”的信息；位置键是否必要 | 零训练 | v2 脚本有 `row_shift`、`other_case`、`same_case_random`、`middle`，同上需扩展 |
| C7 | 对 A 做卷级编号一致化后处理（跨片多数投票，或 VERIDAH 式序列约束） | 严重错号能否不靠新模块就消除 | 零训练 | 未实现 |
| C1 | 目标片自参考：同一分支的 V 换成冻结 A 对目标片自身的预测 | 收益只是“把 A 的预测再输入一次” | 训练 3 种子 | 已知待做 |
| C2 | 输入拼接级联：把冻结 A 对 i−1、i、i+1（及锚点片剖面）的概率直接拼到输入或 stride 8/16 特征，不用注意力 | 为什么需要注意力；auto-context / nnU-Net cascade 基线 | 训练 3 种子 | 新增，最关键 |
| C3 | 算力对等的集成：A 两个种子平均、或冻结 A 与学生平均 | JOINT 部署用两套网络，对单个 A 不公平 | 零训练（已有检查点） | 新增 |
| C4 | 图像键 KV、行先验 P1 与 KV-pos 的三种子对比 | 位置键是否优于外观键和更简单的行先验 | 若 v2 已训练则零成本 | v2 协议包含这三组；仓库里没有结果，是否训练过需要确认 |
| C8 | 交叉拟合的冻结教师（A 在其他折上训练，再预测训练片）或用 EMA 自身预测 | 训练时参考概率比部署时准造成的偏差 | 训练 | 未做 |
| C9 | 同划分 3D nnU-Net（或 3D U-Net）基线，以及更低标注比例 | 2.5D 方法的必要性；半监督设定下是否仍有效 | 训练 | 低标注协议 LS0 已在多源文档中提出 |
| C10 | 在 test 上预先登记“严重错号”（条件错号率 > 5%）的**病例数** | 只在开发集 2 例上看到效果 | 读 test 一次 | 已知待做；阈值已由用户确认 |
| C11 | 同容量 JOINT（两分支各减半宽度，总参数与单分支相同） | 增益来自参数多 | 训练 3 种子 | 已知待做；结果仍可能只由 126 决定 |
| C12 | 报告注意力的行偏移分布和门的大小 | 模块是否真在按高度读取 | 零训练 | 代码已有 `observe` 记录 |

统计上建议：以病人为单位报告（每例先平均种子），严重错号报“病例数 / 总病例数”而不是运行次数；同时给出去掉 SPIDER_126、170 后的平均 Dice，避免单例主导。

## 6. 检索范围与核实说明

检索主题：2.5D 与相邻片上下文、跨片注意力（医学）；参考片 / 支持片 / 记忆库注意力（视频目标分割、SAM 2 系）；同卷掩膜传播（Sli2Vol 系、PAM、UniPro）；位置或解剖坐标作键、高度先验；上一阶段预测作输入（auto-context、cascade）；半监督中的跨片信息与冻结模型；椎体编号与 SPIDER 上的工作。检索时间 2026-12-01，以英文关键词为主，未系统检索中文期刊和 2026 年 MICCAI 全部论文。

核实等级：[全文已读]、[方法部分已读]、[部分正文]、[仅摘要/页面]。所有条目都通过检索确认存在，并至少读过摘要页。失败与限制：CFF 的 arXiv 页面这次被限流未读到（仓库早期文档已引用）；Sli2Vol+ 的 WACV PDF 取不到，改读 arXiv 版；SAM 2 的“时间位置编码只加在非提示帧”只来自摘要式提取，正文未核，本文未使用该点。venue 只在页面或官方链接印出时写明，其余写 arXiv 编号。

## 7. 参考文献

| # | 标题 | 出处 | 链接 | 核实 | 关系 |
|---|---|---|---|---|---|
| 1 | Associating Objects with Transformers for Video Object Segmentation (AOT) | NeurIPS 2021 | [arXiv 2106.02638](https://arxiv.org/abs/2106.02638) | 方法部分 | ③ 长/短期独立注意力；② 掩膜身份嵌入加到 V |
| 2 | FEELVOS: Fast End-to-End Embedding Learning for Video Object Segmentation | CVPR 2019 | [CVF](https://openaccess.thecvf.com/content_CVPR_2019/html/Voigtlaender_FEELVOS_Fast_End-To-End_Embedding_Learning_for_Video_Object_Segmentation_CVPR_2019_paper.html) | 全文 | ③ 首帧全局 + 前帧局部；② 前帧预测作输入 |
| 3 | Collaborative Video Object Segmentation by Foreground-Background Integration (CFBI) | ECCV 2020 | [ECVA](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/3385_ECCV_2020_paper.php) | 约 80% 正文 | ③ |
| 4 | Video Object Segmentation using Space-Time Memory Networks (STM) | ICCV 2019 | [CVF PDF](https://openaccess.thecvf.com/content_ICCV_2019/papers/Oh_Video_Object_Segmentation_Using_Space-Time_Memory_Networks_ICCV_2019_paper.pdf) | 全文 | ② 帧 + 掩膜概率的记忆编码器；单 softmax 对应 MERGE |
| 5 | Cars Can't Fly up in the Sky: Improving Urban-Scene Segmentation via Height-driven Attention Networks (HANet) | CVPR 2020 | [CVF PDF](https://openaccess.thecvf.com/content_CVPR_2020/papers/Choi_Cars_Cant_Fly_Up_in_the_Sky_Improving_Urban-Scene_Segmentation_CVPR_2020_paper.pdf) | 方法部分 | ① 高度相关的类别先验 |
| 6 | Coordinate Attention for Efficient Mobile Network Design | CVPR 2021 | [CVF PDF](https://openaccess.thecvf.com/content/CVPR2021/papers/Hou_Coordinate_Attention_for_Efficient_Mobile_Network_Design_CVPR_2021_paper.pdf) | 方法部分 | ① 一维池化保位置 |
| 7 | Synthesizer: Rethinking Self-Attention for Transformer Models | ICML 2021 | [PMLR](https://proceedings.mlr.press/v139/tay21a.html) | 仅摘要 | ① 无内容交互的注意力 |
| 8 | 'Squeeze & Excite' Guided Few-Shot Segmentation of Volumetric Images | Medical Image Analysis | [arXiv 1902.01314](https://arxiv.org/abs/1902.01314v1)，DOI 10.1016/j.media.2019.101587 | §3.2 已读，配对细节为提取摘要 | ① 按体内位置配对；② 标签作条件 |
| 9 | CAT-Net: A Cross-Slice Attention Transformer Model for Prostate Zonal Segmentation in MRI | IEEE TMI（据 CSAM 参考文献） | [arXiv 2203.15163](https://arxiv.org/pdf/2203.15163) | 方法部分 | 切片索引位置编码、整卷跨片注意力 |
| 10 | CSAM: A 2.5D Cross-Slice Attention Module for Anisotropic Volumetric Medical Image Segmentation | WACV 2024 | [CVF PDF](https://openaccess.thecvf.com/content/WACV2024/papers/Hung_CSAM_A_2.5D_Cross-Slice_Attention_Module_for_Anisotropic_Volumetric_Medical_WACV_2024_paper.pdf) | 全文 | 整卷跨片注意力，仅图像特征 |
| 11 | A Flexible 2.5D Medical Image Segmentation Approach with In-Slice and Cross-Slice Attention (CSA-Net) | arXiv 2024 | [arXiv 2405.00130](https://arxiv.org/html/2405.00130v1) | 主体 | ③ 前后片各一个模块 |
| 12 | MOSformer: Momentum Encoder-based Inter-slice Fusion Transformer for Medical Image Segmentation | arXiv | [arXiv 2401.11856](https://arxiv.org/html/2401.11856v4) | 方法部分 | 2.5D 片间窗口注意力 |
| 13 | Adjacent Slice Feature Guided 2.5D Network for Pulmonary Nodule Segmentation | arXiv 2022 | [arXiv 2211.10597](https://arxiv.org/pdf/2211.10597) | 全文 | 相邻片特征引导 |
| 14 | SAM 2: Segment Anything in Images and Videos | arXiv 2024 | [arXiv 2408.00714](https://arxiv.org/abs/2408.00714) | 约 1/3 正文 | ② 记忆编码器融合预测掩膜 |
| 15 | Medical SAM 2: Segment Medical Images as Video via Segment Anything Model 2 | arXiv 2024 | [arXiv 2408.00874](https://arxiv.org/html/2408.00874v2) | 部分正文 | 切片当视频帧 |
| 16 | MedSAM2: Segment Anything in 3D Medical Images and Videos | arXiv 2025 | [arXiv 2504.03600](https://arxiv.org/html/2504.03600v1) | 部分正文 | 中间片出发双向传播 |
| 17 | PAM: a propagation-based model for segmenting any 3D objects across multi-modal medical images | npj Digital Medicine 8:753, 2025 | [Nature](https://www.nature.com/articles/s41746-025-02087-y) | 约 40% 正文 | ② 同卷引导片掩膜作 V |
| 18 | UniPro: Unified Multi-Mode Medical Image Segmentation from 2D Images to 3D Volumes via Propagation | arXiv | [arXiv 2610.06938](https://arxiv.org/html/2610.06938v2) | 部分正文 | ② `MaskEncoder(I_ref, M_ref)`；同卷传播 |
| 19 | SSL-MedSAM2: A Semi-supervised Medical Image Segmentation Framework Powered by Few-shot Learning of SAM2 | arXiv 2025 | [arXiv 2512.11548](https://arxiv.org/html/2512.11548v1) | 部分正文 | 半监督中的冻结模型（作伪标签） |
| 20 | Spatial Aggregation for Semi-supervised Active Learning in 3D Medical Image Segmentation | MICCAI 2025 | [MICCAI](https://papers.miccai.org/miccai-2025/0849-Paper1281.html) | 仅页面、审稿、rebuttal | 半监督跨片注意力，K/V 含 GT 标签 |
| 21 | Sli2Vol: Annotate a 3D Volume from a Single Slice with Self-Supervised Learning | Springer LNCS 2021，DOI 10.1007/978-3-030-87196-3_7 | [arXiv 2105.12722](https://arxiv.org/pdf/2105.12722) | 方法部分 | 相邻片亲和矩阵传播掩膜 |
| 22 | Sli2Vol+: Segmenting 3D Medical Images Based on an Object Estimation Guided Correspondence Flow Network | WACV 2025 | [arXiv 2411.13873](https://arxiv.org/abs/2411.13873) | 正文 | 训练时伪标签进入 K/Q 特征 |
| 23 | Collaborative Learning for Annotation-Efficient Volumetric MR Image Segmentation | arXiv 2023 | [arXiv 2312.10978](https://arxiv.org/pdf/2312.10978) | 正文 | 中心标注片经配准传播 |
| 24 | Auto-Context and Its Application to High-Level Vision Tasks and 3D Brain Image Segmentation | IEEE TPAMI 2010（所读为预印本） | [作者 PDF](https://pages.ucsd.edu/~ztu/publication/pami_autocontext.pdf) | §3.3 | ② 级联概率图输入 |
| 25 | nnU-Net: Self-adapting Framework for U-Net-Based Medical Image Segmentation | arXiv 2018（期刊版 Nature Methods 2021） | [arXiv 1809.10486](https://arxiv.org/abs/1809.10486) | §2.1 | ② cascade |
| 26 | Anatomical Positional Embeddings | arXiv 2024 | [arXiv 2409.10291](https://arxiv.org/abs/2409.10291) | 摘要 + 部分正文 | ① 解剖坐标嵌入 |
| 27 | Lumbar spine segmentation in MR images: a dataset and a public benchmark (SPIDER) | Scientific Data 2024 | [Nature](https://www.nature.com/articles/s41597-024-03090-w)，[arXiv 2306.12217](https://arxiv.org/abs/2306.12217) | 全文 | 相对编号；IIS 基线 |
| 28 | ATM-Net: Anatomy-Aware Text-Guided Multi-Modal Fusion for Fine-Grained Lumbar Spine Segmentation | arXiv 2025 | [arXiv 2504.03476](https://arxiv.org/html/2504.03476v1) | 约 75% 正文 | SPIDER 细粒度 + 文本位置先验 |
| 29 | Enhancing Low Back Pain Assessment with Diffusion Models for Lumbar Spine MRI Segmentation (SpineSegDiff) | MIDL 2025 | [arXiv 2608.04906](https://arxiv.org/pdf/2608.04906) | 全文 | SPIDER；预分割作输入 |
| 30 | Pioneering Precision in Lumbar Spine MRI Segmentation with Advanced Deep Learning and Data Enhancement | arXiv 2024 | [arXiv 2409.06018](https://arxiv.org/pdf/2409.06018) | 部分正文 | SPIDER 4 类 |
| 31 | Semi-Supervised Hybrid Spine Network for Segmentation of Spine MR Images (SSHSNet) | arXiv 2022；期刊版 2023 | [arXiv 2203.12151](https://arxiv.org/pdf/2203.12151)，[ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0895611123000630) | 正文 | 半监督细粒度脊柱、片间注意力 |
| 32 | CPS4: Class Prompt driven Semi-Supervised Spine Segmentation with Class-specific Consistency Constraint | arXiv 2026 | [arXiv 2606.15802](https://arxiv.org/pdf/2606.15802) | 全文 | 半监督脊柱 2D MT |
| 33 | Semi-Supervised Vertebra Segmentation and Identification in CT Images | Tomography 12(3):33, 2026 | [MDPI](https://www.mdpi.com/2379-139X/12/3/33) | 约 40% 正文 | 半监督 + 编号连续后处理 |
| 34 | VERIDAH: Solving Enumeration Anomaly Aware Vertebra Labeling across Imaging Sequences | European Radiology | [arXiv 2601.14066](https://arxiv.org/abs/2601.14066) | 方法部分 | 推理期序列约束 |
| 35 | Context-Aware Transformers For Spinal Cancer Detection and Radiological Grading | arXiv 2022 | [arXiv 2206.13173](https://arxiv.org/pdf/2206.13173) | 全文 | 节段嵌入 |
| 36 | MorphSAM: Learning the Morphological Prompts from Atlases for Spine Image Segmentation | arXiv 2025 | [arXiv 2506.13094](https://arxiv.org/html/2506.13094v2) | 约半篇 | 跨受试者图谱标签作提示；预训练模型粗掩膜 |

# LevelKey 应该和哪些模型比较

2026-12-28 · SPIDER `for_next`，矢状位 T2，按病例给出 10% 或 20% 完整标注。输出含背景、9 个椎体、椎管和 9 个椎间盘。编号按[数据集的相对顺序](https://arxiv.org/pdf/2306.12217)从尾侧起算。

**首轮建议复现 SSHSNet、AD-MT 和医学版 UniMatch，另训一个只用同预算标注病例的 3D nnU-Net v2。** 如果只够做三个外部模型，先保留 SSHSNet、AD-MT 和 3D nnU-Net。前两项分别检验跨片建模和伪标签筛选，第三项检验直接利用三维上下文的效果。

**最相近的已有工作是 PromptFix。** 它也在 SPIDER 上做半监督细粒度分割，补充了[12 月 1 日的检索记录](reference_novelty_20261201.md#3-任务与数据集层面的相近工作)。论文中应引用它，避免宣称首次在 SPIDER 上研究半监督分割。其公开实现需要先改提示来源才能参加同条件比较。

## 首轮外部模型

| 模型 | 要回答的问题 | 复现时的关键点 |
| --- | --- | --- |
| [SSHSNet](https://doi.org/10.1016/j.compmedimag.2023.102245) · CMIG 2023 | 同为半监督脊柱 MRI，2D 交叉伪监督后用 3D 网络融合粗分割和跨片特征。它能否同样减少整卷错号？ | [公开代码](https://github.com/Meiyan88/SSHSNet)的[无标注加载器](https://github.com/Meiyan88/SSHSNet/blob/c458dab0322d0bd5db077ae7523c205e065b6458/train2d_semi_supervised.py#L662-L672)读取原挑战测试清单。改用本项目的无标注训练病例，保留[第二阶段](https://github.com/Meiyan88/SSHSNet/blob/c458dab0322d0bd5db077ae7523c205e065b6458/train2D3D_concate.py#L235-L244)。MRSpineSeg 的 19 个前景为 10 椎体和 9 盘，迁移时重做类别映射。注明[编码器的 ImageNet 初始化](https://github.com/Meiyan88/SSHSNet/blob/c458dab0322d0bd5db077ae7523c205e065b6458/train2d_semi_supervised.py#L507-L521)。 |
| [AD-MT](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/00764.pdf) · ECCV 2024 | 两个交替更新的 EMA 教师用预测熵处理分歧。通用的冲突处理能否达到冻结 A 组织过滤的效果？ | 采用[2D 实现](https://github.com/ZhenZHAO/AD-MT/blob/03ef84c79ae4db884133293cba647c571dbce25b/code/train_post_2d_aut.py)，保留双教师更新和分歧处理。预先固定推理网络，报告末步与训练轨迹。若要单独比较过滤策略，在相同三片骨干上再做受控实验。 |
| [UniMatch](https://arxiv.org/abs/2208.09910) · CVPR 2023 | 双强视图和特征扰动能否让单片模型接近 LevelKey？ | 用作者的[医学版单通道 U-Net](https://github.com/LiheYoung/UniMatch/blob/0324f3dd4a22128105a5eb135d2586c0bb3cc647/more-scenarios/medical/unimatch.py#L132-L175)。保留两路强增强和特征扰动，使用相同病例、20 类输出和 224 网格。 |
| [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet) · 3D 全分辨率 | [SPIDER 官方基线](https://grand-challenge.org/algorithms/spider-baseline-nnu-net/)采用过 nnU-Net。同样 17 或 34 例标注下，3D 监督模型能做到什么程度？ | 单列为有标注对照。用这批病例从头规划并训练单个 `3d_fullres` 模型。公开的 [SPIDER 权重](https://huggingface.co/MIC-DKFZ/nnUNet_spider)覆盖更大的病例和序列集合，有重叠风险。保留 3D 原生重采样流程，输出对齐到原始网格后统一计分。 |

## 两篇最需要解释可比性的脊柱工作

### PromptFix · ICME 2026

[论文题录](https://dblp.org/rec/conf/icmcs/XuLWCLL26)和[项目说明](https://github.com/kamenrideer/PromptFix)可核实其研究任务。下列判断只针对公开提交 `2e78c68`，未核实论文产生各项分数时使用的代码版本。

1. [SPIDER 标签转换](https://github.com/kamenrideer/PromptFix/blob/2e78c68e02335dcb790c83519cc3652bbc26a942/utils/other/mha2png.py#L13-L24)与本项目编号相符。[划分脚本](https://github.com/kamenrideer/PromptFix/blob/2e78c68e02335dcb790c83519cc3652bbc26a942/utils/other/split_dataset_by_minclass.py#L76-L94)按 PNG 文件分配，未强制同病例所有切片在同一集合。
2. [数据加载器](https://github.com/kamenrideer/PromptFix/blob/2e78c68e02335dcb790c83519cc3652bbc26a942/utils/dataset_combine_channel_sentence.py#L58-L111)读取当前片的真值掩膜，分成四块提取类别，再[写入解剖提示](https://github.com/kamenrideer/PromptFix/blob/2e78c68e02335dcb790c83519cc3652bbc26a942/utils/dataset_combine_channel_sentence.py#L209-L247)。无标注分支也[返回这段文本](https://github.com/kamenrideer/PromptFix/blob/2e78c68e02335dcb790c83519cc3652bbc26a942/utils/dataset_combine_channel_sentence.py#L145-L149)。
3. [训练与验证步骤](https://github.com/kamenrideer/PromptFix/blob/2e78c68e02335dcb790c83519cc3652bbc26a942/engine/wrapper_combine_channel_sentence.py#L72-L116)将文本传入生成伪标签的弱视图和验证前向。[U-Net](https://github.com/kamenrideer/PromptFix/blob/2e78c68e02335dcb790c83519cc3652bbc26a942/utils/unet.py#L116-L125)只在强视图跳过文本，其余模式将文本送入[交叉注意力](https://github.com/kamenrideer/PromptFix/blob/2e78c68e02335dcb790c83519cc3652bbc26a942/utils/layer_combine_channel_sentence.py#L57-L87)。

若做补充实验，建议用同种子、同预算的冻结 A 预测为所有输入生成分块文本。无标注样本不打开标签，验证预测生成后才读真值评分。结果注明 **PromptFix 改版（冻结 A 生成提示）**，计入 A 的训练和推理开销，避免把改版结果归给原文。

### CPS4 · MICCAI 2026

[会议论文，表 1 和实验设置](https://papers.miccai.org/miccai-2026/paper/0946_paper.pdf)在 MRSpineSeg 上用级别名称产生类别图，辅助 2D ResUNet 教师和学生。它与 LevelKey 同样针对低标注下的伪标签质量，类别图与跨片参考提供了不同的信息来源。原文有 10% 档，数据集和评价口径未对齐，不能直接用其 mDice 给本项目排名。

[会议页](https://papers.miccai.org/miccai-2026/0214-Paper0946.html)列出的 `QingtaoPan/CPS4` 在本次 GitHub 查询中返回 404。可先引用论文，获得可核实实现后再做同划分复现。若自行实现，类别提示覆盖全部 20 类，不能按未标注图像的真值筛选。

## 有余量时怎么选

- 要与 CPS4 表 1 共享更多对照，可加 [BCP，CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Bai_Bidirectional_Copy-Paste_for_Semi-Supervised_Medical_Image_Segmentation_CVPR_2023_paper.pdf)。它在标注与无标注图像间做双向复制粘贴。[ACDC 实现](https://github.com/DeepMed-Lab-ECNU/BCP/blob/7879f988872f561231f73eecd5b4e232e54fa2bd/code/ACDC_BCP_train.py#L44-L112)把 Dice 和连通域类别写死为 4 类，迁移时两处都要改。
- 要比较同样使用无标注数据的 3D 网络，可加 [DHC，MICCAI 2023](https://arxiv.org/abs/2307.11960)。[原实现](https://github.com/xmed-lab/DHC)根据类别分布和学习难度分别加权，适合检验上端稀有节段。另报每个编号的病例数和漏检数。
- 要补充同数据集的全监督相关工作，可引用 [ATM-Net](https://arxiv.org/html/2504.03476v1)。其 SPIDER 实验涵盖椎体、椎间盘和椎管 19 个前景类，使用 T1、T2 和 384 网格。只分三种组织的方法不能评价节段错位。

## 现有证据与公平比较

已核对 `for_next` 10% 下六份已有评分的病例清单、检查点哈希、网络、几何和重建方式。均为同一批 21 例 valid，末步 17,200，`teacher1`，V7，未使用 edge-cc。严重错号指单例条件错号率超过 5%。

| 种子及本地评分 | 单片 MT Dice | LevelKey Dice | 差值（百分点） | 条件错号率 MT → LevelKey | 严重错号例数 MT → LevelKey |
| --- | ---: | ---: | ---: | ---: | ---: |
| [42](../outputs/jointpos_mt_long_200e_seed42_for_next_20261207/evaluation/last_valid_offset_linear/per_case.csv) | 82.35% | 85.77% | +3.42 | 3.64% → 0.78% | 4 → 1 |
| [43](../outputs/jointpos_mt_long_200e_seed43_for_next_20261225/evaluation/last_valid_offset_linear/per_case.csv) | 83.43% | 83.26% | −0.17 | 3.50% → 2.41% | 3 → 3 |
| [44](../outputs/jointpos_mt_long_200e_seed44_for_next_20261225/evaluation/last_valid_offset_linear/per_case.csv) | 82.45% | 82.98% | +0.53 | 2.51% → 3.40% | 3 → 4 |

三种子平均主 Dice 为 MT **82.74%**、LevelKey **84.00%**。每例先平均三种子的配对差，再对 21 例做[病例 bootstrap](../levelkey/evaluation/scoring.py)（10,000 次，随机种子 0），差值 **+1.26 个百分点**，95% 区间 **[−0.04, +2.82]**。区间跨零，且没有涵盖更换训练种子的额外不确定性。严重错号应逐种子报告，三次验证共用同一批患者。

1. **补齐内部对照。** 保留单片 MT，补仅标注 U-Net 和[同训练时长的三片 A-200e](../scripts/run_jointpos_mt_long.py)。现有冻结 A 只有 6,000 步。再用同一冻结 A、相同参考来源和组织过滤，直接拼接概率与特征，检验位置键注意力的增量。双 A 概率平均可另作双模型部署对照。
2. **固定数据与开销。** 10% 用 17 例标注和 151 例无标注，20% 用 34 例标注和 134 例无标注。种子 42、43、44 共用划分。预先固定各方法的推理网络和训练日程，主表报末步，验证最优结果另列。单列外部预训练、额外网络、训练耗时和每卷推理耗时。
3. **按同一套整卷指标评分。** 224 网格使用 V7，其他分辨率按各自几何还原，核对轴向、翻转和体素间距。先对每例真值出现的前景类平均 Dice，再对病例等权平均。并列并集 Dice、HD95、条件错号率和严重错号例数。配对按病例进行，test 保持封存。[完整评估约定](../AGENTS.md#评估)

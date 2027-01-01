# LevelKey 架构与椎间盘边界提示实验

2026-12-14 · SPIDER `for_next` · seed 42 · 10% 标注 · 21 例 valid

## 一张切片怎样得到分割结果

```mermaid
flowchart TD
    A["冻结 A 对全卷逐片预测"] --> P["20 类概率与病例参考片"]
    I["相邻三张 T2 切片，每张 224×224"] --> E["共享 2D U-Net 编码器"]
    E --> S["E0 / E1 只取中心片"]
    E --> F["E2 / E3 / E4 做中心残差融合"]
    P --> R["E3 / E4 并行读取病例参考片和前后片"]
    F --> R
    F --> |E2| D["解码中心片，输出 20 类"]
    S --> D
    R --> D
    D --> V["V7 概率插值到原尺寸，再取 argmax"]
    V --> B["可选 edge-cc 细化组织边界并继承层号"]
    B --> H["本次实验只重判椎间盘与背景交界"]
    M["原尺寸 T2"] --> B
    M --> H
    T["可选分级提示，经 BiomedCLIP 编码"] --> H
```

| 位置 | 实现 | 对边界的影响 |
| --- | --- | --- |
| [编码器与解码器](../levelkey/models/unet.py) | E0–E4 的通道数为 32、64、128、256、256，边长为 224、112、56、28、14 | 浅层跳接保留中心片纹理，输入缩小到 224 后已经丢失一部分细节 |
| [三片上下文](../levelkey/models/slice_context.py) | 三片共用编码器。E2–E4 按像素学三片的权重，把加权平均与中心片的差乘以可学习系数后加回中心片 | 邻片能补充结构信息，浅层仍由中心片决定 |
| [JOINT-pos 双参考](../levelkey/models/reference.py) | E3/E4 在头尾方向分别看 ±2、±1 行。查询含目标外观和位置，键只含位置，值由参考图和冻结 A 的概率编码。验证时病例参考片取预测椎管面积最大者 | 同一高度的参考位置共享权重，适合提供节段信息，难以指定前后方向上的精确边缘 |
| [组织锚定 TA](../levelkey/data/tissue_anchor.py) | 训练时每批 4 张标注、4 张无标注。标注用 CE 与 soft Dice，未标注用 EMA 教师伪标签。教师和冻结 A 的组织判断冲突时屏蔽该像素 | 只过滤无监督损失，推理时没有额外的边界预测层 |
| [V7](../levelkey/evaluation/upsample.py) 与 [edge-cc](../tools/edge_refiner.py) | V7 用带常数偏移的线性插值恢复概率。edge-cc 把原图和四类组织分数放到 0.5 mm 网格上学习修正，只在预测边缘 ±2 mm 内改组织，同一连通域内继承原层号 | 主模型在 V7 即可输出。本实验以额外经过 edge-cc 的掩膜为起点 |

背景为 0，椎体为 1–9，椎管为 10，椎间盘为 11–19。冻结 A 使用相同的三片骨干，无双参考分支。它和 EMA 教师承担不同任务，前者提供固定参考，后者随学生更新。

## 为什么在椎间盘外缘加提示

原研究的 `boundary_sources.md` 显示，JOINT-pos-TA 主 Dice 为 85.77%，加 edge-cc 后为 86.72%，HD95 同时从 3.93 升至 4.13 mm。以真值经过 224 网格再放大为参照，edge-cc 仍多损失 4.23 个百分点的边界 Dice，其中低对比度区域占 2.46 个百分点。已有 [分级分析](../tools/grading_gates.py) 在 142 个有标注椎间盘上发现，同节段内 Pfirrmann 分级与 JOINT-pos-TA 的额外误差呈正相关，ρ 为 0.39，95% CI 为 [0.14, 0.58]。这种相关性只能提示哪些椎间盘较难分割，还需要对照实验检验分级能否帮助逐点判断。

本次借鉴 [PointRend 的逐点细化思路](https://openaccess.thecvf.com/content_CVPR_2020/papers/Kirillov_PointRend_Image_Segmentation_As_Rendering_CVPR_2020_paper.pdf) 和 [CLIP-Driven Universal Model 的文本条件化方式](https://openaccess.thecvf.com/content/ICCV2023/papers/Liu_CLIP-Driven_Universal_Model_for_Organ_Segmentation_and_Tumor_Detection_ICCV_2023_paper.pdf)。具体实现见 [disc_prompts.py](../tools/disc_prompts.py)。

1. **选点。** 在原尺寸切片上取预测椎间盘与背景四邻接的内外各一层像素。跳过接触多个层号的点。每点在两个轴上分别采样 0、±0.5、±1、±2、±4 mm，组合为 9×9 个位置。特征包括 T2、局部标准化 T2、椎间盘掩膜和背景掩膜，共 324 维。
2. **生成提示。** 从 `radiological_gradings.csv` 取 Pfirrmann 分级、椎间隙变窄、椎间盘膨出，生成 5×2×2 种英文模板。冻结 BiomedCLIP 的文本编码器，取 CLS 经投影得到 512 维单位向量。对 20 条提示居中后用 SVD 表示成 20 维，统一缩放。此实验需要额外的影像分级，未使用自由文本病历。
3. **局部融合。** 64 维视觉隐层由提示经 FiLM 调整缩放和平移，输出该点属于椎间盘的概率。预测超过 0.75 才允许向背景扩张，低于 0.25 才允许收缩。新增点必须接触保留下来的同层椎间盘，禁止删掉整个原连通域。椎体、椎管及已有椎间盘的层号保持不变。
4. **限制信息来源。** 用模型预测的层号选提示。每例固定 9 个槽，未记录的槽从训练病例的同节段分级中抽样填充，若该节段无记录则用训练集全部有效分级。训练补齐 34/153 个槽，验证补齐 41/189 个槽。不给模型报告行数、缺失标记或真值层号集合。分级覆盖范围仍可能与标注范围相关，且预测错号会取错提示。

示例提示如下。

> Sagittal T2 MRI of an intervertebral disc with Pfirrmann grade 4, narrowed disc space and disc bulging. Delineate the outer disc margin from surrounding tissue.

## 对照与结果

冻结 `pct10/JOINT-pos-TA/last.pt` 和 edge-cc，使用 `teacher1`、`offset_linear`、`component`。只对 17 例标注训练数据的 344 张切片做两轮真值轮廓扰动，得到 573,432 个候选点。四个分类器共用初始化、抽样顺序和训练参数，均用二元交叉熵、AdamW、学习率 0.002、批量 1,024，训练 800 步。纯视觉使用全零条件，直接分级使用等级独热编码和两个二值属性，随机编码给每种组合固定一个随机向量。打乱组复用文本权重，把整份分级在验证病例间错排，保留同节段索引。

| 方法 | 1 mm 轮廓匹配 ↑ | 椎间盘 Dice ↑ | 主 Dice ↑ | HD95 mm ↓ | ASSD mm ↓ | 条件错号率 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| edge-cc | 87.959% | 85.294% | 86.724% | 4.1296 | 0.8783 | 0.6553% |
| + 纯视觉 | 88.381% | 85.606% | 86.870% | 4.1304 | 0.8748 | 0.6553% |
| + 直接分级 | 88.386% | 85.637% | 86.884% | 4.1311 | 0.8760 | 0.6561% |
| + 随机编码 | 88.335% | 85.618% | 86.875% | 4.1345 | 0.8771 | 0.6561% |
| + BiomedCLIP 文本 | 88.344% | 85.609% | 86.871% | 4.1305 | 0.8766 | 0.6564% |
| + 打乱病例提示 | 88.350% | 85.589% | 86.862% | 4.1339 | 0.8764 | 0.6556% |

1 mm 轮廓匹配将各层椎间盘合为一种组织，逐片提取四邻域内轮廓，计算双向距离在 1 mm 内的点数占两侧轮廓总点数的比例。病例内跨切片累计，再按病例等权平均。它包括全部椎间盘轮廓，不区分层号，也不等同于三维表面 Dice。主 Dice 和椎间盘 Dice 按病例内真值存在的对应前景类平均。HD95 和 ASSD 采用项目的双方均检出类别口径。条件错号率按体素汇总，所有组均有 1 例超过 5%。

| 配对差值，百分点 | 1 mm 轮廓匹配及 95% CI | 主 Dice 及 95% CI |
| --- | ---: | ---: |
| 纯视觉 − edge-cc | +0.422 [0.074, 0.691] | +0.146 [0.087, 0.201] |
| 文本 − 纯视觉 | −0.037 [−0.122, 0.043] | +0.001 [−0.038, 0.039] |
| 文本 − 直接分级 | −0.042 [−0.094, 0.004] | −0.013 [−0.031, 0.004] |
| 文本 − 打乱病例提示 | −0.005 [−0.088, 0.072] | +0.009 [−0.020, 0.037] |

置信区间用 21 例配对 bootstrap 10,000 次计算。分级字段的选择参考过同一验证集，结果仅作探索。未使用测试集评估，未做跨种子复现。

**纯视觉主要抑制外扩。** 20/21 例的轮廓匹配率提高，19/21 例的主 Dice 提高。背景误分为椎间盘从 95,487 降到 90,716 个体素，椎间盘漏成背景从 66,713 降到 66,708。HD95 差值为 +0.0008 mm，95% CI 为 [−0.0046, 0.0060]。唯一轮廓退步的 SPIDER_126 从 50.39% 降到 48.10%，原有 8,276 个椎间盘漏分体素，细化后多漏 35 个，背景误分也增加 175 个。仅移动一层边界点无法补回大块缺失。

**暂不把文本接入默认推理。** 文本与纯视觉、直接分级和打乱病例的差值区间均跨零。当前模板描述整块椎间盘，沿同一椎间盘的各个边缘位置提供相同信息。本实验未观察到语言编码的独立收益。纯视觉版的主 Dice 增量也低于项目此前对边界模块设置的 0.5 个百分点参考值，保留为研究工具。

## 下一步优先验证什么

1. **先改误差样本。** 按病例交叉拟合，用训练折之外的预测替换一部分合成扰动。把真实过分割、漏分割和低对比度边缘分别采样，并把原模型的椎间盘与背景概率差加入特征。对照时固定主模型、边缘带和分类器容量，单列两种错误计数及 HD95。
2. **再试带位置的提示。** 若推理时能取得独立的局部描述，可沿椎间盘前缘、后缘、上下终板分别定位提示，在对应位置调制特征。继续保留纯视觉、结构化属性和病例错排对照。现有三个字段没有给出膨出方向，不能据此生成局部位置结论。
3. **单独核实分辨率瓶颈。** 用已有 `edge_refiner.py evaluate --ceiling` 在真值经过 224 网格后测可恢复细节，再决定是否提高主干分辨率。跨种子和 20% 预算复现前保持训练和部署默认值不变。

## 复现

在仓库根目录使用 mamba 环境。预先准备同一研究的 `evaluation/last_valid_offset_linear/pct10/JOINT-pos-TA+edge-cc/` 下的 `results.json` 和预测 MHA。训练需要本地 Hugging Face 缓存中的 BiomedCLIP 与 BiomedBERT，均离线加载。可用 `--hub` 指定缓存目录，训练和完整评估可用 `--gradings` 指定分级 CSV。每次使用新的输出目录。

```bash
PYTHON=/home/zhp/.conda/envs/mamba/bin/python
RUN=outputs/jointpos_mt_long_200e_seed42_for_next_20261207/pct10/JOINT-pos-TA
OUT=outputs/disc_prompts_reproduction
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PYTHON" tools/train_disc_prompts.py --run "$RUN" --output "$OUT/model"
"$PYTHON" tools/evaluate_disc_prompts.py --model "$OUT/model/heads.pt" --output "$OUT/valid_paired"
"$PYTHON" tools/evaluate_disc_prompts.py --model "$OUT/model/heads.pt" --output "$OUT/valid_visual" --visual-only
```

本次运行位于 `outputs/disc_prompts_pct10_s42_20261214/`。训练参数、提示和权重摘要见 `model/training.json`，四组权重与提示表见 `model/heads.pt`。配对统计和逐例指标见 `valid_paired/results.json`。同目录的 `*_visual.npz`、`*_text.npz` 保存原预测 MHA 的 SHA256、展平索引和新标签。单独运行 `--visual-only` 不读取分级 CSV，21 例逐例指标与完整评估的纯视觉组一致。

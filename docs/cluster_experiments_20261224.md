# LevelKey 集群实验计划

2026-12-24 · 代码基线 `6c235e9` · SPIDER `for_next` · 只用 valid 做整卷比较

**第一批用现有入口补齐 LevelKey 的多种子对照和 K2v2 的两个缺失变体。** Claude 可以同时实现 224 面积标签和几何恢复，就绪后优先给这条线两张卡。原始 K2、K2-A、K2-B 和 E1 分级实验都沿用现有结果。

| 要回答的问题 | 先做的比较 | 入口状态 |
|---|---|---|
| [锚定能否稳定长程训练](#2-主方法能否跨种子和预算保持优势) | 同预算、同种子 TA 减 JOINT-pos | 已有 |
| [独立列分支是否改善分割](#3-独立的同行列注意力能否改善分割) | K2v2-B 减 K0，补 K2v2 和 K2v2-A 解释来源 | 已有 |
| [预训练文本和外观句有无独立贡献](#4-文本方向和提示模板各贡献多少) | 原版减旋转文本、原版减同视野名称 | 需新增文本包 |
| [面积监督和边界重建各值多少](#5-224-面积监督与分段线性界面重建) | 两次训练，复用一次预测做几何对照 | 需新增训练与评估选项 |

[作业命令与复用条件](#7-给执行者的命令与交付) · [复验和停止规则](#6-统一判读和下一批)

## 1. 分配作业

以下是建议的排队顺序。每个训练臂占一张卡，编号表示调度名额。先查集群队列、日志、`status.json` 和 `result.json`，跳过已完成或仍在跑的同一任务。正在跑的本机 K2v2-B 不计入集群名额。实际卡型、空闲数和集群已有产物尚未核实。

| 优先名额 | 先排 | 后续安排 |
|---|---|---|
| 1、2 | 10% 的 seed 43、44，每个种子先训练冻结 A、建缓存 | 各跑 TA 和无锚 JOINT-pos。其他卡可分担同一组中已就绪的臂 |
| 3 | 20% 的 seed 42 | 同一份缓存下比较 TA 与无锚，补 MT 和 A-200e |
| 4 | 10% 的 seed 42，优先核对 A、缓存、K0 和 K2v2-B 的可复用性 | 能复用时补 A-200e。否则先准备 A、缓存与 K0，再补同环境的 TA 及其他缺项 |
| 5、6 | 10% 的 seed 42，分别跑 K2v2 和 K2v2-A | 等待图文缓存时先穿插其他组的 MT、A-200e |
| 7、8 | 20% 的 seed 43、44 | 先 A 和缓存，再做 TA、无锚及同训练长度对照 |
| 更多或陆续空出 | 优先拆开同一预算、种子下的 TA 与无锚，其次补齐 MT、A-200e | 面积标签实现就绪后并排训练中心硬标签和面积软标签。文本对照准备好后再排第 4 节 |

- **只有 4 张卡**时先排名额 1–4，第 4 张卡完成当前任务后接 K2v2 和 K2v2-A。**有 8 张及以上**时按依赖填空，优先让完整的配对尽早结束。图文模型或权重不可用时，先做主方法和边界线。
- 各预算、种子可以同时跑。单组内部，MT、A-200e 和冻结 A 可同时训练。A 完成 6,000 步后由一个作业建缓存，缓存核验后 TA、无锚和固定参考片 K0 可以分开跑。K2v2 系列需要 K0 配置，初始化从头开始，不加载 K0 权重。每个研究目录最后只安排一个评分作业。
- 以本机[10% 耗时记录](../outputs/jointpos_mt_long_200e_seed42_for_next_20261207/pct10/timings.jsonl)估算，MT 约 0.9 卡时、冻结 A 约 0.5 卡时、TA 约 14.1 卡时、无锚约 12.7 卡时。K2-A/B 在有缓存时各约 13.6 卡时。[20% 无锚](../outputs/jointpos_mt_long_200e_seed42_for_next_20261207/pct20/timings.jsonl)约 26.3 卡时。用集群最初 430 步和一次验证的实测修正预估。图文缓存首次提取另计。
- 每套冻结 A 概率缓存约 7.8 GiB，保留中间检查点的参考臂约 1.3–1.4 GiB。六个预算与种子组合从头做，建议预留 90 GiB 以上，再按新增变体和预测卷扩容。不要让每个消融重复生成冻结 A。

## 2. 主方法能否跨种子和预算保持优势

**可直接跑。** TA 指 `JOINT-pos-TA`，训练时随机选病例参考片，验证时固定。只改变种子，病例划分保持不变。此前的三种子切片研究与本轮病例划分不同。

| 预算 | 标注病例 / 片 | 每轮步数 | 主训练 / 验证间隔 | 需要的配对 |
|---|---:|---:|---:|---|
| 10% | 17 / 344 | 86 | 17,200 / 430 | seed 42 沿用可比结果并补 A-200e，43、44 补全 |
| 20% | 34 / 713 | 178 | 35,600 / 890 | 优先 42，再补 43、44。旧 42 缺 TA、A-200e，训练缓存已清理 |

每组保留 MT、A、A-200e、JOINT-pos、TA。短程 A 只负责提供冻结参考。A-200e 是与主方法等训练长度的三片模型，独立训练，不能替代短程 A。

1. **主比较为 TA 减 JOINT-pos**，估计组织锚定贡献。次比较为 TA 减 MT、TA 减 A-200e，分别回答整体收益和等训练长度下增加参考机制的收益。后者同时包含参考分支和锚定。
2. 末步结果之外，比较同一验证方式下第 160–200 轮曲线、最高到末步的回落、椎管与 L5 误检、T9 漏检和严重错号病例。旧日志的最近邻结果不可直接与 V7 曲线作差。
3. 两个预算分别列出三个种子的差值、均值和标准差。若提升只来自一次无锚崩溃，结论限定为该次长程退化。若无锚稳定仍有提升，再讨论一般分割收益。20% 的总步数也有变化，跨预算差异不能单独归因于标签数。

## 3. 独立的同行列注意力能否改善分割

**先补现成的两臂。** [本机末步表](../outputs/jointpos_mt_long_200e_seed42_for_next_20261207/evaluation/last_valid_offset_linear/overall.csv)与[配对表](../outputs/jointpos_mt_long_200e_seed42_for_next_20261207/evaluation/last_valid_offset_linear/paired.csv)已核对，均为 10%、seed 42、21 例 valid。

| 已完成组 | 主 Dice % | 相对 K0 的差值与病例 95% 区间，百分点 | 严重错号 |
|---|---:|---:|---:|
| K0 固定参考片 | 85.954 | 基线 | 1 |
| K2 原行内重排 | 85.545 | −0.408 [−1.228, +0.347] | 1 |
| K2-A 加排序监督 | 83.971 | −1.983 [−4.256, −0.226] | 3 |
| K2-B 再加交叉矩阵 | 85.646 | −0.307 [−0.994, +0.218] | 2 |

原 K2 未达到[Q27 的启动条件](row_semantics_plan_20261221.md#5-阶段五q27-的唯一触发条件)。K2-A 和 K2-B 虽然把椎管对椎间盘的平均打分差都推到了正值，末步分割均未超过 K0。暂不追加这三臂或 Q27。

[K2v2](../levelkey/models/column_attention.py)保留 K0 原分支，在 E3 独立读出同高度参考列相对均匀分配的差值。对每个有合法列的 Query，令 $D_{ij}=A_{ij}-1/n_i$，则 $\sum_jD_{ij}=0$。因此若同行 Value 相同，列注意力再集中也不会改变输出。K2v2 只用名称和外观属性，已去掉原 K2 的 R96 监督投影。

| 实验臂 | 组织排序损失 | 交叉矩阵 | 本机状态和作用 |
|---|---:|---|---|
| K0 | 无 | 无 | 已有固定参考片对照 |
| K2v2 | 无 | 无 | 缺训练。相对 K0 检验完整新增分支 |
| K2v2-A | 0.1 | 无 | 缺训练。相对 K2v2 检验排序监督 |
| K2v2-B | 0.1 | 6×6 | 12 月 24 日已在本机启动。相对 K2v2-A 检验交叉项 |

**主比较预先固定为 K2v2-B 减 K0。** 另列 K2v2-B 减随机选片 TA，评估是否值得替换主方法。K2v2-B 与旧 K2-B 同时改变了分支位置、语义输入和梯度路径，只做描述。

[17 例训练病例留出探针](../outputs/jointpos_mt_long_200e_seed42_for_next_20261207/attention/K2v2_fit/summary.json)中，K2v2、A、B 的椎管对盘打分差依次为 −0.064、+0.137、+0.324。椎间盘本类注意力依次为 8.33%、6.33%、8.26%。该探针仅拟合排序参数。末步再用 [valid 探针](../tools/probe_column_attention.py)核对非自参考片的双向打分差和本类权重。同步看语义门、列权重变化和梯度裁剪率。建议增加只读统计，按病例记录门控后列分支输出范数相对 E3 主特征范数的比值，分母接近零时单列。三者分别说明分数、读出的特征和整卷预测发生了什么变化。

## 4. 文本方向和提示模板各贡献多少

**需要 Claude 增加文本包生成与变体入口。** 先在 10%、seed 42 做，保持 K2v2-B 的列分支、排序权重 0.1、训练步数、初始化、增强和冻结视觉塔一致。每次只换一个因素。固定提示不依赖患者分级，训练和推理使用同一套。无掩膜片只从图像生成响应，同行排序损失仅来自有掩膜的训练病例。

| 组 | 唯一改动 | 比较和解释 |
|---|---|---|
| K2v2-B | 原版 48、96 mm 名称和 12 mm 属性 | 复用第 3 节结果 |
| B-Rot | 给名称、属性两组文本右乘同一个固定 512 维随机正交矩阵，图像向量保持原样 | 原版减 B-Rot 检验原图文相对方向的价值。保持文本间内积和距离 |
| B-Name12 | 12 mm 图块也使用现有四条名称向量，保留其他两个尺度 | 原版减 B-Name12 检验相同视野下外观句的附加价值 |

1. 将八条原始单位向量堆成 $T$。用独立随机数生成器和高斯矩阵 QR 分解生成 $O$，校正 QR 对角符号。保存矩阵及哈希。验证 $(TO)(TO)^\top$ 与 $TT^\top$ 最大绝对差小于 $10^{-5}$。首次旋转固定随机种子 2401，后续用 2402、2403 检查偶然性，独立于分割种子。
2. 先按现有 `probe_column_attention.py fit` 的 17 折方案检查三组的响应熵、列权重变化、六向打分差和盘管本类覆盖率。若旋转导致响应近乎常数或饱和，单列温度匹配的灵敏度分析，温度只在训练折估计。原温度保留为主比较。此处有轻量排序拟合，不属于零训练。
3. [现有缓存](../levelkey/data/row_features.py)存的是四组织响应，无法从中恢复 512 维视觉向量。最好一次视觉前向同时生成三套响应，按各自文本包哈希分目录保存。保留 12、48、96 mm 视野、四通道顺序和原始缩放系数。先在小批图像上复核原版输出，禁止复用旧文字对应的概率数组来代表新文字。
4. 优先排 B-Rot 和 B-Name12。若 K2v2-B 已完成且未超过 K0，可先做 17 折诊断，仅在新模板或对照给出具体可检验的差异时再花卡做归因。若原版超过 K0 但与 B-Rot 持平，只报告新增分支的整体效果。若超过旋转却仍低于 K0，仅说明该分支内部有差异。只有原版同时胜过 K0 和旋转且换种子仍成立，才主张预训练图文对齐对分割有贡献。

**有净收益后再试几何先验。** 先锁定同一批合法列和同一套打分。设 $p_0$ 为按前后方向物理距离计算的高斯权重，原始语义 logit 为 $s$，行内求解 $\max_p\{\langle p,s\rangle-\lambda D_{KL}(p\Vert p_0)\}$ 得 $p_j\propto p_{0j}\exp(s_j/\lambda)$。先固定 $\lambda=1$，$s$ 已含原温度。几何尺度在训练集上预先固定。比较仅几何、仅语义、两者结合，三组均减去均匀权重后读出 Value。均匀先验必须恢复原语义注意力。仅几何组没有可训练语义排序项，若要归因于先验，先做三个均无排序监督的配对组，复用原 K2v2。首批不扫温度和距离参数。

## 5. 224 面积监督与分段线性界面重建

**需要 Claude 实现，优先于新增文本变体。** 单独从随机选片 TA 出发，先用 10%、seed 42。这里的主要问题是实际网络能否学到可信的局部占比。先保留原冻结 A、组织锚定、无标签硬伪标签和置信度门槛，不叠加文本、edge-cc 或背景校准。

| 组 | 有标注目标 | 恢复到原生网格 | 新训练 |
|---|---|---|---|
| H0 | 原始 floor nearest 硬标签 | 原 V7 | 复用同组 TA |
| HC | 按像素中心 nearest-exact 取类别，再转 20 通道 one-hot | 中心对齐的双线性概率插值 | 1 次 |
| S | 精确面积平均的 20 类占比 | 与 HC 相同 | 1 次 |
| S+PLIC | 复用 S 的同一份概率 | 仅在预测的盘与背景混合格内重建直线 | 0 次 |

**主比较为 S 减 HC**，隔离训练标签中面积信息的影响。HC、S 都用相同的软交叉熵、平方分母 Dice、双线性标签增强和背景填充。HC 减 H0 包含坐标、增强与恢复协议共同变化。S+PLIC 减 S 单独衡量几何恢复。另报 S 和 S+PLIC 各自相对 H0 的整条流程收益。

### 5.1 先复核几何，再接网络

- 前次 17 个标注病例、344 片的探索性 GT 往返实验中，20 类主 Dice 从 98.845% 提至 99.210%，盘 Dice 从 98.348% 提至 99.123%。仅对真实盘与背景双类混合格的面积随机加减 10 个百分点，主 Dice 差为 +0.246，扰动 20 点后为 −0.093。这是理想输入和一次固定扰动的测算，尚无真实网络结果或仓库内可复跑的 PLIC 入口。
- 用 `splits/pct10.json` 的 `labeled_files` 明确选片。复用 [area_matrix 和 bilinear_matrix](../tools/resolution_ceiling.py#L138)，先逐类按原生像素矩形重叠面积缩小，中心对齐插值后 argmax 得到 V4。不要把按文件名排序的前 344 张当成本预算。只在该复核中允许用 GT 占比识别混合格。
- 在 224 网格坐标下以盘总占比的有限差分估计法向 $n$，在单位格 $C$ 内求偏移 $d$，使 $|C\cap\{x:n^\top x\ge d\}|/|C|=f$。用原生像素中心判侧。只处理恰有背景与一个盘编号的混合格，退化梯度沿用双线性结果。扰动复核按划分中的病例和文件顺序，NumPy `default_rng(42)` 对每格独立取正负号，三档 ±0.05、±0.10、±0.20 共用符号，裁到 [0,1] 并让背景取补数，两种恢复共用同一输入。

### 5.2 用预测识别混合格

- [训练数据](../levelkey/data/dataset.py)保持图像原处理和随机流。HC、S 的标签先变到 224，再跟随同一仿射网格。边缘插值缺失的质量补到背景，验证通道和为 1。无标签片不构造 GT 占比。监督损失保留 1∶1 的交叉熵与 Dice 权重。旧配置、格式 3 检查点及已有 run 的默认评估保持原样。
- 新增独立评估入口或独立目录。HC、S 采用 `align_corners=False` 的双线性概率恢复。[V7 的常数偏移](../levelkey/evaluation/upsample.py#L28)针对旧 floor nearest。额外保存 HC、S 的 V7 结果作敏感性检查，别把不同恢复方式混入同一评分缓存。
- 建议首轮锁定预测规则。仅当前两大概率为背景和一个盘编号、合计至少 0.90、两者各至少 0.05 时处理。取 $f=p_{盘}/(p_{盘}+p_{背景})$，由盘总概率梯度估计法向，梯度范数低于 $10^{-6}$ 时回退。仅替换双线性结果为背景或该盘编号的像素，其他编号保持原样。先落盘候选、占比和预测，再读 valid GT 评分。
- 报主 Dice、盘 Dice、1 mm 轮廓匹配率、HD95、条件错号率、盘与背景双向误差。另报混合格检出精度、召回、占比绝对误差及 PLIC 改对和改错的像素数。若 S 有效而 PLIC 无效，只扩展 S。若 HC 与 S 接近且均胜 H0，先查坐标和增强。若真实混合格识别误差很高，暂缓额外法向预测头。

## 6. 统一判读和下一批

1. 常规组均用 `last.pt`、`teacher1`、V7 和同一批 21 例 valid。第 5 节中心坐标实验单独出表。所有主 Dice 对每例 GT 存在的前景类等权，再对病例等权。逐病例保留并集 Dice、盘 Dice、HD95、漏检、多预测类别、条件错号率与严重错号病例名。片内 1 mm 轮廓指标需另算。
2. 每个种子、预算内按病例配对。以 `arm_b − arm_a` 核对方向，病例 bootstrap 10,000 次、seed 0，列出改善数、中位数、95% 区间及无定义项。跨种子先对同一病例的配对差取平均，再重采样 21 个病例。另报各种子结果，不把 63 个观测当成独立病例。已反复使用 valid，区间用于探索。
3. 列出下降最多的三例并逐一留出检查均值方向，主表保留全部病例。[旧 K2-B](../outputs/jointpos_mt_long_200e_seed42_for_next_20261207/evaluation/last_valid_offset_linear/per_case.csv)有 12/21 例提升，但 SPIDER_126、170 分别下降 4.72、4.50 点。新增严重错号（单例条件错号率 >5%）、HD95 或并集 Dice 变差时，复查碎块和错号后再决定能否替换基线。
4. **建议的算力分配规则**仅用于新方向。seed 42 的主比较提高至少 0.30 个百分点且没有新增严重错号，优先补同组 43、44。正增益小于 0.30 时先查分布和代价。边界恢复成本低，若主 Dice 未下降且盘 Dice、1 mm 轮廓均改善，可直接在其他已有 S 检查点复评。负增益且目标指标也未改善就停止扩展。文本和软标签各自通过后才考虑组合，保留同种子的两组单因素对照。
5. **半监督备选。** 暂不直接排长训。先在常规 TA 的教师预测中统计未通过 0.8 细类阈值、最大类为椎骨或盘、同组织概率和至少 0.9、冻结 A 有效且同意的像素。按训练阶段、组织和病例报告占比，用 valid 仅诊断组织正确率。若候选足够多且可靠，再对照原 TA、按相同规则补硬编号、仅补组织损失 $-\log\sum_{c\in G}p_c$。新增项不与原伪标签重复，保持相同权重、全像素分母与 CutMix 路由。此项需另行实现。

## 7. 给执行者的命令与交付

### 7.1 新研究

在仓库根目录执行。以调度器分配的单卡后台作业为单位，保留调度器设置的 `CUDA_VISIBLE_DEVICES`，进程内用 `cuda:0`。每个作业注入相同的路径、种子和预算变量。以下是 10%、seed 43 的示例。集群按实际环境替换 `PYTHON` 和 `SPIDER_DIR`，确认清单内 MHA 路径也可读。

```bash
set -eu
PYTHON=${PYTHON:-/home/zhp/.conda/envs/mamba/bin/python}
SPIDER_DIR=${SPIDER_DIR:-/data/zhp/dataset_spine_for_next/spider}
export SPIDER_PNG_ROOT="$SPIDER_DIR/slice_png_order"
BUDGET=${BUDGET:-10}
SEED=${SEED:-43}
STUDY="$PWD/outputs/lk_20261224_p${BUDGET}_s${SEED}"
D="$STUDY/pct$BUDGET"
mkdir -p "$D/logs"
```

每套训练源码在对应环境先跑 `"$PYTHON" -m pytest -q tests/test_smoke.py`，通过后用 `nvidia-smi` 检查分配的卡。下列方式二选一。

**多卡拆分。** 单个准备作业只写配置，按第 1 节依赖为每个臂提交独立作业。每套预算和种子只准备一次。

```bash
"$PYTHON" -u scripts/run_jointpos_mt_long.py --output-dir "$STUDY" \
  --dataset-dir "$(dirname "$SPIDER_DIR")" --seed "$SEED" --budgets "$BUDGET" \
  --with-no-anchor --with-a200 --prepare-only >> "$D/logs/prepare.log" 2>&1
```

训练作业示例。由调度器传入 `ARM`，取值为 `A`、`MT`、`A-200e`、`JOINT-pos`、`JOINT-pos-TA` 或下节已生成配置的完整臂名。仅提交未完成且没有活跃进程的臂。若已有 `last.pt`，使用同一源码和路径续训。

```bash
: "${ARM:?supply an arm name}"
if test -f "$D/$ARM/last.pt"; then
  "$PYTHON" -u scripts/train.py --resume "$D/$ARM/last.pt" --device cuda:0 >> "$D/logs/$ARM.log" 2>&1
else
  "$PYTHON" -u scripts/train.py --config "$D/configs/$ARM.json" --device cuda:0 >> "$D/logs/$ARM.log" 2>&1
fi
```

冻结 A 完成后提交以下缓存作业。核对回执中的 `split_checked`、`teacher_step=6000`、A 的 SHA256、3,732 份 train 与 418 份 valid，再放行引用它的训练。

```bash
"$PYTHON" -u scripts/build_reference_cache.py \
  --config "$D/configs/JOINT-pos-TA.json" --device cuda:0 >> "$D/logs/cache.log" 2>&1
```

**单卡串行。** 同一研究目录没有拆分作业时，下面一条命令依次运行完整主方法对照。中断后用同一命令恢复。

```bash
"$PYTHON" -u scripts/run_jointpos_mt_long.py --output-dir "$STUDY" \
  --dataset-dir "$(dirname "$SPIDER_DIR")" --seed "$SEED" --budgets "$BUDGET" \
  --with-no-anchor --with-a200 >> "$STUDY/queue.log" 2>&1
```

### 7.2 固定参考片与列注意力

使用 **10%、seed 42** 的 `STUDY`、`D` 和已有 TA 配置，先准备 K0。若已有匹配的 K0 配置则跳过第一条。把完成的冻结文本探针目录提供给 `PROBE`，至少需 `protocol.json`、`vision.json`、`text.npz`。下例只生成配置与文本包，K0 和两条缺失的臂再按上面的训练作业分别提交。

```bash
test "$BUDGET" = 10 && test "$SEED" = 42 || exit 1
PROBE=${PROBE:-"$PWD/outputs/row_semantics_s42_QNCUaV/run"}
"$PYTHON" -u scripts/run_fixed_reference.py --study "$STUDY" --budget 10 \
  --prepare-only >> "$D/logs/K0.prepare.log" 2>&1
for VARIANT in K2v2 K2v2-A; do
  "$PYTHON" -u scripts/run_column_attention.py --study "$STUDY" --budget 10 \
    --probe "$PROBE" --arm "$VARIANT" --prepare-only >> "$D/logs/$VARIANT.prepare.log" 2>&1
done
```

- 完整臂名为 `JOINT-pos-TA-K0`、`JOINT-pos-TA-K2v2` 和 `JOINT-pos-TA-K2v2-A`。原有 `JOINT-pos-TA-K2v2-B` 继续在本机运行。若集群要用不同冻结 A 或训练缓存，则在新研究内给循环补上 `K2v2-B`，与同环境 K0 配对，将本机结果单列。不同来源的结果不能靠修改路径、哈希或检查点强行配对。
- 先串行准备共享文本包，再并行训练。已有缓存时核对 `row_bundle_sha256`、选片、教师、几何、训练缓存清单和文本来源。本机 v2 的 `row_cache/<摘要>/` 已有 3,732 份训练与 418 份验证响应。缺片时首次访问会读取本地 BiomedCLIP 权重和对应的 timm 版本（本次 0.9.16）。冷启动先由一个作业填充，其他卡优先排主方法。只迁移四通道响应无法生成 B-Rot 和 B-Name12。
- 不要同时运行多个训练后会自动调用 `score.py` 的列注意力启动器写同一套表。拆分方案用 `--prepare-only` 后调 `train.py`，统一收尾。本机已有启动器可能自动评分，等它退出后再汇总。

### 7.3 旧研究的兼容性

本机旧研究为 `outputs/jointpos_mt_long_200e_seed42_for_next_20261207`。旧 MT、A、JOINT-pos 的配置缺少五个 `pseudo_ruler` 系列默认字段，直接把新长程队列或其 `--prepare-only` 指向旧目录会遇到配置比较失败。保留原文件。

- 如果集群数据路径或旧检查点内的绝对路径不可用，优先新开同预算、同种子研究。冻结 A 迁移时保留原 `split.json`，核对数据根目录、标注与无标注文件、验证病例、种子和分辨率。
- 本机旧 20% 若要补 TA，按[重建说明](comparison_experiments.md#重建-20-训练缓存)用原 `JOINT-pos.json` 重建训练缓存，再用 `"$PYTHON" scripts/run_pseudo_anchor.py --study "$STUDY" --budget 20 --checkpoint-every 3560 --device cuda:0`，这里的 `STUDY` 指旧研究。重建清单哈希会变化。要做严格锚定消融，优先在新研究用同一次建出的缓存跑两臂。
- 若只缺 A-200e，先在新目录按对应预算和种子生成配置。确认数据一致后，保持第 7.1 节的 `D` 指向新目录，另设 `OLD` 为旧研究根目录。用 `"$PYTHON" scripts/train.py --config "$D/configs/A-200e.json" --output-dir "$OLD/pct$BUDGET/A-200e" --device cuda:0` 只补这一臂，目标目录必须空。绝不替换 `A/last.pt`。

### 7.4 评分与交付

每个 run 先核实日志出现实际步数、PID 或作业 ID、`status.json`，最后核验 `result.json` 的 `completed` 和目标步数。每个研究目录由一个作业汇总。下例为完整主表，列注意力组把 `--runs` 换成已完成的 K0、K2v2、K2v2-A、K2v2-B 和 TA 的实际相对路径。

```bash
"$PYTHON" -u scripts/score.py --output-dir "$STUDY" --checkpoint last --network teacher1 \
  --upsample offset_linear --geometry-manifest "$SPIDER_DIR/spider_image_geometry_manifest.json" \
  --device cuda:0 --runs "pct$BUDGET/MT" "pct$BUDGET/A" "pct$BUDGET/A-200e" \
  "pct$BUDGET/JOINT-pos" "pct$BUDGET/JOINT-pos-TA" >> "$D/logs/score.log" 2>&1
```

每个完成的列注意力臂另跑一次诊断，输出目录须为新目录。

```bash
ARM=JOINT-pos-TA-K2v2-A
"$PYTHON" -u tools/probe_column_attention.py valid --run "$D/$ARM" \
  --out "$STUDY/attention/${ARM}_valid" --device cuda:0 >> "$D/logs/$ARM.probe.log" 2>&1
```

交付作业清单（提交号、预算、种子、臂、依赖、卡型、作业 ID、日志、状态、耗时、峰值显存）、每组 `overall.csv`、`per_case.csv`、`paired.csv`、跨种子汇总、最差三例和下一步结论。保留原始配置、源码快照、缓存回执、文本包与检查点。新实现使用独立代码目录和输出目录，训练期间不更新运行中的源码。全程不读取无标注病例的隐藏掩膜或 test 图像、标签。

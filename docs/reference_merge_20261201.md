# 病例参考片 + 前后片合并为单分支（MERGE-pos）

2026-12-01 实现，同日三种子训练完成（结果由用户回传）。**结论：未通过预设判定，保留 JOINT-pos。** 下文第 1–7 节是实现时的说明，结果见下一节。

**代码已移除（2026-12-01，用户要求回退到 JOINT-pos）。** `claud_research` 上的模型、训练、推理、配置校验和汇总脚本已恢复到 47de30e 之前的版本，MERGE-pos 的三个配置和 `configs/plans/reference_merge_20261201.yaml` 已删除，所以第 6 节的命令不能再运行。需要复现时用 `git checkout 47de30e -- freqssl experiments/summarize_reference_joint.py configs/v3/reference_joint configs/plans/reference_merge_20261201.yaml` 取回。

## 0. 结果（2026-12-01，三种子，第 6000 步 EMA 教师，21 例开发 valid）

| 组 | 主 Dice % | union-present % | 严重错号次数（63 次病例预测中） |
|---|---|---|---|
| A | 79.752 | 76.816 | 5 |
| KV-pos | 80.200 | 78.398 | 3 |
| NB-pos | 80.439 | 78.389 | 2 |
| JOINT-pos | 80.898 | 79.194 | 0 |
| MERGE-pos | 80.653 | 78.641 | 2 |

- 判定三项都没过：严重错号 2 次，不少于 NB-pos 的 2 次；主 Dice 比 JOINT 低 0.245pp（0/3 种子为正，病例 bootstrap 区间 [−1.118, +0.370]）；union 低 0.552pp。
- 差距全部来自 SPIDER_126（该例种子平均 −7.6pp）。去掉 126：MERGE − JOINT 为 +0.123pp [−0.155, +0.451]，MERGE − NB-pos 为 +0.003pp [−0.226, +0.225]。在 A 从不错号超过 1% 的 15 例上，MERGE 与 NB-pos、KV-pos 相差都在 0.04pp 以内。
- MERGE 的两次严重错号都在 SPIDER_126（seed43 6.7%、seed44 21.3%），与 NB-pos（20.5%、24.0%）是同一模式；JOINT 在这一例三个种子上都不超过 2.0%。
- 解读（推断，未核对）：合并 bank 里病例片只占三张中的一张，又与前后片共用编码器和同一个 softmax，作用被稀释，表现接近 NB-pos。核对需要训练日志中的 `reference_source_embedding_norms` 和门值。
- 本轮同时改了“独立分支”和“容量”两件事，所以 JOINT 的稳定性来自哪一件仍然分不开；而在这 21 例上，再加任何对照都只由 SPIDER_126 一个病人决定。建议采用 JOINT-pos，不再在这批开发病例上改参考片结构，读 test 前预先写定严重错号次数作为第二个指标。
- 数字由用户回传的 `summary.md` 和 `per_case.csv` 重算核对（均值、区间、严重错号次数一致）。

## 1. 为什么做

联合实验（[说明](reference_joint_20261127.md)）三种子、第 6000 步 EMA 教师、21 例开发 valid 的结果：

- JOINT-pos 通过了两个预设门槛：比最好的单分支 NB-pos 高 0.458pp（3/3 种子），比 A 高 1.146pp。
- 但逐例拆开看，JOINT 相对 NB-pos 的增益全部来自 SPIDER_126（种子平均 +12.0pp）。去掉这一例后是 −0.120pp，区间 [−0.35, +0.07]。在 A 从不错号的 15 例上，JOINT 比两个单分支都低约 0.1pp。
- JOINT 真正不同的地方是：三种子 63 次病例预测里，没有一次条件错号率超过 5%；A 有 5 次，KV-pos 有 3 次，NB-pos 有 2 次。
- JOINT 多 21.5% 参数，单分支多 10.7%，所以分不清它的稳定性是来自“两种来源”还是“容量翻倍”。

MERGE-pos 用和单分支相同的容量，同时读两种来源，用来回答这个问题。如果它保住了 JOINT 的稳定性，它也是更省的设计。

## 2. 先说缺陷和前提

1. **稳定性证据很弱。** “JOINT 不严重错号”只建立在 SPIDER_126 和 170 两个病人上。同一个病人跑三个种子，只能说明训练稳定，不能说明换了病人也成立。本轮判定沿用同一批 21 例，不能补上这个缺口。
2. **共享编码器意味着两种来源的 V 必须用同一套特征表示。** 如果病例片和前后片需要不同的表示，合并版会吃亏。这恰好是本轮要测的内容，不算实现错误。
3. **来源嵌入只能整体调节两种来源的权重。** 位置键只含 SI 位置编码，同一来源内部、同一 SI 高度上所有 AP 位置的权重仍然相同；两张前后片的 key 完全相同，仍然是平均关系。
4. **训练和部署时的参考质量不一致、需要两套权重部署**，这些问题与 KV-pos、JOINT 相同，本轮不解决。
5. 只在开发 valid 上比较，不读 test；门槛是工程门槛，不是显著性检验。A 自身的种子标准差约 0.6pp Dice。

## 3. 结构

目标三联片、共享编码器、三路 CRF 与 A 完全相同。在 stride 8/16 的 CRF 输出上只加**一个**参考残差：

```
Fout = Fcrf + tanh(g) · Conv1x1(CA(Q = Fcrf, bank = [病例片; 前后片 i−1; 前后片 i+1]))
K = PE(SI) + e_source      （e_case、e_neighbor 各 128 维，每层一套，从 0 开始）
V = MaskEncoder(参考原图, 冻结 A 的 20 类概率)   （三张片共用一个 MaskEncoder）
```

| | KV-pos | NB-pos | JOINT-pos | **MERGE-pos** |
|---|---|---|---|---|
| 参考片 | 病例片 | i−1、i+1 | 病例片；i−1、i+1 | 病例片 + i−1、i+1 |
| MaskEncoder | 1 个 | 1 个 | 2 个（独立） | 1 个（共用） |
| 注意力 / 门 | 1 套 | 1 套 | 2 套，各自残差相加 | 1 套，三张片同一个 softmax |
| K | 0·内容 + PE | PE | 各自 PE | PE + 来源嵌入 |
| 参数/学生 | 6,299,634（+10.74%） | 6,299,634（+10.74%） | 6,910,628（+21.48%） | **6,300,146（+10.75%）** |
| 相对 A 的计数 MAC | 1.184× | 1.036× | 1.220× | **1.052×** |

MAC 只计 Conv/Linear 和注意力矩阵乘的单目标训练前向，不含归一化、softmax、插值和反向，不是总 FLOPs（2026-12-01 实测，方法与联合实验相同，已有四组数字复现一致）。MERGE-pos 比 KV-pos 省，是因为它的位置键不读内容，病例片不再跑一次共享编码器。

其余规则不变：病例片的选取规则（训练时从前景片中随机抽，推理时取冻结 A 预测椎管面积最大的片）、前后片在病例两端缺失时有效性为 0（不复制）、窗口 stride8 ±2 行 / stride16 ±1 行、4 头 128 维、门零初始化。

## 4. 配对设计（测试核对）

- MERGE-pos 的骨干、CRF、MaskEncoder 和注意力的初始化与 KV-pos 逐位相同；唯一多出的参数是两层的来源嵌入，初值为 0，不消耗随机数。门为 0 时输出与 A 逐位相同。
- 数据：MERGE-pos 读到的样本与 JOINT-pos 逐位相同（目标片、标签、增强、病例片、前后片）。
- 没有前后片时（全部无效），MERGE-pos 的残差等于同权重的 KV-pos 残差（误差 1e-5 内，只是求和顺序不同）。
- 来源嵌入确实能分配权重：把前后片的来源嵌入设成很大的负值时，输出退化为只读病例片。
- CutMix 混入区域用供体病例自己的合并 bank；两张前后片交换顺序输出不变；别的病人的 bank 不会进入本样本的 softmax。
- 整卷缓存推理与直接前向一致（含微批边界与端点）；训练、断点恢复、检查点加载、无缓存部署都通过。
- 配置与 JOINT-pos 只差 `output_dir` 和 `reference_sources: merged`，共用同一份冻结 A 概率缓存。

## 5. 判定（看结果前写入 `configs/plans/reference_merge_20261201.yaml`）

“严重错号”定义为：一次种子—病例预测的条件错号率 > 5%。

- **采用 MERGE-pos**：严重错号次数 ≤ JOINT 的次数 + 1，且严格少于每个单分支；同时平均 Dice 和平均 union-present 相对 JOINT 都不低于 −0.1pp。
- **稳定性丢失**（错号次数不满足上一条）：保留 JOINT，结论是 JOINT 的好处来自两个独立分支或更大的容量。
- **稳定但 Dice 低超过 0.1pp**：保留 JOINT，并记录两者的取舍。
- 汇总表同时给出：每个比较去掉影响最大的一例后的均值、病例配对 bootstrap 95% 区间、各组严重错号的具体病例。少于三种子时只标 partial。

## 6. 命令

服务器上需要的文件与联合实验相同（`data/spider_image_geometry_manifest.json` 现已在仓库中；三个 seed 的 A 目录；联合实验的 KV-pos/NB-pos/JOINT-pos 输出目录）。

```sh
git fetch origin && git checkout claud_research && git pull
export SPIDER_PNG_ROOT=/你的/slice_png_order      # 与默认路径相同则不用设

# 0. 测试（GPU 机器上跑，CUDA 测试会自动执行）
python -m pytest -q tests/smoketest.py -k reference_joint   # 正式训练前的检查（见 AGENTS.md）

# 1. 缓存：与联合实验共用 outputs/reference_joint_20261127/cache/seed*。
#    已存在时这一步只做核对；如果之前删掉了，会重新构建（每个 seed 约 8 GB）。
python experiments/build_reference_cache.py --config configs/v3/reference_joint/seed42/MERGE-pos.yaml
python experiments/build_reference_cache.py --config configs/v3/reference_joint/seed43/MERGE-pos.yaml
python experiments/build_reference_cache.py --config configs/v3/reference_joint/seed44/MERGE-pos.yaml

# 2. 冒烟：8 步 + 完整 21 例验证
python train.py --config configs/v3/reference_joint/seed42/MERGE-pos.yaml --smoke-test --output-dir outputs/reference_merge_smoke/MERGE-pos

# 3. 正式：三个种子可以分到不同 GPU 并行（CUDA_VISIBLE_DEVICES=0/1/2）
mkdir -p outputs/reference_joint_20261127/logs
nohup python train.py --config configs/v3/reference_joint/seed42/MERGE-pos.yaml > outputs/reference_joint_20261127/logs/seed42_MERGE-pos.log 2>&1 &
nohup python train.py --config configs/v3/reference_joint/seed43/MERGE-pos.yaml > outputs/reference_joint_20261127/logs/seed43_MERGE-pos.log 2>&1 &
nohup python train.py --config configs/v3/reference_joint/seed44/MERGE-pos.yaml > outputs/reference_joint_20261127/logs/seed44_MERGE-pos.log 2>&1 &

# 4. 汇总（随时可跑，缺的种子标 partial）
python experiments/summarize_reference_joint.py --plan configs/plans/reference_merge_20261201.yaml
```

注意：

- 日志不要放进训练输出目录；`train.py` 发现输出目录非空会拒绝启动。
- 中断后用 `python train.py --resume outputs/reference_joint_20261127/training/seed42/MERGE-pos/last.pt` 继续。训练期间不要 `git pull`，恢复时会核对源码哈希。
- 日志里的 `reference_source_embedding_norms` 是每层 [病例片, 前后片] 来源嵌入的范数；两者差得越多，模型越偏向某一种来源。
- 产物：`training/seed*/MERGE-pos/`，汇总在 `outputs/reference_joint_20261127/summary_merge/`（`summary.md`、`summary.json`、`per_case.csv`）。回传 `summary.md` 和 `per_case.csv` 即可。

## 7. 已核 / 未核

- 已核（CPU，Python 3.13，PyTorch 2.15）：第 4 节所有项，见 `tests/test_reference_joint.py` 的 `MergedModelTests` 以及扩展到 merged 的推理、训练、恢复、部署测试；汇总脚本用联合实验的真实逐例数据回放，严重错号计数（A 5、KV-pos 3、NB-pos 2、JOINT 0）、区间和去掉 126 后的数字与人工分析一致。
- 未核：CUDA 上的确定性反向、显存和耗时；任何性能结论。

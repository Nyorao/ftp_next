# K2-A 与 K2-B 同行组织判别实验计划

> **2026-12-25 已结项**　以下为历史方案，训练和探针入口已移除，复现代码见提交 `5ff4725`。K2 系列未超过 K0，后续消融与 Q27 已取消。[最终整卷结果](k2v2_rc_ds_20261225.md)

2026-12-23 · SPIDER for_next · 10% 标注（17 例，344 片）· seed 42

## 1. 要验证的问题

[原 K2](row_semantics_plan_20261221.md#8-k0-与-k2-分割训练)在 21 例验证中，三类前景 Query 给同行本类的权重从 7.756% 增至 12.358%。但在盘和管同时出现的 340 个切片行里，椎管 Query 对管与盘的平均打分差为 −0.252，椎间盘 Query 对盘与管的差为 +0.569。K2 末步 Dice 为 85.545%，K0 为 85.954%。接下来检验直接监督同行排序是否改善组织区分，以及保留融合前的多粒度文本响应能否进一步改善分割。

| 组别 | 病例参考分支 E3 打分 | 同行排序监督 | 用途 |
|---|---|---|---|
| K0 | 原上下位置 | 无 | 固定选片基线 |
| K2 | 融合后点积 | 无 | 原语义对照 |
| K2-A | 融合后点积 | 有 | K2-A 减 K2 衡量监督收益 |
| K2-B | 融合后点积加交叉匹配 | 有 | K2-B 减 K2-A 衡量匹配修正收益 |

K2-B 为新增主实验，另与 K0 配对。两组从与 K2 相同的初始化和训练计划开始，各训练 17,200 步。共用 K2 的冻结 A、训练概率缓存、固定选片、图文投影包和逐片响应缓存。保留 E4、邻片分支、Value、组织锚定、20 类输出和 EMA，不覆盖旧配置、检查点、评分或日志。

## 2. 先接入同行损失，再扩展打分

1. 对每个有标注的目标片和固定参考片使用同一几何变换。取 E3 每格中椎骨、椎管、椎间盘的面积占比。未标注样本不读取掩膜，训练标签只参与损失计算，验证、推理和 EMA 教师前向无需标签。
2. 使用原始上下坐标分箱和有效性掩膜。对 Query $i$ 仅在与它同高度的参考行 $r$ 上评分。主导前景 $c$ 占目标格面积须超过 50%。若 $c$ 和另一前景 $d$ 均在参考行出现，按标注占比 $R_{jc}$ 计算各组织的列平均打分。先对每种有向组织对的所有有效 Query 平均，再对该步存在的组织对等权平均。无有效对时该项为零，禁止用背景补负例。
3. 两组均使用 $L=L_{\rm seg}+\lambda_u L_{\rm pseudo}+\lambda_r L_{\rm row}$。首轮暂定 $\lambda_r=0.1$，从第 1 步起固定，两组同值。原伪标签权重调度不变。

$$
\bar s_{i,c}=\frac{\sum_{j\in r} R_{jc}s'_{ij}}{\sum_{j\in r}R_{jc}},
\qquad L_{\rm row}=\operatorname{mean}_{c\ne d}\operatorname{mean}_{i\mid c,d}
\operatorname{softplus}(\bar s_{i,d}-\bar s_{i,c}).
$$

K2-A 使用 $s'_{ij}=s_{ij}=q_i^\top k_j/0.1$。K2-B 在融合前，逐粒度取去均值的前景响应 $z(p)=p_{1:3}-\operatorname{mean}(p_{1:3})$，这里的下标 1 到 3 包含三个前景通道。

$$
u_i=[z(N_i^{48}),z(A_i^{12})],\qquad
v_j=[z((N_j^{48}+N_j^{96})/2),z(A_j^{12}),z(R_j^{96})],
$$
$$
s'_{ij}=s_{ij}+u_i^\top Bv_j,\qquad B\in\mathbb{R}^{6\times9},\quad B_0=0.
$$

K2-B 只新增 54 个可学习参数，修正项直接加到温度缩放后的打分。行内 softmax 使用新打分，门控证据保留原打分。修正作用于每个有效候选行，排序监督仅作用于同高度行。四头各行总权重守恒，原有全局残差门不变。

## 3. 记录与验收

- 保留学生第 1 步和每 25 步的 row_semantics、原参考和邻片残差门、教师每 430 步的逐病例门值、粒度系数、分头总变差、熵、匹配分数与非自参考统计。继续写出同一步的 row_step_*.npz，保留原始 Query、Key、融合系数、行门、候选索引和重排前后权重。
- 新增排序损失、系数、有效对数量、每个有向组织对的计数和本类减另一类的平均打分差。K2-B 另记录修正矩阵范数和样例修正值。原 K2 的字段与读取方式保持兼容。
- 用合成数据验证同高度分箱、混合格面积权重、空行和无效列、标签隔离、损失方向、交叉矩阵梯度、零初始化等价、门控不变和行总量守恒。验证续训、教师验证、保存与重载。用本机现有缓存检查 17 个标注病例在新损失中的覆盖情况。
- 训练前按 [AGENTS.md](../AGENTS.md) 跑冒烟测试并检查 GPU。两个实验臂使用独立目录和日志，保留原版 K2 入口。正式评分采用 last.pt、teacher1、offset_linear 和同一 21 例 valid。检查主 Dice、椎管及椎间盘 Dice、背景误检、条件错号率和严重错号例数。按病例配对报告差值与 95% 区间。
- 复用同行注意力诊断，分别比较同高度、非自参考、完整窗口、本类占前景份额和固定候选的盘管双向偏好。检验椎管对盘打分差能否转正，并检查其余有向组织对。注意力改善不能替代末步分割收益。此次不启动 Q27，不读 test。

## 4. 运行和复核

训练入口（`scripts/run_row_semantics.py`）通过 `--arm K2-A`、`--arm K2-B` 指定实验臂，省略该参数时仍为原版 K2。已有 K2 投影包和缓存直接复用。新配置分别位于研究目录的 `pct10/configs/JOINT-pos-TA-K2-A.json` 与 `pct10/configs/JOINT-pos-TA-K2-B.json`。同名配置若参数不同，入口拒绝覆盖。

从仓库根目录核对数据并生成配置，以下命令不会启动训练。

```bash
PYTHON=/home/zhp/.conda/envs/mamba/bin/python
STUDY=outputs/jointpos_mt_long_200e_seed42_for_next_20261207
ALIGN=outputs/row_alignment_s42_20261222_SoxCK0/run
for ARM in K2-A K2-B; do
  "$PYTHON" scripts/run_row_semantics.py --study "$STUDY" --alignment "$ALIGN" --arm "$ARM" --prepare-only
done
"$PYTHON" -m pytest -q tests/test_smoke.py tests/test_row_mixer.py tests/test_row_ranking.py tests/test_probe_k2_row_attention.py
```

正式训练和续训时，先按仓库说明检查 GPU 和已有会话，在独立后台会话中执行下面的单臂命令。将 `ARM` 设为需要的实验臂，`GPU` 设为空闲的物理卡编号。续训沿用同一命令。启动器日志保存在独立的 logs 目录中。

```bash
ARM=K2-A
GPU=1
mkdir -p "$STUDY/pct10/logs"
tmux -L ftp_row_s42 new-session -d -s "row_$ARM" -c "$PWD" \
  "exec env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU '$PYTHON' -u scripts/run_row_semantics.py --study '$STUDY' --alignment '$ALIGN' --arm '$ARM' --device cuda:0 >> '$STUDY/pct10/logs/$ARM.launch.log' 2>&1"
```

两组分别输出到 `pct10/JOINT-pos-TA-K2-A/` 和 `pct10/JOINT-pos-TA-K2-B/`。检查实际训练日志 `pct10/logs/JOINT-pos-TA-<臂>.log` 和 run 的 `status.json`。末步完成后入口调用 `score.py`，加入已完成的 K0、K2 和另一实验臂。配对方向以 `paired.csv` 的 `arm_b − arm_a` 为准。

### 记录字段

| 位置 | 保留字段或新增内容 |
|---|---|
| `metrics.jsonl` 的 `row_ranking` | 每步记录未加权损失、系数、有效 Query 与负类的组合数。详细日志按六个方向记录 `count` 和 `margin`，无样本的方向为 null。K2-B 另有更新前的 `cross_matrix_norm` |
| `metrics.jsonl` 的 `row_semantics` 和 `valid_step_*.json` 的 `teacher1.cases[].row_semantics` | 保留 g、加权 g、五项融合系数、分头 TV、熵、原相似度匹配及非自参考统计。K2-B 的 `cross_logit_delta` 记录有效列上修正值的数量、均值与绝对值均值 |
| `row_step_*.npz` | 原门控及注意力样例字段不变。K2-B 额外保存中心 Query 按候选列对齐的 `cross_logit_delta`，可用原点积除以 0.1 再加该项还原修正后打分 |

### 末步同行诊断

诊断工具（`tools/probe_k2_row_attention.py`）使用正常前向的实际打分，核对预测和行总量，在推理后读取标注评分。每个臂选独立新目录。旧采集数据仍可做原有注意力统计，新增打分差需要含 `same_tissue_logits` 的新采集数据。

```bash
OUT="$STUDY/attention/$ARM"
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" tools/probe_k2_row_attention.py capture --arm "$ARM" \
  --study "$STUDY" --out "$OUT" --device cuda:0
"$PYTHON" tools/probe_k2_row_attention.py score --out "$OUT"
```

在 `matched.csv` 中筛选 `target=canal` 和 `other_query=disc`。目标片与参考片的行按原 SI 坐标匹配。`own_logit_margin` 是椎管 Query 给椎管的平均打分减给盘的平均打分，单位为 logit。`own_advantage_pp` 则比较两类 Query 给椎管的最终行内权重，单位为百分点。两者分开报告。

## 5. 启动前核对结果

已生成两组配置，加载原 K2 末步检查点，核对首轮训练几何与已存在的缓存。17 例均存在有效比较，344 片中 263 片有至少一个有效有向组织对，合计 19,348 个 Query 与负类组合。17 张自参考片的目标和参考标注逐像素相同。各方向样本数如下。

| Query | 椎骨负类 | 椎管负类 | 椎间盘负类 |
|---|---:|---:|---:|
| 椎骨 | — | 9,091 | 5,253 |
| 椎管 | 1,667 | — | 1,090 |
| 椎间盘 | 1,120 | 1,127 | — |

用原 K2 已保存的 21 例 Query、Key 和标注复核新增诊断，与独立计算的 252 项逐病例有向打分差相比，最大绝对误差小于 $1.6\times 10^{-7}$。以上数据仅反映监督覆盖和实现一致性。两组分割效果须待正式训练后评估。

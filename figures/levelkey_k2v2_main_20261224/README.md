# LevelKey-K2v2 主图（2026-12-24）

按 `claud_research` 上 e67c091 的代码画 K2v2 及其 A、B 两个变体（实验代号 JOINT-pos-TA-K2v2 / -K2v2-A / -K2v2-B，入口 `scripts/run_column_attention.py`）。替换 12-23 的旧 K2（RowMixer）图，旧图目录已删除。生成程序由 `../levelkey_main_20261214/` 一路改来。

**结果状态**：已停止（2026-12-25）。K2v2-B 末步主 Dice 84.617%，低于 K0 的 85.954%。代码已从仓库移除，可从提交 `5ff4725` 取回。图只画结构。

K2v2 = K0（JOINT-pos-TA + `reference_sampling: fixed`）+ E3 上一个独立的列注意力分支。位置分支（病例片、i±1）选 SI 行，并对同一行的所有 AP 列取等权；K2v2 只补“同一高度的列之间有什么差别”：

- *A*<sub>i·</sub> = softmax<sub>j</sub>(*q*<sub>i</sub>·*k*<sub>j</sub>/0.1 [+ *u*<sub>i</sub><sup>T</sup>B*v*<sub>j</sub>，仅 B])，*j* 是参考片上与查询同一高度（半行以内）的格子；
- *D*<sub>ij</sub> = *A*<sub>ij</sub> − 1/*n*，每行和为 0，列之间无差别时输出 0；
- 残差 = tanh(*a*) · *W*<sub>o</sub> Σ<sub>j</sub> *D*<sub>ij</sub> *W*<sub>v</sub> *V*<sub>j</sub>，*a* 初值 0，*W*<sub>o</sub> 无偏置，所以第 1 步与 K0 相同。
- *q* 混合目标片的零样本 N48、A12 响应，*k* 混合参考片的 mean(N48, N96)、A12 响应。混合权重只读这些响应本身，不读分割特征。没有 R96 投影，也没有关系文本和行内门控。
- K2v2-A 加 0.1 *L*<sub>row</sub>：在有标注的目标片上，要求查询格子对同组织参考格子的打分高于对其他前景组织的打分（softplus 成对排序）。K2v2-B 在 A 的基础上加 6×6 矩阵 B，作用于去掉前景均值的组织响应 *u*、*v*。*L*<sub>row</sub> 的梯度只到混合权重（和 B），不进编码器。

与 12-14 主图相比：(a) *r* 训练时也固定，加冻结 BiomedCLIP 和虚线的排序损失框；(b) E3 多一个独立的 “Column attention” 分支，和位置分支的残差一起加到 E3；(c) 换成 K2v2 机制；(d) 训练和部署都加上 BiomedCLIP。部署需要冻结 A、冻结 BiomedCLIP、LevelKey-K2v2 三个网络。

本目录保留历史 SVG、PNG 和 PDF。绘图脚本见提交 `5ff4725`。[结项记录](../../docs/k2v2_rc_ds_20261225.md)列出 3D 评分，现用 JOINT-pos-TA 架构见[主图](../levelkey_main_20261214/README.md)。

## K2v2 相关图块与代码（e67c091）

| 图中模块 | 代码位置 | 说明 |
|---|---|---|
| 独立 E3 分支 | `levelkey/models/reference.py:211-216`、`:321-323`、`:344-345` | 与病例、邻片位置分支的残差相加；只在 E3 |
| Query / Key fields | `levelkey/data/row_features.py:111-117` | 查询 N48 + A12；键 mean(N48, N96) + A12（K2v2 不带 R96） |
| *β*-mix → *q*, *k* | `levelkey/models/column_attention.py:30-35`、`:49-56` | 由响应本身预测，零初始化 = 等权 |
| Column score，B | `levelkey/models/column_attention.py:36`、`:57-61`；`levelkey/models/row_semantics.py:10-13` | *u*、*v* = 每个尺度去掉前景均值的响应 |
| 同一高度、softmax、*D* | `levelkey/models/column_attention.py:64-75` | 半个 E3 行以内；行和为 0 |
| Σ *D* *W*<sub>v</sub> *V*、*W*<sub>o</sub>、tanh(*a*) | `levelkey/models/column_attention.py:37-40`、`:91`、`:95` | *V* 来自共用的病例 mask encoder |
| Row ranking (A/B) | `levelkey/training/row_ranking.py:8-56`；`levelkey/training/reference_step.py:75-99`；`levelkey/data/reference_cache.py:211-214` | 参考片标签只进损失，不进模型输入 |
| 三个臂的配置 | `scripts/run_column_attention.py:33`、`:66-73` | `row_module: column`，权重 0.1，B 用 `row_cross_match` |

其余图块的代码位置见 `../levelkey_main_20261214/README.md`（按 2b7f39d 核对，之后行号可能有偏移）。

## 图里简化的地方

- (a) 把 BiomedCLIP 的输出画进病例分支的输入框；实际上 *q* 来自目标片 *x*<sub>i</sub>，*k* 来自 *r*。
- (a) 排序损失框只画了标签输入；它读的是学生网络 E3 列分支在有标注样本上的打分，以及目标片和参考片的标签。
- (c) 底部条形图是示意，不是实测数值。
- CutMix 区域内，学生改用供体样本的参考库和行特征（`reference.py:324-339`）。

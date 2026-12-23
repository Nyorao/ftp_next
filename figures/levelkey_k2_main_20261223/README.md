# LevelKey-K2 主图（2026-12-23）

按 `claud_research` 上 847cf6c 的代码画 K2（实验代号 JOINT-pos-TA-K2，入口 `scripts/run_row_semantics.py`）。由 `../levelkey_main_20261214/` 的生成程序改来，12-14 版没动。

**结果状态**：seed 42、10% 标注、`last.pt`、`teacher1`、V7、21 例 valid 上，K2 主 Dice 比 K0 低 0.408 [−1.228, +0.347]，区间跨零。图只画结构，不代表 K2 优于 K0。

K2 = K0（JOINT-pos-TA + `reference_sampling: fixed`，训练时也用推理的参考片 *r*）+ 病例分支 E3 的 `RowMixer`。与 12-14 版的差别：

- (a)：*r* 固定；新增冻结 BiomedCLIP，给病例分支提供行特征（*x*<sub>i</sub> 的 *Q*，*r* 的 *K*）。两张网络的 E3 病例分支都带 K2。
- (b)：E3 的病例参考注意力标为 “Ref. attn + K2”，E4 和邻片分支不变。
- (c)：换成 K2 机制。原位置注意力 *w*<sup>0</sup> 在每个头、每个 SI 行内的总量 *m* 不变；门控 *g* 把其中一部分按语义匹配 softmax<sub>AP</sub>(*Q*·*K*/0.1) 重分配。原 (c) 的位置键注意力细节见 12-14 版。
- (d)：训练和部署两条路都加上 BiomedCLIP。它读原生 canonical 切片（按物理尺寸取 12/48/96 mm 小块，28² 网格），不读 224² 图。部署需要冻结 A、冻结 BiomedCLIP、LevelKey-K2 三个网络（加细化头是四个）。

```sh
python3 figures/levelkey_k2_main_20261223/gen_levelkey_k2_figure.py
node figures/levelkey_k2_main_20261223/render.js
```

## K2 相关图块与代码（847cf6c）

| 图中模块 | 代码位置 | 说明 |
|---|---|---|
| *r* fixed | `levelkey/data/reference_cache.py:180-182`；`levelkey/config.py:158-160` | 训练时取 `cache.selected`（A 预测椎管面积最大），目标片本身也可能是 *r* |
| K2 只接在病例分支 E3 | `levelkey/models/reference.py:208-211`、`:301-305` | `reference_adapters[0]`，窗口 ±2 行 |
| Query fields（N48 + A12，零样本） | `levelkey/data/row_features.py:73-86`、`:102-108` | 4 组织名称提示 48 mm、属性提示 12 mm 的 softmax 响应 |
| Key fields（N48/96 + A12 + R96） | `levelkey/data/row_features.py:87-93`、`:102-108` | 名称取 48 与 96 mm 平均；关系通道经对齐研究的监督投影 |
| 训练时字段随目标仿射 | `levelkey/data/reference_cache.py:194-213`；`levelkey/data/row_features.py:176-180` | 磁盘缓存 `row_cache/`，从 MHA 原生切片按需生成 |
| *β*-mix → *Q*<sub>i</sub>, *K*<sub>j</sub> | `levelkey/models/row_semantics.py:43-52` | 由 LN 后的目标 / 参考 E3 特征预测，零初始化 = 等权 |
| Semantic match *s* = *Q*·*K*/0.1 | `levelkey/models/row_semantics.py:54-56`、`:16` | |
| Row gate *g* | `levelkey/models/row_semantics.py:20-21`、`:35-40`、`:52` | σ(Linear[*F*, max *Q*] + *γ* log 证据)，权重零初始化、偏置 −1，跨头共享 |
| Redistribute | `levelkey/models/row_semantics.py:7-26`、`:57-60` | *w* = *m*[(1−*g*)*P*<sup>0</sup> + *g* *P*<sup>s</sup>]，行质量守恒 |
| Position attention（*w*<sup>0</sup>） | `levelkey/models/reference.py:93-125`、`:127-149` | 原位置键不变，K2 只改权重；*V* 仍来自 mask encoder |
| 部署 BiomedCLIP | `levelkey/inference/predictor.py:191-202`；`levelkey/inference/reference.py:64-67`、`:92` | 每片算 *Q*，*r* 另算 *K* |
| 配置约束 | `levelkey/config.py:161-166` | 只能配合固定 *r*、case_neighbors、组织锚定 |

其余图块的代码位置与 `../levelkey_main_20261214/README.md` 相同（那份按 2b7f39d 核对；之后 `reference.py` 等文件有改动，行号可能偏移）。

## 图里简化的地方

- 训练损失没有直接作用于 *w* 或 *g*，K2 只受分割损失和伪标签损失驱动。
- 初始化时 *g* ≈ 0.27，不是 0，所以 K2 的行内分布从第一步就和 K0 不同；但残差门 tanh(*g*<sub>1</sub>) 初值为 0，整体输出在初始化时仍与无参考网络相同。
- (c) 底部条形图是示意，不是实测注意力。
- (a) 把 BiomedCLIP 的输出画进了病例分支的输入框；实际上 *Q* 来自目标片 *x*<sub>i</sub>，只有 *K* 来自 *r*。
- CutMix 区域内，学生改用供体样本的参考库和行特征（`reference.py:310-319`）。

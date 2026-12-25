# FTP Next 训练与评估

## 数据集与环境

新训练统一使用 SPIDER `for_next` 数据集。从仓库根目录运行命令，本机使用项目的 `mamba` 环境。

```bash
cd /home/zhp/ftp_next
PYTHON=/home/zhp/.conda/envs/mamba/bin/python
SPIDER_DIR=/data/zhp/dataset_spine_for_next/spider
```

| 用途 | 路径 |
| --- | --- |
| 训练和逐片推理的 PNG | `/data/zhp/dataset_spine_for_next/spider/slice_png_order` |
| 整卷评估的 MHA | `/data/zhp/dataset_spine_for_next/spider/mha` |
| 几何清单 | `/data/zhp/dataset_spine_for_next/spider/spider_image_geometry_manifest.json` |
| 10% 和 20% 的病例划分 | `/data/zhp/dataset_spine_for_next/spider/splits/pct10.json` 和 `pct20.json` |

- `configs/reference_joint/seed{42,43,44}/` 已配置本机默认路径。仅在同一套 `for_next` 数据挂载到其他位置时设置 `SPIDER_PNG_ROOT`，指向该挂载下的 `slice_png_order`，并保留同级的 MHA、几何清单和划分文件。
- 10% 长程配置使用 17 个标注病例（344 片），20% 使用 34 个标注病例（713 片）。参考臂及 B1、F1 使用同一数据集、种子和标注划分的冻结 A 与概率缓存。
- 构建缓存和训练参考臂、B1 时会核对冻结 A 的种子、分辨率、数据根目录、标注与无标注文件、验证病例。迁移冻结 A 时保留同一 run 的 `split.json`。B1 与参考分支一起启用时，两者须使用同一份冻结 A 和训练缓存。

## 零训练预检

- [实验产物和清理记录](docs/comparison_experiments.md#2026-12-22-清理记录)列出已删除的 11 月旧权重、历史工具和归档位置。12 月 E1 的 B、O、O-shuffle 仍保留完整检查点，供轨迹分析和 Q21 使用。
- 本机 `jointpos_mt_long_200e_seed42_for_next_20261207` 的 20% 训练概率已清理。补训该预算的参考臂、运行 B1 或读取训练概率前，若 `pct20/cache/train/` 缺失，先按[重建说明](docs/comparison_experiments.md#重建-20-训练缓存)用冻结 A 生成。整卷验证和 10% 实验不受影响。
- 已约定方案中的本地零训练预检可直接启动，无需另行确认。先检查已有结果和运行中的进程，避免重复计算。需要 GPU 时先用 `nvidia-smi` 选择空闲卡，使用独立输出目录，保留日志。
- [行内组织语义预检](docs/row_semantics_plan_20261221.md)的 `check` 只核对输入。前两阶段使用 `run`，结束后核对退出状态、`directions.json`、`summary.json` 和两份逐病例表。预检不自动启动训练或 Q27 干预。

## 正式训练

### 启动前

```bash
"$PYTHON" -m pytest -q tests/test_smoke.py
nvidia-smi
```

冒烟测试通过后再启动正式训练。该检查只需运行上述 pytest，用合成数据验证训练和续训。无需另外运行 `scripts/train.py --smoke-test` 或真实数据的 GPU 冒烟训练。根据 GPU 占用选择设备，`CUDA_VISIBLE_DEVICES` 指定物理卡后进程内使用 `cuda:0`。

### 后台启动 10%／20% 长程训练

用集群调度器、独立的 tmux 会话或等效的脱离终端方式启动，将日志写入文件。以下示例使用 GPU 0，启动时按实际占用修改 `GPU`。新实验使用自己的输出目录和会话名。

```bash
GPU=0
STUDY=outputs/jointpos_mt_long_200e_seed42_for_next
SESSION=ftpnext_for_next_seed42
mkdir -p "$STUDY"
tmux new-session -d -s "$SESSION" -c "$PWD" \
  "exec env CUDA_VISIBLE_DEVICES=$GPU '$PYTHON' -u scripts/run_jointpos_mt_long.py --output-dir '$STUDY' --seed 42 --budgets 10 20 >> '$STUDY/queue.log' 2>&1"
tmux list-panes -t "$SESSION" -F '#{session_name} #{pane_pid} #{pane_current_command}'
tail -n 20 "$STUDY/queue.log"
```

- 长程入口依次跑各预算的 MT、冻结 A、缓存和主方法 JOINT-pos-TA（LevelKey = JOINT-pos + F1 组织锚定，每 20 epoch 存一个检查点），训练日志在 `$STUDY/pct*/logs/`。只跑一个预算时用 `--budgets 10` 或 `--budgets 20`。用 `--seed` 切换种子时另建研究目录。需要无锚消融 JOINT-pos 时加 `--with-no-anchor`（在 JOINT-pos-TA 之后训练）。需要 200 epoch 的 A 对照时加 `--with-a200`。`--with-anchor` 已删除，传入会报错。
- 已有 JOINT-pos 和 JOINT-pos-TA 的旧研究目录可直接用同一命令重跑：两者的配置与旧入口写出的逐字一致，入口只补训缺的阶段。
- 启动后检查实际训练日志出现步数，并核对对应 run 的 `status.json` 和 PID。记录种子、预算、GPU、PID 或作业 ID，以及日志路径。确认训练能在结束 Codex 会话后继续运行，即可结束启动任务。仅在用户明确要求时持续监控或等待完成。

### 单个实验臂与派生训练

在独立后台会话或调度作业中运行下列命令。单臂 YAML 的输出和缓存位于 `outputs/reference_joint_for_next/`。标准顺序是先训同种子的 A，再构建缓存，最后训练参考臂。下例训练主方法 JOINT-pos-TA；无锚消融 JOINT-pos、KV-pos 和 NB-pos 使用同种子的对应 YAML 和同一缓存。

```bash
CONFIGS=configs/reference_joint/seed42
"$PYTHON" scripts/train.py --config "$CONFIGS/A.yaml" --device cuda:0 &&
"$PYTHON" scripts/build_reference_cache.py --config "$CONFIGS/JOINT-pos-TA.yaml" --device cuda:0 &&
"$PYTHON" scripts/train.py --config "$CONFIGS/JOINT-pos-TA.yaml" --device cuda:0
```

在同一 `for_next` 长程研究的基线与缓存就绪后，可加跑 B1 或 F1。下例只列训练入口，启动时使用相同的后台方式并记录日志。

```bash
# B1 示例采用锚片标尺，σ=8。按同预算的 anchor_diagnostics.py z4 预检选参数。
"$PYTHON" scripts/run_pseudo_ruler.py --study "$STUDY" --budget 10 --arm A --ruler anchor --sigma 8

# 只给仅有 JOINT-pos 的旧研究补训 JOINT-pos-TA，输出到 pct10/JOINT-pos-TA。for_next 研究直接重跑长程入口。
"$PYTHON" scripts/run_pseudo_anchor.py --study "$STUDY" --budget 10 --checkpoint-every 1720

# 行内语义方案的 K0：复制 JOINT-pos-TA 配置，仅把训练参考片改为推理同款固定片（reference_sampling: fixed），输出到 pct10/JOINT-pos-TA-K0。
"$PYTHON" scripts/run_fixed_reference.py --study "$STUDY" --budget 10
```

### 日志与续训

- 将 stdout 和 stderr 写到单个 run 的输出目录之外。新 run 的输出目录须为空。用 `status.json` 和训练日志查看进度，用 `result.json` 的 `status=completed` 和最终步数确认完成。
- 长程与 B1、F1 入口使用原研究目录和相同参数重跑。已有 `last.pt` 的未完成阶段会从检查点续训，完成的阶段会跳过。单臂训练用 `"$PYTHON" scripts/train.py --resume <run>/last.pt --device cuda:0`，其中 `<run>` 替换为实际 run 目录。
- 未完成的训练使用检查点保存的原配置、数据、划分和输出目录。续训校验源码哈希，训练期间避免更新当前作业使用的代码。旧实验源码不一致时，从仓库根目录使用 `"$PYTHON" <run>/sources/scripts/train.py --resume <run>/last.pt --device cuda:0`，保留原来的 `source_hashes.json`。
- 对已达最终步数的 `last.pt` 执行新版 `--resume` 会直接返回完整结果。若缺少结果或最终验证记录，会从 `valid_step_<最终步数>.json` 恢复，不重写检查点。已完成的 run 不支持回退到早期步数续训。

## 评估

所有分割指标都先按病例将完整的 2D 预测切片重组为原始网格上的 3D 体积，再与整卷 GT 比较。核对切片顺序、轴向、翻转和尺寸，距离指标使用几何清单核实的三轴间距。逐片算分后取均值不能替代整卷评估。历史片内轮廓指标只作单独诊断，不混入 3D 结果表。配对比较和 bootstrap 均以病例为单位。

### 单检查点整卷验证

默认评估 `valid` 集。Mean Teacher 使用 `teacher1`。评估读取检查点保存的数据路径，测试集仅在用户要求时显式指定 `--split test`。

```bash
"$PYTHON" scripts/evaluate.py \
  --checkpoint "$STUDY/pct10/JOINT-pos-TA/last.pt" \
  --split valid --network teacher1 --device cuda:0
```

该入口输出原始体素网格的 Dice 和 IoU，与训练时的整卷验证口径一致。需要逐病例 JSON 时加 `--output-dir`，指定一个尚无 `results.json` 的目录。

参考臂显式评估 `--split test` 时，已有的测试缓存会先通过校验。若没有 `cache/test/` 目录，程序使用冻结 A 逐病例在内存中计算参考概率，不写入训练缓存。常规缓存构建仍只处理 `train` 和 `valid`。

### 已完成训练的完整评分与配对比较

比较同一数据集、种子、标注预算和验证病例的实验臂。主比较用 `last.pt`。如需单列验证集最优检查点，加 `--checkpoint best` 并注明它由同一验证集选出。对 `for_next` 评分时显式传入该数据的几何清单。

```bash
"$PYTHON" scripts/score.py --output-dir "$STUDY" \
  --checkpoint last --network teacher1 --device cuda:0 \
  --geometry-manifest "$SPIDER_DIR/spider_image_geometry_manifest.json" \
  --runs pct10/A pct10/A-B1
```

- `--runs` 接受相对研究目录的实际 run 名称。B1 与同预算的基础臂配对，例如 `pct10/A` 与 `pct10/A-B1`。主方法 `JOINT-pos-TA` 与同预算的 `MT` 比较，与无锚消融 `JOINT-pos` 配对。只需要指标时可加 `--no-predictions`。
- 224 网格放大回原尺寸统一用 V7（`offset_linear`：概率线性插值后 argmax，带常数偏移），这是训练期验证、`evaluate.py`、`score.py` 和 `predict.py` 的默认口径。2026-12-11 之前训练的 run 在训练日志里用的是最近邻；`score.py` 会按日志记录的方式核对体素计数，不需要额外参数。
- `teacher1` 的结果位于 `$STUDY/evaluation/last_valid_offset_linear/` 或 `best_valid_offset_linear/`，加 `--upsample nearest` 时位于 `last_valid/` 或 `best_valid/`。`student1` 的目录追加 `_student1`。若旧目录中已有学生评分，新的教师评分改用 `_teacher1` 后缀。以命令输出的目录为准。
- 复用评分前会检查检查点哈希、网络、放大方法、验证几何与评分口径。旧结果无几何摘要时核对已有病例和体素间距。先用 `--no-predictions` 评分后，可去掉该参数重跑以补齐预测 MHA。新版 `score.py` 还会记录每例预测文件的 SHA256，重跑时若文件缺失或哈希变化会重新评分。
- 用 `overall.csv` 看汇总指标，`per_case.csv` 看逐病例变化，`paired.csv` 看同预算下的配对差值及病例 bootstrap 95% CI。配对须使用相同网络、种子、数据和划分，验证病例集合须完全一致。以 `arm_a` 和 `arm_b` 确认差值方向，用 `excluded_cases` 和 `excluded_case_ids` 检查因指标无定义而排除的病例。
- 主 Dice 对每例中 GT 出现的前景类取均值，再对病例等权平均。`dice_union_present` 也计入只在预测中出现的类别。评估编号改进时一起报告条件错号率和严重错号病例数。严重错号指病例的条件错号率超过 5%。

### 椎间盘边界提示实验

- [实验说明与复现命令](docs/disc_boundary_prompts_20261214.md)使用同一研究已保存的 `JOINT-pos-TA+edge-cc` 验证预测和评分，固定 `last.pt`、`teacher1`、`offset_linear`、`component`。独立输出到新目录，保留主模型、缓存和原评分。
- `tools/train_disc_prompts.py` 仅用当前预算的完整标注病例训练局部分类器。完整实验需要本地 BiomedCLIP、BiomedBERT 和 `radiological_gradings.csv`。提示由模型预测的节段号索引，不能根据分级表中的节段集合增删结构。
- `tools/evaluate_disc_prompts.py` 只评估 valid。加 `--visual-only` 可在已有 `heads.pt` 上跳过读取分级。判断文本增益时同时比较纯视觉、直接分级、随机编码和打乱病例提示，区分片内 1 mm 轮廓匹配率与整卷 HD95。该实验未接入默认推理。

### E1 逐盘等级对齐

- [计划和复现命令](docs/disc_text_alignment_plan_20261215.md)对应 `for_next` 10% 研究。先用 `tools/prepare_disc_alignment.py` 在新目录生成 `targets.json`、`preflight.json` 和各组配置。O 使用正确等级，O-shuffle 在同节段、有无掩膜各自的病例池内错排。分级属于额外的训练监督。
- 在独立 tmux 会话中用 `scripts/run_disc_alignment.py --study "$STUDY" --gpus 1 3 0` 启动，按显卡占用替换编号。队列按 B、O、O-shuffle 顺序分配显卡，第 1,720 步暂停核对并自动续训，PID 会变化。不要把这次暂停当作完成，不要另起单臂重复训练。
- 进度见 `$STUDY/queue.log`、`$STUDY/logs/<臂>.log` 和 `$STUDY/pct10/<臂>/status.json`。阶段判定见 `$STUDY/reports/gate_*.json`。O 通过后才运行 M，后续 G、R 逐关决定。恢复队列时保留原配置、源码和分级表，确认原队列已退出后使用相同入口。部署仍只需原分割网络和冻结 A。
- [seed 42 首批结果](docs/disc_text_alignment_plan_20261215.md#6-第一批结果)位于 `outputs/disc_alignment_pct10_s42_20261215/`。B、O、O-shuffle 均完成 17,200 步。`reports/gate_O.json` 的 `passed=false` 表示队列按计划结束，M、G、R 只有预生成的配置，无需补训。

### 椎间盘边界两侧的图文差分

- [Q21 零训练验证计划](docs/disc_boundary_directions_plan_20261217.md)由 `tools/probe_disc_boundary_directions.py` 实现，依次运行 `text`、`gt`、`predict`、`score`，命令见脚本开头。冻结 BiomedCLIP 双塔，先用 17 例标注训练病例构造已知偏移，再从 B 的 21 例 valid 原始 V7 预测生成候选。先保存分数和位移，再读取 valid GT 评分。不读取无标注病例的隐藏标签、患者分级或 test。

### K2 行内语义分割

- [对齐结果和分割命令](docs/row_semantics_plan_20261221.md#8-k0-与-k2-分割训练)对应 `for_next`、seed 42、10%。17 例空间关系监督对齐按病例留出，T3 减 T1 为 +2.874 个百分点。该数值衡量组织检索覆盖率，分割主比较仍用 K2 减 K0 的末步整卷验证 Dice。
- 两臂使用 `tmux -L ftp_row_s42`。本次 K0 按记录的独立源码续训。K2 的 `scripts/run_row_semantics.py` 复用 `configs/JOINT-pos-TA-K2.pt` 与投影摘要，按需生成 `pct10/row_cache/`，第一次遇到每片时需要本地 BiomedCLIP 和额外计算时间。每步可查 `metrics.jsonl`，第 1 步和每 25 步的 `row_semantics` 记录语义门控及分头权重变化。
- 两组完成后用 `last.pt`、`teacher1`、`offset_linear` 和同一 21 例 valid 配对评分。仅在 K2 主 Dice 严格高于 K0 时考虑 Q27。不要依据检索覆盖率、单次门值或最佳检查点启动干预。
- [12 月 24 日集群实验计划](docs/cluster_experiments_20261224.md)列出多种子对照、文本方向和面积标签实验。其中第 3、4 节的 K2v2 系列已停止，不要再提交。原 K2 末步主 Dice 85.545%，低于 K0 的 85.954%，未触发 Q27。K2v2-B（末步 84.617%，低于 K0）与行列分工损失 RC、DS（84.290%、83.334%，低于 JOINT-pos-TA 的 85.768%）于 12 月 25 日停止，代码已移除，需要时从提交 `5ff4725` 取回。并行任务按计划第 7 节分别训练、统一评分，提交前先查在跑的臂。

### 单卷推理

- `scripts/predict.py` 优先使用显式传入的 `--geometry-manifest`，否则自动查找输入所在目录及上级数据目录的几何清单，再查仓库清单。匹配后核对体素哈希与尺寸。推理回执记录实际使用的清单和输出几何。已知头信息异常的病例（如 `SPIDER_126`）须能核实修正信息。
- 参考臂检查点沿用格式 3，新增训练时冻结 A 的实际 SHA256。旧检查点从原配置或参考臂的 `split.json` 恢复哈希。冻结 A 移动后用 `--reference-teacher` 指定新路径。仅当旧检查点和划分文件均无法提供哈希时，用 `--reference-teacher-sha256` 提供原实验缓存回执中的 `teacher_sha256`。

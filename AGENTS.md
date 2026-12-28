# LevelField 训练与评估

从仓库根目录运行。旧代码（`levelkey/`）的训练可能仍在 `~/ftp_next` 里进行，本分支放在独立的 worktree，不要在那个目录切换分支或 `git pull`。

```bash
cd ~/ftp_next && git fetch origin claude/project-thread-wv8uxr
git worktree add --detach ../ftp_next_levelfield origin/claude/project-thread-wv8uxr
cd ../ftp_next_levelfield
PYTHON=/home/zhp/.conda/envs/mamba/bin/python
SPIDER_DIR=/data/zhp/dataset_spine_for_next/spider
OLD=/home/zhp/ftp_next/outputs/jointpos_mt_long_200e_seed42_for_next_20261207
```

## 数据

统一使用 SPIDER `for_next`：`$SPIDER_DIR/slice_png_order`（PNG）、`mha`（整卷评估）、`spider_image_geometry_manifest.json`、`splits/pct{10,20}.json`（病例划分）。数据挂在别处时设置 `SPIDER_PNG_ROOT`，指向该处的 `slice_png_order`，同级目录要齐全。10% 是 17 个标注病例（344 片），20% 是 34 个（713 片）。

## 1. 零训练检查（CPU）

对旧研究已保存的 valid 预测只做重编号，看坐标场对真实错误有没有用。

```bash
"$PYTHON" tools/field_check.py --evaluation "$OLD/evaluation/last_valid_offset_linear" \
  --arms pct10/MT pct10/JOINT-pos-TA --output outputs/field_check_s42
```

需要这些臂的 `predictions/*.mha`（`score.py` 不带 `--no-predictions` 时会写）。结果在 `report.md`：`field` 不高于 `base`，说明坐标场在推理时没有价值；`majority` 与坐标场规则和改号强度相同，只把曲线换成其他片的多数票，曲线是否必要看 `field` 减 `majority`，判据写在脚本开头；`vote` 改号太弱，只为和旧报告对照；`field_gt` 是上限。`field_seen` 不允许改成同病例其他片都没预测过的节段，它是看过 seed 42 结果后加的，在 seed 42 上只算探索。加 `--votes pct10/A` 可改用另一个臂已保存的预测投票（同样需要它的 `predictions/*.mha`；存的是硬标签，不是训练缓存里的概率）。报告还列出参考里没有的节段、被挡掉的改号，以及逐例改对和改坏的节段。

## 2. 训练

```bash
"$PYTHON" -m pytest -q tests
nvidia-smi
GPU=0; STUDY=outputs/levelfield_s42; mkdir -p "$STUDY"
tmux new-session -d -s levelfield_s42 -c "$PWD" \
  "exec env CUDA_VISIBLE_DEVICES=$GPU '$PYTHON' -u scripts/run_study.py --output-dir '$STUDY' --budget 10 >> '$STUDY/queue.log' 2>&1"
tail -n 20 "$STUDY/queue.log"
```

- 依次训练 LevelField 和 LevelField-nofield，各 200 轮，每 5 轮整卷验证一次。用 `--arms` 选臂；两张卡并行时各用一个 `--output-dir`。
- MT 在 CPU 合成数据上与旧代码逐位一致，旧研究的 MT 可直接作基线，不必重训。需要重训时加 `--arms MT`。
- 输出在 `$STUDY/pct10/<臂>/`，训练日志在 `$STUDY/pct10/logs/<臂>.log`，进度看 `status.json`，完成以 `result.json` 的 `status=completed` 为准。
- 中断后重跑同一命令即从 `last.pt` 续训；第一个检查点之前中断的目录会改名为 `<臂>.aborted_<时间>` 后重来。续训会核对源码哈希，训练期间不要更新这个 worktree。
- `metrics.jsonl` 里的 `field_disagreement` 是坐标场与本片节段不一致的像素比例，`field_outlier_share` 是估计的离群比例。前者长期接近 0 表示坐标场没有起作用。
- `field_prior.json` 的 `polynomial_level_agreement` 检查曲线本身够不够用：给定组织时，由曲线得到正确节段的标注像素比例。

## 3. 评分

```bash
"$PYTHON" scripts/score.py --output-dir "$STUDY" --device cuda:0 \
  --geometry-manifest "$SPIDER_DIR/spider_image_geometry_manifest.json" \
  --baselines "$OLD/evaluation/last_valid_offset_linear" --baseline-arms pct10/MT pct10/JOINT-pos-TA
```

- 主比较用 `last.pt`、`teacher1`、`offset_linear`。`--checkpoint best` 由同一验证集选出，偏乐观，需注明。
- 结果在 `$STUDY/evaluation/last_valid_offset_linear/`：`overall.csv` 汇总，`per_case.csv` 逐病例，`paired.csv` 配对差与 bootstrap 95% CI（按 `arm_a`、`arm_b` 确认方向）。
- `--network teacher1_local` 用同一份权重但不做重编号，另存一个目录，可看坐标场在推理时的贡献；没有坐标场的臂会跳过。
- 同时报告条件错号率和严重错号病例数（条件错号率超过 5% 的病例）。
- 只评 valid。`scripts/evaluate.py --split test` 仅在用户要求时使用。

## 4. 其他入口

```bash
"$PYTHON" scripts/evaluate.py --checkpoint <run>/last.pt --device cuda:0      # 单检查点 Dice/IoU
"$PYTHON" scripts/predict.py --checkpoint <run>/last.pt --input spine.mha --output outputs/pred.mha
```

`predict.py` 自动查找输入附近的几何清单，也可用 `--geometry-manifest` 指定。旧 LevelKey 检查点请用 `claud_research` 的代码评估；普通 MT 检查点两边都能读。

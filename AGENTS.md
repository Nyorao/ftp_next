# 训练启动

- 新训练统一使用 `/data/zhp/dataset_spine_for_next/spider/slice_png_order`。几何清单使用同级的 `spider_image_geometry_manifest.json`，10% 和 20% 长程训练使用同级 `splits/pct10.json` 和 `splits/pct20.json` 的病例划分。
- 在其他机器上，只能把 `SPIDER_PNG_ROOT` 指向同一套 `for_next` 数据的挂载位置。参考臂以及 B1、F1 等派生训练使用同一数据集、种子和标注划分的冻结 A 与缓存。续训按原检查点保存的配置执行。
- 启动正式训练前，用项目训练环境执行 `python -m pytest -q tests/test_smoke.py`。无需另外运行 `scripts/train.py --smoke-test` 或真实数据的 GPU 冒烟训练。
- 正式训练以独立于 Codex 会话的方式后台运行。使用集群调度器、独立的 `tmux` 会话，或等效的脱离终端方式，将日志写入文件。确认训练已在后台启动并能在退出 Codex 后继续运行，记录 PID 或作业 ID 和日志路径即可。
- 默认在确认后台启动后结束任务。只有用户明确要求时才持续监控训练或等待完成。

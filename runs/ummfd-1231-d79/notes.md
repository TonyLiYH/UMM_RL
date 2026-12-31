# T868 执行说明

- T867 的探索性补测。首份报告 9f2520d，执行提交 7857cb6bf42a97cd469ebe7e823459b901cfae9f。只读引用 T867 的 Janus 方向和实测损失。模型、样本与权重修改一致。新盘挂载、空间、权限和探针经两侧核验。容器输入 /dockerdata/ummfd1227，实测证据在 /group/40275/yihangli/experiments/umm-pt/runs/ummfd-1231-d79。历史依赖见 configs/condition/decisions.json。
- 先核对候选与原矩阵的身份和每项改动的范数，再以原生头输出复算有效目标和完整后验分布。对每个实际位置，分别计数原本正确、由对变错、由错变对和预测改变。KL 对每个目标等权。原本命中数为零则保留率缺失。文本命中不包含固定前缀。图像命中按图像码统计，不适用于 Show-o2 的连续速度。
- 16:15:42 Hunyuan 6 号卡正式分片 1 的启动复查只有守护，10 秒后另一任务也启动。保留现场，未操作其他任务。16:17:46 本方向退出零，992 次同条件损失重放均精确相等，已恢复。该时间只作成本账，不能作为独占卡计时。另一次 4 号卡预检发现忙，未启动，退出码 4。证据见 dispatch/T868.md。
- 复算时按 manifest.json 的 artifact_id 将已核实的文件放在本目录 artifacts/raw 下。运行 scripts/t868/summary.py 与 report.py。另用 scripts/t868/rank_check.py，参数为 T867 的 artifacts/raw 目录，重算保留维数表并复核相同条件读数。在开发机用 scripts/t868/receipts.py 只读导出运行摘要，把路径传给 scripts/t868/manifest.py。pass 仅代表执行完整性。

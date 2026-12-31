# T867 执行说明

- 预先固定的研究说明为 Hub 224f7a4。工单及首份报告 cb2a80e。实测提交 33750ca365a32bcb6af5625c477d2bd431fd0c97。沿用 T821 的开发样本、随机种子和前向统计。新盘与 Hunyuan 容器挂载、身份、容量、读写探针及启动脚本均已核验。输入为 /dockerdata/ummfd1227 的本地副本，运行时逐项校验 checkpoint 和照片。cjob 状态在 manifest.json 的 attempts，产物位于 /group/40275/yihangli/experiments/umm-pt/runs/ummfd-1231-d78。
- 技术作业重算两折和两个矩阵的基。用未中心化二阶矩，T821 对每个目标的激活除以其有效位置数，再对目标等权。用拟合半的基在另一半的激活能量上计算比例。仅有拟合覆盖不足以证明原模型需要这些计算。32 维文本候选接近拟合半实际目标位置数，仅作辅助分析。
- scripts/t867/check_axes.py 在 CPU 核对保存的基、正交性并描述重叠。重叠为两个正交基跨乘矩阵的 Frobenius 范数平方除以 16，取值 0 至 1。同一折比较两任务，同一任务比较两个拟合折。此项为辅助诊断。
- scripts/t867/replay_history.py 对照 T821 的逐目标、逐噪声与时刻记录，需传入 T821 的 runs/ummfd-1229-d32 目录。Janus 64 项最大绝对误差 1.11e-16，Show-o2 320 项为 2.22e-16。与保存的 T821 秩 16 参考覆盖率比较，最大误差为零。
- 复算时按 manifest.json 的 artifact_id 将已核实的文件放在本目录 artifacts/raw 下。运行 scripts/t867/summary.py、check_axes.py、paired_keep.py 和 report.py。在开发机用 scripts/t867/receipts.py 只读导出归档摘要。将该文件路径传给 scripts/t867/manifest.py。运行清单中的 pass 表示作业完成、摘要相符、还原合格。科学检验的结果按矩阵、任务、折、剂量分别报告。

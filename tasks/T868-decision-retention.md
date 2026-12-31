---
id: T868
title: Verify retained decisions after reversible candidate interventions
parent: T000
status: awaiting_review
priority: P0
owner: umm-pt-coordinator
reviewer: user
branch: agent/T868-decision-retention
depends_on: []
blocks: []
allowed_paths: ["tasks/T868-decision-retention.md", "tasks/README.md", "tasks/contracts/T868.acceptance.yaml", "src/comppareto/functional/", "tests/decision_retention/", "reports/T868/", "configs/condition/", "runs/ummfd-1231-d79/", "scripts/t868/", "dispatch/T868.md", "CHANGELOG.md"]
source_revision: "4d4f5f67fc610f3b5b53a27bc9fb7d5b80357b34"
created_at: 2026-12-31
updated_at: 2026-12-31
---

# T868　同一干预下保住多少预测

沿用 Hub 224f7a4 的依赖检验和 T867 固定执行版 33750ca365a32bcb6af5625c477d2bd431fd0c97。本项为开发集探索性补测，[首份报告](../reports/T868/first-report.md)在读新指标前固定。仅复用 T867 Janus-Pro 已校验的基与 16 对开发材料。禁止训练和使用独立确认集。证据提交本地分支，验收由用户负责。

小试 1 卡，合格后两折两处共 4 个分片，各 1 卡，可并行 1–4 卡，预估 0.2–1 H20 卡时。Hunyuan 0–7 或主力 1–7。每批按共享规则现场检查、登记和 cjob 执行。使用新盘独立运行目录。已有任务和守护自然运行。见[调度记录](../dispatch/T868.md)。

## 2026-12-31 开发集结果

执行 7857cb6，证据 8929904。[命中与变化](../reports/T868/result-summary.md) · [维数及置零对照](../reports/T868/rank-check.md) · [清单](../runs/ummfd-1231-d79/manifest.json)。5 项作业退出 0，核对 30 个文件，443 卡秒，约 0.123 H20 卡时。临时权重全部还原。四个正式分片重放含基线 3968 次，损失最大绝对误差为 0。注意力第二折与另一个方向短时共卡，耗时不能代表独占性能。

真实历史条件下，注意力完全删除图像方向合计使 51 个原正确码变错，删除文本方向使 6 个变错。只留图像方向比矩阵置零多保住 7 个原正确码，少新增 14 个正确码。两折相对置零保留率差的描述区间均跨零。该补测在看过部分损失后提出。没有验证自由生成或后训练的能力保持。

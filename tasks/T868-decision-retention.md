---
id: T868
title: Verify retained decisions after reversible candidate interventions
parent: T000
status: running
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

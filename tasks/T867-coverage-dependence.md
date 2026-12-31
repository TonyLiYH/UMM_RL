---
id: T867
title: Test whether dominant inputs support text and image generation
parent: T000
status: running
priority: P0
owner: umm-pt-coordinator
reviewer: user
branch: agent/T867-coverage-dependence
depends_on: []
blocks: []
allowed_paths: ["tasks/T867-coverage-dependence.md", "tasks/README.md", "tasks/contracts/T867.acceptance.yaml", "src/comppareto/functional/", "tests/coverage_dependence/", "reports/T867/", "configs/condition/", "runs/ummfd-1231-d78/", "scripts/t867/", "dispatch/T867.md", "CHANGELOG.md"]
source_revision: "4d4f5f67fc610f3b5b53a27bc9fb7d5b80357b34"
created_at: 2026-12-31
updated_at: 2026-12-31
---

# T867　输入覆盖与已有功能

执行 Hub 224f7a49e953c72205ec113921840743ce27dc77 的 EXPERIMENT_PLAN.md 前两步，增补保留与整矩阵置零对照。参见[首份报告](../reports/T867/first-report.md)。复用已固定的 T821 06eb4a2 代码和开发图对。仅用开发材料，禁止训练、变更持久权重和读取封存集。执行证据只在本分支提交。

每模型一个提取与技术检查，合格后按两折分别在 o、down 做双向比较。H20 主力 1–7、Hunyuan 0–7 空闲卡，技术批每次一张，正式批 1 至 8 张，预计 1–10 卡时，按共享规则每次登记复核，cjob 执行。首批 Janus 单矩阵实改通过后再启用 Show-o2。按新盘规则归档。参考 [调度记录](../dispatch/T867.md)。

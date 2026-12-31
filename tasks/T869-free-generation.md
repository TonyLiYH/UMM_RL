---
id: T869
title: Test free generation after reversible task subspace interventions
parent: T000
status: awaiting_review
priority: P0
owner: umm-pt-coordinator
reviewer: user
branch: agent/T869-free-generation
depends_on: []
blocks: []
allowed_paths: ["tasks/T869-free-generation.md", "tasks/README.md", "tasks/contracts/T869.acceptance.yaml", "src/comppareto/functional/", "tests/free_generation/", "reports/T869/", "configs/condition/", "runs/ummfd-1231-d80/", "scripts/t869/", "dispatch/T869.md", "CHANGELOG.md"]
source_revision: "4d4f5f67fc610f3b5b53a27bc9fb7d5b80357b34"
created_at: 2026-12-31
updated_at: 2026-12-31
---

# T869　固定原方向后的自由生成

研究负责人和整合人 umm-pt-coordinator。依据 Tencent-AIGC b7de73f65aa1b34b26d0c0b0000eb41dabb921aa 的 projects/umm-pt/directions/parameter-ownership/plans/2026-12-16-functional-division/FREE-GENERATION.md。仅复用 T867 执行版 33750ca 的 Janus 方向和剂量。执行前落实[首份报告](../reports/T869/first-report.md)。独立开发诊断，禁用封存材料、训练与权重持久化。用户审阅。使用 H20-Hunyuan 物理卡 0–7 中现场空闲卡，一卡小试，正式 1–4 卡。按共享规则分批登记并运行 cjob。见[派发记录](../dispatch/T869.md)。

## 开发验证完成

执行 ea3fcef，结果 b0e38c4。见[损伤与保持](../reports/T869/result-summary.md)、[匿名核查](../reports/T869/blind-result.md)和[执行清单](../runs/ummfd-1231-d80/manifest.json)。五个作业及两端权重与重放检查通过，核实 80 个文件，899 卡秒。基线颜色读数饱和，置零这张矩阵后仍保住 48/48 个图像目标颜色，但匿名子集的形状明显受损。两折弱化均未达到双向选择性判据。仅为开发集，不推断开放生成质量。

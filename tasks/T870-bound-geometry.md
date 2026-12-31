---
id: T870
title: Test bound visual facts with frozen direction edits on four new seeds
parent: T000
status: awaiting_review
priority: P0
owner: umm-pt-coordinator
reviewer: user
branch: agent/T870-bound-geometry
depends_on: []
blocks: []
allowed_paths: ["tasks/T870-bound-geometry.md", "tasks/README.md", "tasks/contracts/T870.acceptance.yaml", "src/comppareto/functional/", "tests/free_generation/", "reports/T870/", "configs/condition/", "runs/ummfd-1231-d81/", "scripts/t870/", "dispatch/T870.md", "CHANGELOG.md"]
source_revision: "4d4f5f67fc610f3b5b53a27bc9fb7d5b80357b34"
created_at: 2026-12-31
updated_at: 2026-12-31
---

# T870　联合几何属性的保持

依据 Tencent-AIGC fe985ad46d3829f2e81c908b7c8ed7b283a2449e 的 projects/umm-pt/directions/parameter-ownership/plans/2026-12-16-functional-division/BOUND-GEOMETRY.md。T869 的原始损失结果仍以 b0e38c4 为准。复用 ea3fcef 的 Janus 生成与 T867 执行版 33750ca 的候选。开发诊断，禁用训练与独立确认集。新种子技术检查用 H20-Hunyuan 空卡一张，正式验证按共享规则登记复核，限该容器 0–7 空闲卡，一至四卡，预计合计 0.2–1.5 卡时。每次单进程单卡。用户审核。[执行协议](../reports/T870/first-report.md) · [调度](../dispatch/T870.md)

## 开发验证完成

执行 ef7557b，证据 46058fe。[逐项损伤](../reports/T870/result-summary.md) · [目视对照](../reports/T870/agreement.md) · [语言误差](../reports/T870/language-check.md) · [运行清单](../runs/ummfd-1231-d81/manifest.json)。5 个作业退出 0，核对 80 个文件，重放和权重还原通过，1348 卡秒，约 0.374 H20 卡时。使用 4 个新种子、原来的 12 个提示。整张矩阵置零后，颜色命中仍为 94/96，组合命中从 73 降到 38。图像侧两折通过均值筛选，但相对文本方向的区间都跨零。文本侧未通过，未得到双向分离。严格阈值下第一折反向。文本相邻词规则有一次误判，见复核。没有训练与独立确认。

---
id: T871
title: Predict fixed-history damage and locate its stages in both output modalities
parent: T000
status: awaiting_review
priority: P0
owner: umm-pt-coordinator
reviewer: user
branch: agent/T871-bcd-stages
depends_on: []
blocks: []
allowed_paths: ["tasks/T871-bcd-stages.md", "tasks/README.md", "tasks/contracts/T871.acceptance.yaml", "src/comppareto/functional/", "tests/bcd_stages/", "reports/T871/", "configs/condition/", "runs/ummfd-1231-d82/", "scripts/t871/", "dispatch/T871.md", "CHANGELOG.md"]
source_revision: "4d4f5f67fc610f3b5b53a27bc9fb7d5b80357b34"
created_at: 2026-12-31
updated_at: 2026-12-31
---

# T871　两类生成任务的损伤预测与阶段干预

按用户已同意的 Tencent-AIGC 8292a84a9d8052a7f13f1b3e52731786aff0047c 的 projects/umm-pt/directions/parameter-ownership/plans/2026-12-16-functional-division/GENERATION-DIAGNOSTICS.md 执行。只做开发诊断。复用 ea3fcef 的 Janus 适配器。禁用独立确认材料与训练。H20-Hunyuan 0–7 空卡，拟合校准 1 卡，开发验证 1–4 卡，每个作业独占一张空闲卡。预计 0.1–1.5 卡时。[执行协议](../reports/T871/first-report.md) · [调度](../dispatch/T871.md)

## 开发验证结束，待审核

执行版本 3c6739e，证据 bfcc092。[实验结果](../reports/T871/result-summary.md) · [配对表](../reports/T871/paired-tables.md) · [复现](../runs/ummfd-1231-d82/notes.md) · [运行清单](../runs/ummfd-1231-d82/manifest.json)。5 项 Hunyuan 0 号卡作业退出 0，461 卡秒，33 个文件已核对。原矩阵摘要一致。全位置替换和真实改动的输出分数一致。注意力图像侧通过等权重损伤比较，按层输出配平后区间跨零。两处均未通过双向判据。文本前馈差异集中于首步。预设联合增益仅出现在注意力文本，未超过直接使用 B 的点估计。无训练、无独立确认。第一次提交检查在运行状态下完成，310 项测试通过，状态要求待审核。

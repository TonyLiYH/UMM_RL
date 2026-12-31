# Changelog

## 2026-12-31

- T871 增加固定历史下的激活、谱响应与梯度对照。按候选族留出，核对可逆权重干预和分阶段损伤。

## 2026-08-28

- Added a six-paper core reading TODO covering unified-model transfer, task-specific parameters, multi-objective bilevel learning, inexact hypergradients, nonconvex Hessian-free MOBL, and Show-o2.

## 2026-08-27

- Added a research-state handoff for subsequent local and remote agents.
- Recorded the data-aware finite-response robust Pareto certificate as an open theory target.
- Corrected the loss-scale-invariance proof so attainable-gain scaling follows from its definition under a fixed trust set.
- Added verified mathematical prior work and the exact-oracle benchmark rationale.
- Preserved the existing T110/T120/T130/T210 execution authorization and all downstream Gates.

This file records factual repository and experiment history. Research interpretation belongs in `PROGRESS.md`; individual task status belongs in `tasks/`.

## 2026-08-26

- Initialized the UMM_RL local-planner / remote-GPU-executor collaboration design.
- Added the authoritative task tree, task-state contract, result-report structure, and worklog structure.
- Added JSON Schemas and Python validation for task graphs and formal run provenance.
- Added a combined repository-state CLI, pull-request contract, and GitHub Actions validation workflow.
- Verified 24 task nodes, one committed legacy T1a manifest, and 27 local tests.
- Narrowed CI whitespace enforcement to real line-end/tab issues; harmless extra blank lines at end of file no longer fail a push.
- Preserved the existing CompPareto theory, T1a implementation, tests, and review evidence.

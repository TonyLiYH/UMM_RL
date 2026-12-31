# T871　复核说明

实验基线取 UMM_RL 4d4f5f6。主协议 cd3df65，GPU 执行 3c6739e，主统计 679bf47，补充分析问题 3e521fb，补充实现 a3111cc。Hub 方案为 8292a84。拟合结束后锁定四个文件的清单摘要 7623a78823e3f52ae4aecef3333db1e2d767a29ea7026e2a66cf13a07dd0383e。复用适配器，同层重新找方向。模型由原生 BF16 载入，并逐参数核对。层、最终归一化和两个输出头用 FP32，图像编解码与初始嵌入保留原精度。全程离线、固定历史、关闭缓存，不含采样。

## 材料与原始记录

原分片在开发机 /group/40275/yihangli/datasets/janus-pro-r1/，版本和 SHA-256 见[配置](../../configs/condition/mechanism.json)。[材料程序](../../scripts/t871/materials.py)读取该配置的 JSON 字符串和新输出目录两项参数，按选择表导出中心裁剪的图及索引。此次材料索引位于 /group/40275/yihangli/experiments/umm-pt/runs/ummfd-1231-d82/materials/index.json，摘要写入配置，不向代码仓库导出原图或提示清单。[批次与启动记录](../../dispatch/T871.md)和[日志及文件摘要](manifest.json)提供可回查路径。清单内 artifact_id 相对于本运行目录的 artifacts/raw。日志和临时文件保留在原位置。重跑应新建运行目录，使用合规的共享卡登记流程。

## 在本地重新计算

将验收文件按清单恢复到 Git 忽略的 artifacts/raw。运行清单的 attempts、pending、artifacts、gpu_slot_seconds 四个字段构成 artifacts/ledger.json。以下从仓库根目录运行。无需在本机载入模型。

```bash
export PYTHONPATH=src
.venv/bin/python scripts/t871/summary.py
.venv/bin/python scripts/t871/audit.py
.venv/bin/python scripts/t871/tables.py
.venv/bin/python scripts/t871/decomposition.py
.venv/bin/python scripts/t871/manifest.py runs/ummfd-1231-d82/artifacts/ledger.json
.venv/bin/python -m pytest -q tests/bcd_stages
```

主结果 JSON 中 o、down 分别为注意力输出、前馈下投影，U、G 分别为生成文本、生成图像。fit 为拟合数据的统计，actual 为校准及验证损失与词元变化，stage 为分阶段结果，ranked 为损伤预测，contrast 为成对比较。三元数组依次给出估计值、场景重抽 2.5 和 97.5 百分位。输入能量和损失均取场景等权。actual 的 lost 在原命中为零时按零计，读数以 audit 中的原命中总数和变化个数为准。补充检查同时给出零命中的场景数。图像分支读数中 0 是条件分支，1 是空条件分支。数值重算和程序验收不等于研究结论通过。

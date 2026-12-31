# T869 执行说明

H20-Hunyuan 现场复核及指定卡严格检查。原始输出和 cjob 归档见任务清单。容器只读复用 /dockerdata/ummfd1227 下的原始库和 Janus-Pro-1B。核对 T867 方向锁和实际改动量。保存生成词元、图像码和 RGB，按预设算法离线统计。新盘目录 /group/40275/yihangli/experiments/umm-pt/runs/ummfd-1231-d80。

执行协议由 Hub b7de73f 和 UMM_RL f1e7ecd 冻结，执行版 ea3fcef。该版是在独立工作树上从项目 origin/main 4d4f5f6 建立。启用前确认 Hunyuan 与开发机在新盘均可写且相互可读。使用容器本地原生适配器和离线模型，记录实际 Torch 与模型版本。GPU 容器原生运行时为 Python 3.10.12，本地汇总为 Python 3.13，未更改共享环境。

复算时按 manifest.json 的 artifact_id 将只读原始文件放入 artifacts/raw，保留各自路径。将开发机上运行 scripts/t869/receipts.py 的输出放入 artifacts/ledger.json。在仓库根目录设置 PYTHONPATH=src，依次用项目 Python 执行 scripts/t869/summary.py、report.py、blind.py reveal 和 manifest.py runs/ummfd-1231-d80/artifacts/ledger.json。盲查用 blind.py panels 按固定乱序输出无组名的 4 × 4 格子。判断写到 reports/T869/blind-labels.json 后再解盲。核查是本次研究助手的一次目视判断，无外部评委。色彩边界采用 HSV 明度 0.26、饱和度 0.28 和配置中四段色相范围。主面积阈值为全画幅 2%。多报限四种预设颜色。

附加轨迹分析运行 scripts/t869/trajectories.py。它在冻结实验后加入，比较同一随机数下的首次分歧。处于第一次分歧之前的输出历史相同。第一次分歧后会出现自回归放大，因此不按整段变化大小判断能力。

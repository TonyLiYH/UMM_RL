# T870 复现

H20-Hunyuan 资产与 T869 保持相同，用 T867 拟合方向和剂量。容器原生 Python 3.10.12，本机 3.13。执行目录 /group/40275/yihangli/experiments/umm-pt/runs/ummfd-1231-d81。归档中保存原始生成词元、图像码和 RGB，只在本地拉取到 Git 忽略的 artifacts/raw。脚本使用 PYTHONPATH=src。主报告以逐场景口径和新种子为准。盲查为研究助手单次目视检查。

协议 928cdfe，执行 ef7557b，几何计算 8d7d84f。按运行清单的 artifact_id 还原原始文件。以仓库根为工作目录，用 PYTHONPATH=src 和项目 Python 依次运行 scripts/t870/ 中的脚本。blind.py panels 用 FFmpeg 导出匿名拼图。先检查并另存盲判，再执行 blind.py reveal 解盲。revisit.py 的参数是 T869 的 runs/ummfd-1231-d80 绝对路径和 --replay，检查旧清单和逐条文本。新数据依次运行 summary.py、report.py、trajectory_check.py 和 blind_agreement.py。开发机只读运行 receipts.py，把输出作为 manifest.py 的第一个参数。原始证据与新旧种子分开保存。

额外的 verify_runs.py 接受 T867 的 runs/ummfd-1231-d78/artifacts/raw 和 T869 的 reports/T869 路径，复核四个分片的投影来源、剂量和先前目视子集。对新旧数据运行该脚本时，应使用各自分支记录的原始回执，不依赖其他方向代码。

text_review.py 按两种形状与颜色是否出现，导出 288 条文本的规范化句式与未通过样例。作为读数偏差分析，不能用新增语义解释覆盖先前读数。固定阈值和盲测方案以 first-report.md 为准。

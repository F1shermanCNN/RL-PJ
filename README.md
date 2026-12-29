# 终局奖励下的时间信用分配 ｜ 项目交接

双击 **00_从这里开始.html**。可以离线查看九个实验的研究结论，直接打开报告、源码、图表和数据。收到 ZIP 时先完整解压。仅需复用图片时，直接进入 02_图表。

| 位置 | 内容 |
|---|---|
| 01_报告与LaTeX | 8 页报告 template_Article.pdf、同名 TeX 主文件、7 个章节文件、5 张矢量图、plot.py |
| 02_图表/报告插图 | 正文图 01–05，PDF 用于排版，2400 像素 PNG 用于幻灯片 |
| 02_图表/报告表格 | 表 01–09 从 TeX 逐表导出，UTF-8 BOM CSV，可直接用 Excel 打开 |
| 02_图表/补充图 | 分阶段原始分析图、早期 11 页交接幻灯片与部分页面，编号独立于本次报告 |
| 03_Project | 原始实验源码、构建脚本、环境定义、测试、逐种子结果、汇总及训练轨迹 |
| 04_复现与清单 | 九项实验索引、文件清单、复现说明、独立副本脚本和校验脚本 |

## 如何定位实验

- 实验 1 使用 bcgw/compare.py 和 results_bcgw/compare。结构分支与随机分支在这一轮匹配预期触发率。
- 实验 2–3 共用 bcgw/mk_run.py 和 bcgw/mk.cpp。报告数字取自 results_bcgw/mk/extended，包含频率补测。standard 和 quick 是较早运行。
- 实验 4 使用 plain_pg/standard，主学习率 0.3。sensitivity 是学习率补测。vineppo 下只有一份历史校验表，供原脚本断言与对照读取。该实验使用普通策略梯度。
- 实验 5–9 共用 decision_aware，引用 results/standard，主学习率 1.2。STANDARD.md 为正式说明，README.md 和 results/quick5 是早期试跑。report_full.py 对应正式结果，report.py 对应 Quick。
- vine/grid.py、vine_v2/core.py、vine_v2/run.py 及 bcgw/world.py、bcgw/run.py 提供共享环境、采样和读写函数。保留目录关系，以便模块相互导入。

## 读数约定

第 7 项只在终局岔路接管一次，特殊图的成功率由 72.13% 提高到 75.47%。第 9 项独立训练 12 万步，GAE 为 78.14%，DA 为 77.85%。两组实验对应不同问题。正文表格保留印刷精度，精确数值请查原始 CSV。

本交接包按报告涉及的模块及其直接依赖筛选。未带入虚拟环境、编译产物和其他研究分支。完整归档可直接阅读，重跑前请查阅 04_复现与清单/复现说明.md。

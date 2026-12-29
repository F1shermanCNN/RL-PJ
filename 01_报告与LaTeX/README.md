# 终局奖励下的时间信用分配

打开 template_Article.pdf 阅读。正文按章节保存在 sections，图表在 figures。报告已附全部矢量图，无须训练或重绘即可编译。

在本目录运行两次 `xelatex template_Article.tex` 更新正文、目录和交叉引用。原环境为 TeX Live 2026，中文优先使用 Windows 宋体和黑体。

如需根据原实验重绘图表，在本目录运行 `python plot.py "E:\课件\大四上\强化学习\PJ\Vine-Sampling-RL"`，使用项目虚拟环境以及 Windows 微软雅黑字体。地图来自 bcgw/world.py，模拟分配图转录自 MK_BALANCE.md，其余图从 decision_aware/results/standard/analysis 读取。正文表格为本轮报告的固定数据，改变实验后需另行更新。
第 3 版共 15 页。图 1–5 使用 plot.py。图 6–9 在报告目录执行 python new_figures.py ../03_Project，依次读取 stage_vine、budget_scan 两轮正式统计。只编译报告无需这些源码和数据。

第 10 节研究流程图源码为 sections/Summary.tex，使用 TikZ。03_Vine_Sampling_cm.md 为可复制的组内材料，均在 01_Report 中。

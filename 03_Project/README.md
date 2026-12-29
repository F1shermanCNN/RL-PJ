# Vine Sampling · GridWorld

本项目比较固定分支、两阶段分支和两种回退。核心问题是先花预算估计 K 后，剩余样本能否更准确地估计梯度，并改善实际训练。只用了表格 Softmax 策略，CPU 即可。当前随附 quick 冒烟测试，尚未运行 standard 和 full。

## 在 VS Code 打开

在 PowerShell 中进入项目目录。已部署的 .venv 使用 Python 3.14，VS Code 中用 Python: Select Interpreter 及 Notebook 右上角的内核选择器指向同一解释器。

```powershell
Set-Location -LiteralPath 'E:\课件\大四上\强化学习\PJ\Vine-Sampling-RL'
code .
$py = '.\.venv\Scripts\python.exe'
& $py -m unittest discover -s tests -v
& $py run_experiments.py --config quick
```

若使用复制到其他电脑的源码，先用下列命令重建环境。原目录已建好，无需重做。

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
```

打开 [交互演示](demo/index.html) 可离线查看。点击格子更换分支点，点击轨迹按钮轮换 V 和 K 图层。选预算 64 可看到预算回退，128 时试采恰好占 25%。左边固定 K=4，右边可关闭双回退。S 表示所选分支点。播放只画每阶段前六条路径，成本统计全部轨迹。演示采用固定偏向右下的策略，剩余 10 步，偏移率 0.1。它是可复现的采样示范，不代表训练后的策略。GIF 可通过页面下载，或直接用 demo/vine_zh.gif、demo/vine_en.gif。

- [快速测试解读](QUICK.md) 包含当前小样本结果和限制。
- [实验原理与后续接口](METHODS.md) 说明统计量、策略更新和 VinePPO 衔接。
- [分析笔记本](analysis.ipynb) 读取现成的汇总 CSV 和英文图片。修改 mode 选择结果目录，先确保对应配置已生成图表。

## 运行选择

|配置|局部估计独立重复|训练种子 × 地图 × 方法|每次训练交互目标|本机粗估，含一套图|
|---|---:|---:|---:|---|
|quick|32|1 × 1 × 8|32,000|约 5–15 秒|
|standard|200|3 × 2 × 8|250,000|约 25–60 秒|
|full|1,000|5 × 5 × 8|1,000,000|约 5–10 分钟|

估算来自小规模调用与训练更新测速，未用正式运行时间校准。CPU 负载、动作分配、早停和绘图字体缓存都会影响耗时。benchmark.py 仅使用 64 次重复的微基准和现有 quick 数据外推，不会启动正式任务。

```powershell
# 查看计划和重新估时，不训练
& $py run_experiments.py --config full --plan
& $py benchmark.py

# 需要正式实验时再选用
& $py run_experiments.py --config standard
& $py run_experiments.py --config full --experiment adaptive
& $py run_experiments.py --config full

# 仅重绘中文图，或由源数据再生成双语演示（Windows 微软雅黑）
& $py run_experiments.py --config full --plot-only --lang zh
& $py demo.py
```

默认英文。用 --lang zh 切换中文，--no-plot 只运算。核心结果按配置分目录。每个参数组合或单次种子训练完成后原子保存 CSV。按 Ctrl+C 后重新执行原命令，会跳过完成项，重做未完成的那一个任务；不恢复单次训练内部的优化器状态。等该组汇总 CSV 写出后再单独重绘。请勿同时向相同结果目录运行多个进程。

修改配置或算法后用新标签避免复用旧数据，例如 `& $py run_experiments.py --config quick --tag _v2`。配置内容会校验，代码版本不会自动校验。要重跑原样 quick 也使用新标签。

## 六组实验与数据位置

|--experiment|改变什么|重点查看|
|---|---|---|
|variance|M、K；full 加状态与噪声|理论方差与经验方差散点、热力图|
|optimal|计费比例、预算、固定 K|预算 128 的 MSE 曲线和各预算 Oracle K|
|adaptive|固定、自适应、回退、Oracle|各预算的 MSE、标准误、回退比例|
|ablation|预采样规模、回退阈值及开关|预采样资源消耗、回退率与误差|
|training|完整独立训练|累计环境步数、运行时间、策略更新次数与成功率|
|generalization|开放图、迷宫、局部高噪声、留出图和大图，另测步长和偏移|固定策略局部梯度估计的跨场景变化|

结果在 results/配置名/。raw 内存放各配置的小表及训练最终策略 NPZ，外层同名 CSV 汇总。figures/en 和 figures/zh 中提供 PNG 与矢量 PDF。summary.csv 每种方法每个训练种子一行，先按 name 和 method 分组，再比较种子均值及波动。训练图用线性插值对齐检查点，阴影是种子间标准差。quick 只有一个种子，没有跨种子置信度。

### 主要字段

- 局部估计表中的 B、c 是模拟上限与每组准备成本。cost 是实际消耗模拟单位，env_steps、pilot_steps 是每次估计平均真实转移数。剩余不足一组时保留，不虚报为已消耗。pilot_ratio 用总预算作分母。
- bias 是经验均值偏差的范数，variance 是以 N 为分母的总方差，mse 等于二者的平方偏差加方差。se 是单次平方误差均值的标准误。cosine 排除零向量，覆盖率见 cosine_coverage。theory 是按真实 U、W 和每次实际 M、K 计算后平均的条件方差。
- 训练表中 success 是动态规划精确成功率，mc 是另用 100 局评估的成功率。训练计时不含评估、磁盘与绘图。完整批次会略超预算，actual_steps 和 last_success 保留实值，aligned_success 按目标步数插值。steps_to_80 只统计目标预算内首次达到 80% 的检查点，未达到留空。比较达标时间时也要报告未达标比例。
- 训练中的 K 热力图按同一位置不同剩余时间的实际分支次数汇总。价值和策略图以最大剩余时间切片，# 为墙，G 为目标，短横线为无观测。图中只展示 both 的种子 0，其他策略可以从 NPZ 的 pi、counts、ksum 读取。

## 参数修改与复现实验

configs/*.json 管理预算、局部重复数、训练地图、种子、方向偏好和学习率。vine/experiments.py 的 jobs 控制扫描范围，vine/grid.py 定义地图。不要用 holdout 选择阈值。推荐先检查真实交互数与更新次数，再看局部 MSE，最后判断自适应是否值得。一次结果只可说明被测策略、地图和预算下的表现。

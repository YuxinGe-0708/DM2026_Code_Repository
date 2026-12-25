# 数据挖掘导论 2026 · 任务三与任务四

## 运行方法

解压到单独文件夹。将课程原始 weather.csv 和 thyroid.zip 放到本目录的 data 文件夹、脚本所在目录或上一级目录（三者按此顺序查找）。保留 thyroid.zip 中的 thyroid/train-set.csv 和 thyroid/test-set.csv，无需解压。代码包不含原始数据。

在解压目录打开 PowerShell。实测 Python 3.13.12，建议使用独立环境。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_experiments.py
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe generate_figures.py
```

已安装依赖时可直接用 python 运行后三个脚本。仅查看结果可直接打开 results_v2。重新运行会更新同名输出。提交至小组仓库时将本目录和任务一、二代码分别保存，避免覆盖同名脚本。

## 文件与结果

- features.py 处理十分钟时间轴、12×21 窗口、时序划分，以及 Thyroid 正常集拆分与标准化。
- run_experiments.py 运行六组预测对照、两种异常检测器、五个分位与 20 轮重复实验。主种子为 42。
- evaluate.py 按原始样本核对时间和标签，独立复算测试指标和分位扫描，按重复实验的混淆计数复核 F1。重新生成全部重复实验需运行 run_experiments.py。
- generate_figures.py 读取两份 CSV 和 JSON，将 8 张矢量图写入 results_v2/figures。无需图形界面或原始数据。重新生成后将图复制到 Overleaf 工程的 figures 目录。
- results_v2/metrics_v2.json 保存环境、划分、误差、校准分数、分位扫描、稳定性与训练集统计。
- results_v2/task3_predictions.csv 按目标时刻排列。actual 是真值，Persistence 是上一实测值。Ridge、Direct、Delta 分别为全特征岭回归、直接预测树、增量树。后缀 CO2 表示仅用浓度历史的消融对照。单位均为 ppm。
- results_v2/task4_predictions.csv 与原测试集逐行对齐。label 是真值，KNN 和 IForest 的 score 越大越异常，pred 为严格超过正常校准集第 95 百分位时取 1 的判断。

## 复核重点

任务三按目标时刻切分 20,842 / 5,211。每步使用当时已经获得的真实历史，填补时间索引后排除缺测窗口。Delta 的 MAE 为 1.7730，RMSE 为 3.2411。按真实变化幅度分组只用于误差分析。

任务四固定使用 1,471 条正常记录拟合、368 条正常记录校准。测试标签仅参与评价。主实验两种方法均检出 89/94，KNN 和孤立森林分别误报 120 和 111。重复实验仅改变训练集拆分和森林随机种子，始终沿用同一测试集。

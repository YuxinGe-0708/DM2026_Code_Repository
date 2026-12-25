# 数据挖掘导论 2026 课程大作业代码仓库

本仓库整合《数据挖掘导论 2026》小组大作业的全部实验代码、预处理与建模脚本、真实实验结果汇总及科研向量图生成脚本，覆盖全部四项必做任务与拓展任务二（企业财务问答 Agent 系统），严格遵循零测试集标签泄漏原则。

## 目录结构

```text
DM2026_Course_Project/
├── README.md                 # 仓库总览与各任务复现指南
├── requirements.txt          # 统一 Python 环境依赖
├── .gitignore                # Git 忽略规则
├── task1_task2_vision/       # 任务一（图像聚类）与任务二（图像异常检测）
│   ├── README.md             # 任务一、二详细说明
│   ├── requirements.txt      # 任务一、二锁定依赖版本
│   ├── features.py           # DINOv2 ViT-S/14 (ONNX) 全局/局部特征提取
│   ├── run_experiments.py    # 主实验、消融实验与 5 折 OOF 阈值校准
│   ├── generate_figures.py   # 8 幅单栏科研向量图生成脚本
│   ├── evaluate.py           # 初版基线对照脚本
│   └── results_v2/           # 固化实验指标 JSON、预测 CSV 与 8 幅 PDF 图
├── task3_task4_tabular/      # 任务三（气象时序预测）与任务四（无监督疾病判断）
│   ├── README.md             # 任务三、四详细说明
│   ├── requirements.txt      # 任务三、四锁定依赖版本
│   ├── features.py           # 10 分钟滑窗特征工程与 Thyroid 无泄漏划分标准化
│   ├── run_experiments.py    # 增量树/岭回归与孤立森林/KNN 实验及 20 轮稳定性复现
│   ├── evaluate.py           # 独立指标与分位扫描核验脚本
│   ├── generate_figures.py   # 8 幅单栏科研向量图生成脚本
│   └── results_v2/           # 固化实验指标 JSON、预测 CSV 与 8 幅 PDF 图
└── ext2_financeqa/           # 拓展任务二（FinanceQA 企业财务问答 Agent）
    ├── README.md             # 原始数据与文件用途说明
    ├── 运行与核验.md          # 完整离线复核、Agent 重跑与独立评分手册
    ├── agent_workspace/      # 受控 Agent 循环、五白名单工具、FTS5 索引与只读经验提示
    ├── analysis/             # statistics.json、retrieval.json、questions.csv 等统计汇总
    ├── evaluation_only/      # 独立评测脚本与标准测试集参考答案
    ├── evaluation_outputs/   # 三批运行预测与 Qwen3-4B-Q4_K_M 独立评分结果
    ├── generate_figures.py   # 3 幅单栏科研向量图生成脚本（基于 analysis/ 真实数据）
    ├── score.py / prepare_judge.py / verify.py / summarize.py / diagnose.py / view_logs.py
    └── 证据浏览器.html        # 离线可交互单题推理路径与工具调用证据浏览器
```

## 核心实验结果汇总

| 任务 | 核心方法 | 关键测试集指标 |
| :--- | :--- | :--- |
| 任务一：图像无监督聚类 | 冻结 DINOv2 + 双阶段 L2 归一化 + PCA-64 | ARI = 1.000, NMI = 1.000, ACC = 1.000; Sil = 0.765, DB = 0.413; 30/30 次单次初始化全局最优 |
| 任务二：工业图像异常检测 | 有监督：5 折 OOF 校准线性 SVM<br>无监督：残差 3x3 聚合 + 2,048 核心集 PatchCore | 有监督：宏平均 AUC / AP / F1 = 1.000（0 FP / 0 FN）<br>无监督：宏平均 AUC = 0.988, AP = 0.979, F1 = 0.933 |
| 任务三：气象时间序列预测 | 全特征梯度提升增量树（预测 10 分钟变化量） | MAE = 1.773 ppm（-5.43%）, RMSE = 3.241 ppm, R² = 0.9795; 快变时段 MAE 降低 12.78% |
| 任务四：无监督疾病判断 | 正常样本拟合/校准划分 + 95 分位阈值（IForest / KNN） | 召回率均 94.68%; IForest AUC = 0.9810, F1 = 0.6054; KNN AUC = 0.9779, AP = 0.8068 |
| 拓展任务二：财务问答 Agent | 受控循环 + 五白名单工具 + Porter FTS5 重排 + 只读经验 | 留出公司测试支持率 19/19（100.00%: Palantir 10/10, Abbott 9/9） |

## 环境配置

建议使用 Python 3.11+（`ext2_financeqa` 核心逻辑仅依赖 Python 标准库，需 SQLite 支持 FTS5）：

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 各任务复现步骤

### 1. 任务一与任务二（`task1_task2_vision/`）

代码包不含原始图像数据集。准备包含 `Cluster.zip` 与 `Image_Anomaly_Detection.zip` 的课程数据目录（或外层压缩包），按顺序执行特征提取、主实验与绘图（详见 `task1_task2_vision/README.md`）：

```bash
cd task1_task2_vision
python features.py --data <数据目录或课程数据压缩包路径> --work work
python run_experiments.py
python generate_figures.py
```

- 仅查看固化结果：直接打开 `task1_task2_vision/results_v2/`（含 `metrics_v2.json`、逐图预测 CSV 与 8 张 PDF 图）。

### 2. 任务三与任务四（`task3_task4_tabular/`）

代码包不含原始表格数据。将课程原始 `weather.csv` 与 `thyroid.zip`（**保持压缩包格式，无需解压**）放入 `task3_task4_tabular/data/`（或放入 `task3_task4_tabular/` 目录本身），按顺序运行实验、独立核验与绘图（详见 `task3_task4_tabular/README.md`）：

```bash
cd task3_task4_tabular
python run_experiments.py
python evaluate.py
python generate_figures.py
```

- 仅重新绘图：直接运行 `python generate_figures.py`（读取 `results_v2/` 中已有 CSV 与 JSON，无需原始数据）。

### 3. 拓展任务二（`ext2_financeqa/`）

已包含完整数据库、10-K 年报、三批运行日志与独立评测结果（详细步骤见 `ext2_financeqa/运行与核验.md`）。

**（1）离线单元测试、日志回放核验与报告图表重绘（无需联网或模型密钥）：**

```bash
cd ext2_financeqa
python -B -m unittest discover -s agent_workspace -p "test_*.py" -v
python -B verify.py train_base train_enhanced test_enhanced
python -B generate_figures.py
```

- 直接双击打开 `ext2_financeqa/证据浏览器.html` 可离线浏览全部 93 条题目的推理路径、工具调用参数与证据原文。

**（2）重跑 Agent 预测与本地独立评测（可选，需已登录 Codex CLI 及本地评测模型）：**

```bash
cd ext2_financeqa/agent_workspace
python run.py train --variant base --name repeat_base
python run.py train --variant enhanced --name repeat_enhanced
python run.py freeze --variant enhanced --lock repeat.json
python run.py test --variant enhanced --lock repeat.json --name repeat_test

cd ..
python prepare_judge.py
python score.py --server local_judge/bin/llama-server.exe --weights local_judge/Qwen3-4B-Q4_K_M.gguf --prefix rerun_ train_base train_enhanced test_enhanced
```

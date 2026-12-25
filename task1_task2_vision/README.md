# 任务一（图像无监督聚类）与任务二（工业图像异常检测）实验代码与结果

本目录包含任务一与任务二的完整特征提取、主实验与消融评测脚本、科研绘图脚本及固化实测结果。

## 目录结构

- `features.py`：原始数据读取与冻结 DINOv2 (ViT-S/14, ONNX) 特征提取脚本，生成 `work/cluster.npz`、`work/anomaly.npz` 并复制 `Cluster.zip`、`Image_Anomaly_Detection.zip` 至 `work/`。
- `run_experiments.py`：完整实验与消融评测脚本（固定随机种子 `2026`，严格零测试集标签泄漏），将指标、预测 CSV 与绘图缓存 `plot_cache.npz` 写入 `results_v2/`。
  - **任务一**：双阶段球面归一化 + PCA 降维（`d=64/16`）、四大聚类算法家族（K-means++、Ward、Spectral、GMM）、无监督簇数扫描（`K=2..10`）、PCA 维度消融、30 组随机种子单次初始化稳定性测试，以及 PCA 白化反向消融。
  - **任务二**：训练集分层 5 折交叉验证寻优 `C` 与折外（OOF）最大间隔 `F1` 阈值校准（宏平均 `F1=1.000`，零误报零漏检）、全局-局部晚期分数融合，以及纯正常无监督 PatchCore 三级消融（残差 `3x3` 邻域聚合 + 贪心 `k`-中心核心集 2,048 原型 + 密度重加权与 LOIO 校准）。
- `generate_figures.py`：基于 `results_v2/metrics_v2.json`、`results_v2/plot_cache.npz` 及 `work/Image_Anomaly_Detection.zip` 生成 8 张单栏矢量 PDF 科研图（`results_v2/figures/fig1-pipeline.pdf` 至 `fig8-task2-ablation.pdf`）。
- `evaluate.py`：保留的初版基线评测脚本供对照。
- `results_v2/`：固化实验指标（`metrics_v2.json`）、逐图预测结果（`task1_predictions.csv`、`task2_predictions.csv`）及 8 张矢量科研图（`figures/fig1..fig8.pdf`）。

## 复现方式

将课程原始数据压缩包（含 `Cluster.zip` 与 `Image_Anomaly_Detection.zip` 的外层压缩包或目录）路径传给 `--data` 后按顺序执行：

```bash
pip install -r requirements.txt
python features.py --data <数据目录或课程数据压缩包路径> --work work
python run_experiments.py
python generate_figures.py
```

> 说明：仅查看已有实验结果与图表可直接打开 `results_v2/`；`generate_figures.py` 依赖 `run_experiments.py` 生成的 `results_v2/plot_cache.npz` 与 `work/Image_Anomaly_Detection.zip`。

# 第四章 4 选 2 场景（C 自定义评估偏好 + D 黑盒白化与归因）

两个脚本都沿用第三章的同一套数据划分（训练 18,000 / 验证 4,500，随机种子 42）与同一组
调优后超参数，可直接复现报告第四章的全部数字与图 6~图 8。

## 运行

```powershell
python -m pip install -r requirements.txt
python run_scenario_c.py
python run_scenario_d.py
```

目录约定与第三章相同：本文件夹位于「期末项目阶段二」下，阶段一数据取
`期末项目阶段一/清洗与EDA结果/train_clean.csv`。如果目录不同，可用环境变量覆盖：

```powershell
$env:TRAIN_CLEAN = "D:\...\train_clean.csv"   # 阶段一清洗后的训练集
$env:SCENARIO_OUT = "D:\...\results"          # 输出目录（默认 本文件夹/results）
```

## run_scenario_c.py（场景 C）

- 对调优后的 LightGBM 与高斯朴素贝叶斯，在验证集上把阈值从 0.05 遍历到 0.95（步长 0.01，各 91 个点），
  逐点输出召回率、精确率、认购类 F1、宏 F1 与名单人数。
- 选阈值规则：宏 F1 最大，同分取精确率更高者。LightGBM 得 0.48，高斯朴素贝叶斯得 0.16。
- 另做「固定名单人数」对比：同一名单规模下比较两模型覆盖的真实认购客户数。
- 输出：`results/场景C_阈值遍历.csv`、`results/场景C_摘要.json`、`results/场景C_PR曲线与阈值.png`。

## run_scenario_d.py（场景 D）

- `shap.TreeExplainer` 在 4,500 条验证集上计算 62 维特征的 SHAP 值。
- 全局：按平均 |SHAP| 排序输出前 20（`results/场景D_全局重要性_top20.csv`）并画前 12（图 7）。
- 个体：从 252 个漏报中取预测概率最高（0.4996）的一个困难样本，输出其 SHAP 明细并画 Force Plot（图 8）。
- 需要 `shap`（本次用 0.54.1）；装上后如报 numba 相关错误，按 requirements.txt 的版本对齐 numpy/numba。

## 结果数字（验证集 4,500 条，认购 590 条）

| 项目 | 0.5 阈值 | 最优阈值 |
|---|---|---|
| LightGBM 宏 F1 | 71.49% | 71.60%（t=0.48） |
| LightGBM 召回 / 精确率 | 57.29% / 46.49% | 59.32% / 45.87% |
| LightGBM 名单人数 | 727 | 763 |
| 高斯朴素贝叶斯 宏 F1 | 67.95% | 68.76%（t=0.16） |

固定 645 人名单：LightGBM 覆盖 308 人（52.20%），高斯朴素贝叶斯 284 人（48.14%）。

SHAP 全局 Top3：就业变化率（0.6338）、月份=5 月（0.2764）、年龄（0.1491）。

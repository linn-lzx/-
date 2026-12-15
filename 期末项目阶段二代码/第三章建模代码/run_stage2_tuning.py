"""复跑第三章。先从当前目录的 requirements.txt 安装依赖。

本脚本复现阶段一基线，在训练集内完成两个模型的超参数搜索，
并导出验证集指标、每组参数的交叉验证记录和报告中的三张图。
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


CODE_DIR = Path(__file__).resolve().parent
STAGE2 = CODE_DIR.parent
STAGE1 = STAGE2.parent / "期末项目阶段一"
BENCHMARK = STAGE2 / "第二章建模代码" / "建模代码"
SEED = 42
CV_SPLITS = 5
STAGES = ("调优前", "调优后")
COLORS = ("#A6B3C1", "#2878B5")


def evaluate(model, features, labels):
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "准确率": float(accuracy_score(labels, predictions)),
        "宏F1": float(f1_score(labels, predictions, average="macro")),
        "yes类F1": float(f1_score(labels, predictions)),
        "yes类精确率": float(precision_score(labels, predictions, zero_division=0)),
        "yes类召回率": float(recall_score(labels, predictions)),
        "AUC": float(roc_auc_score(labels, probabilities)),
        "TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn),
    }


def parameter_values(params):
    return {name.split("__", 1)[1]: value for name, value in params.items()}


def search_records(name, search):
    scores = search.cv_results_
    records = []
    for index, params in enumerate(scores["params"]):
        records.append({
            "模型": name,
            "候选序号": index + 1,
            "排名": int(scores["rank_test_score"][index]),
            "入选": index == search.best_index_,
            "平均宏F1": float(scores["mean_test_score"][index]),
            "宏F1标准差": float(scores["std_test_score"][index]),
            **{f"第{i + 1}折宏F1": float(scores[f"split{i}_test_score"][index])
               for i in range(CV_SPLITS)},
            "参数": json.dumps(parameter_values(params), ensure_ascii=False),
        })
    return records


def draw_figures(results, records, directory):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    preferred_fonts = ["Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei"]
    plt.rcParams.update({
        "font.sans-serif": [font for font in preferred_fonts if font in available_fonts]
        + plt.rcParams["font.sans-serif"],
        "axes.unicode_minus": False,
    })

    def finish(fig, filename):
        fig.savefig(directory / filename, dpi=280, facecolor="white")
        plt.close(fig)

    def grouped_bars(metrics, filename, percent):
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.8), sharey=True)
        fig.subplots_adjust(left=0.076, right=0.987, bottom=0.124, top=0.78, wspace=0.14)
        positions = np.arange(len(metrics))
        for ax, (name, row) in zip(axes, results.items()):
            ax.set_title(name, fontsize=12, weight="bold", pad=8)
            for stage, color, offset in zip(STAGES, COLORS, [-0.23, 0.23]):
                values = [row[stage][key] for key, _ in metrics]
                labels = [f"{value:.2%}" if percent else str(value) for value in values]
                bars = ax.bar(positions + offset, values, width=0.36, color=color, label=stage)
                ax.bar_label(bars, labels=labels, padding=4, fontsize=7.8, color="#20364A")
            ax.set_xticks(positions, [label for _, label in metrics], fontsize=9)
            ax.tick_params(length=0, pad=4)
            ax.grid(axis="y", color="#E1E7ED")
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
            if percent:
                ax.set_ylim(0, 1.04)
                ax.set_yticks(np.linspace(0, 1, 5))
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            else:
                ax.set_ylim(0, 520)
                ax.set_yticks([0, 100, 200, 300, 400, 500])
        if not percent:
            axes[0].set_ylabel("客户人数")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=10)
        finish(fig, filename)

    grouped_bars(
        [("准确率", "准确率"), ("宏F1", "宏 F1"), ("AUC", "ROC-AUC"), ("yes类召回率", "认购召回率")],
        "图4_验证集指标对比.png", percent=True,
    )
    grouped_bars(
        [("TP", "识别认购（TP）"), ("FN", "漏报（FN）"), ("FP", "误报（FP）")],
        "图5_认购识别与误报.png", percent=False,
    )

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.0), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.983, bottom=0.20, top=0.76, wspace=0.17)
    for ax, (name, row) in zip(axes, results.items()):
        model_records = [record for record in records if record["模型"] == name]
        scores = np.array([record["平均宏F1"] for record in model_records])
        best = next(index for index, record in enumerate(model_records) if record["入选"])
        if row["策略"] == "RandomizedSearchCV":
            x = np.array([record["候选序号"] for record in model_records])
            ax.scatter(x, scores, s=18, color=COLORS[1], alpha=0.68, label="候选参数")
            ax.set_xlabel("候选组合序号")
        else:
            x = np.array([json.loads(record["参数"])["var_smoothing"] for record in model_records])
            ax.plot(x, scores, "o-", markersize=3.5, linewidth=1, color=COLORS[1])
            ax.set_xscale("log")
            ax.set_xlabel("var_smoothing（对数刻度）")
        ax.axhline(row["默认CV宏F1_均值"], color="#728599", linestyle="--", label="默认参数")
        ax.scatter(x[best], scores[best], s=64, color="#D46226", marker="D", zorder=5, label="入选参数")
        ax.set_title(name, fontsize=12, fontweight="bold", pad=8)
        ax.tick_params(axis="both", labelsize=9, length=0, pad=5)
        ax.grid(axis="y", color="#E1E7ED")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("五折平均宏 F1")
    axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=10)
    finish(fig, "图3_交叉验证搜索结果.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=CODE_DIR / "results",
                        help="输出目录，默认使用脚本所在目录下的 results")
    args = parser.parse_args()

    sys.path.insert(0, str(STAGE1))
    from preprocess_stage1 import stratified_split

    clean = pd.read_csv(STAGE1 / "清洗与EDA结果" / "train_clean.csv")
    target = clean.pop("subscribe")
    train_index, valid_index = stratified_split(target, valid_size=0.2, seed=SEED)
    train, valid = clean.iloc[train_index], clean.iloc[valid_index]
    train_labels = target.iloc[train_index].eq("yes").astype(int)
    valid_labels = target.iloc[valid_index].eq("yes").astype(int)
    numeric = clean.select_dtypes(include="number").columns.tolist()
    categorical = [column for column in clean if column not in numeric]

    def preprocess(scale_numeric):
        # 延用阶段一的列顺序。每个 CV 训练折分别拟合类别字典和数值尺度。
        transformer = ColumnTransformer([
            ("num", StandardScaler() if scale_numeric else "passthrough", numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ], verbose_feature_names_out=False)
        return transformer.set_output(transform="pandas")

    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=SEED)
    lightgbm = make_pipeline(
        preprocess(False), LGBMClassifier(random_state=SEED, n_jobs=1, verbose=-1)
    )
    gaussian = make_pipeline(preprocess(True), GaussianNB())
    # 多参数组合，用固定试验预算。类别权重只改变训练过程，评估沿用默认判别规则。
    lightgbm_space = {
        "n_estimators": [60, 100, 160, 240, 360],
        "learning_rate": [0.025, 0.04, 0.06, 0.10, 0.15],
        "num_leaves": [7, 15, 23, 31],
        "min_child_samples": [20, 40, 80, 120],
        "reg_lambda": [0.0, 0.3, 1.0, 3.0],
        "class_weight": [None, {0: 1, 1: 1.5}, {0: 1, 1: 2}, {0: 1, 1: 3}],
    }
    # 只调一个连续参数，在多个数量级上以固定对数步长穷举，纳入默认值 1e-9。
    gaussian_space = {"var_smoothing": np.logspace(-12, -1, 45).tolist()}
    searches = [
        ("LightGBM", lightgbm, lightgbm_space, RandomizedSearchCV(
            lightgbm, {f"lgbmclassifier__{key}": value for key, value in lightgbm_space.items()},
            n_iter=72, random_state=SEED, scoring="f1_macro", cv=cv, error_score="raise",
        )),
        ("高斯朴素贝叶斯", gaussian, gaussian_space, GridSearchCV(
            gaussian, {"gaussiannb__var_smoothing": gaussian_space["var_smoothing"]},
            scoring="f1_macro", cv=cv, error_score="raise",
        )),
    ]
    baseline = pd.read_csv(
        BENCHMARK / "建模代码" / "results" / "stage2_selection_baseline.csv"
    ).set_index("算法")
    results = {}
    records = []
    comparison = []
    for name, model, space, search in searches:
        default_cv = cross_val_score(model, train, train_labels, cv=cv, scoring="f1_macro",
                                     error_score="raise")
        model.fit(train, train_labels)
        before = evaluate(model, valid, valid_labels)
        recorded = {metric: float(baseline.at[name, metric]) for metric in before}
        for metric, score in before.items():
            if round(score, 4) != recorded[metric]:
                raise ValueError(f"{name} 的 {metric} 未复现阶段一数值：{score} vs {recorded[metric]}")
        print(f"{name} 已复现阶段一基线，正在搜索", file=sys.stderr, flush=True)
        search.fit(train, train_labels)
        after = evaluate(search.best_estimator_, valid, valid_labels)
        best_index = search.best_index_
        results[name] = {
            "策略": type(search).__name__,
            "候选数": len(search.cv_results_["params"]),
            "搜索范围": space,
            "最优参数": parameter_values(search.best_params_),
            "默认CV宏F1_均值": float(default_cv.mean()),
            "最优CV宏F1_均值": float(search.best_score_),
            "最优CV宏F1_标准差": float(search.cv_results_["std_test_score"][best_index]),
            "调优前": before,
            "调优后": after,
        }
        records.extend(search_records(name, search))
        comparison.extend({"模型": name, "阶段": stage, **metrics}
                          for stage, metrics in zip(STAGES, (before, after)))

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir.joinpath("调优摘要.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    pd.DataFrame(comparison).to_csv(output_dir / "验证集指标对比.csv", index=False,
                                    encoding="utf-8-sig", float_format="%.8f")
    pd.DataFrame(records).to_csv(output_dir / "交叉验证搜索记录.csv", index=False,
                                 encoding="utf-8-sig", float_format="%.8f")
    draw_figures(results, records, output_dir)
    print(pd.DataFrame(comparison)[["模型", "阶段", "宏F1", "yes类召回率", "FP"]].to_string(index=False))
    print(f"结果已保存到 {output_dir}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""阶段二 · 场景 C（自定义评估偏好）：阈值遍历 + PR 曲线 + 固定名单规模对比。

模型与超参数完全沿用第三章：LightGBM 随机搜索最优、高斯朴素贝叶斯网格最优。
基线（0.5 阈值）指标会打印出来与第三章核对。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 目录约定与第三章一致：脚本在「期末项目阶段二/<本章文件夹>/」下，阶段一数据在
# 「期末项目阶段一/清洗与EDA结果/train_clean.csv」。可用环境变量覆盖两个路径。
CODE_DIR = Path(__file__).resolve().parent
STAGE2 = CODE_DIR.parent
STAGE1 = Path(os.environ.get("STAGE1_DIR", STAGE2.parent / "期末项目阶段一"))
DATA = Path(os.environ.get("TRAIN_CLEAN", STAGE1 / "清洗与EDA结果" / "train_clean.csv"))
OUT = Path(os.environ.get("SCENARIO_OUT", CODE_DIR / "results"))
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False


def stratified_split(y: pd.Series, valid_size: float, seed: int):
    rng = np.random.default_rng(seed)
    train_idx, valid_idx = [], []
    for label in sorted(y.dropna().unique()):
        idx = np.flatnonzero(y.to_numpy() == label)
        rng.shuffle(idx)
        n_valid = max(1, int(round(len(idx) * valid_size)))
        valid_idx.extend(idx[:n_valid].tolist())
        train_idx.extend(idx[n_valid:].tolist())
    return np.array(sorted(train_idx)), np.array(sorted(valid_idx))


def metrics_at(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 3),
        "准确率": round(float(accuracy_score(y_true, pred)), 4),
        "宏F1": round(float(f1_score(y_true, pred, average="macro")), 4),
        "yes类F1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "yes类精确率": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "yes类召回率": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "名单人数": int(tp + fp),
        "TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn),
    }


def main():
    clean = pd.read_csv(DATA)
    target = clean.pop("subscribe")
    tr_idx, va_idx = stratified_split(target, 0.2, SEED)
    train, valid = clean.iloc[tr_idx], clean.iloc[va_idx]
    y_train = target.iloc[tr_idx].eq("yes").astype(int).to_numpy()
    y_valid = target.iloc[va_idx].eq("yes").astype(int).to_numpy()
    numeric = clean.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in clean if c not in numeric]

    def preprocess(scale_numeric):
        ct = ColumnTransformer([
            ("num", StandardScaler() if scale_numeric else "passthrough", numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ], verbose_feature_names_out=False)
        return ct.set_output(transform="pandas")

    lgbm_params = dict(
        n_estimators=160, learning_rate=0.06, num_leaves=23,
        min_child_samples=40, reg_lambda=1.0, class_weight={0: 1, 1: 3},
        random_state=SEED, n_jobs=1, verbose=-1,
    )
    models = {
        "LightGBM": make_pipeline(preprocess(False), LGBMClassifier(**lgbm_params)),
        "高斯朴素贝叶斯": make_pipeline(preprocess(True), GaussianNB(var_smoothing=0.03162277660168379)),
    }

    probas = {}
    for name, model in models.items():
        model.fit(train, y_train)
        proba = model.predict_proba(valid)[:, 1]
        probas[name] = proba
        m05 = metrics_at(y_valid, proba, 0.5)
        print(name, "基线", json.dumps(m05, ensure_ascii=False), flush=True)
        print(name, "AUC", round(float(roc_auc_score(y_valid, proba)), 4), flush=True)

    # ── 阈值遍历：0.05 ~ 0.95，步长 0.01 ────────────────────────────────
    thresholds = np.round(np.arange(0.05, 0.9501, 0.01), 2)
    sweep = []
    for name, proba in probas.items():
        for t in thresholds:
            sweep.append({"模型": name, **metrics_at(y_valid, proba, t)})
    sweep_df = pd.DataFrame(sweep)
    sweep_df.to_csv(OUT / "场景C_阈值遍历.csv", index=False, encoding="utf-8-sig")

    # 选阈值：在宏F1 最大的前提下取宏F1 最高者；同分取精确率更高（名单更小）者
    chosen = {}
    for name in probas:
        sub = sweep_df[sweep_df["模型"] == name]
        best_row = sub.sort_values(["宏F1", "yes类精确率"], ascending=[False, False]).iloc[0]
        chosen[name] = {
            "阈值": float(best_row["threshold"]),
            "指标": best_row.to_dict(),
        }
    print("最优阈值:", json.dumps({k: v["阈值"] for k, v in chosen.items()}, ensure_ascii=False),
          flush=True)

    # ── 固定名单规模：与阶段一“调优前 GNB 名单 645 人”同预算 ──────────────
    fixed = {}
    for name, proba in probas.items():
        order = np.argsort(-proba)
        for n in (645, 527, 727):
            picked = order[:n]
            tp = int(y_valid[picked].sum())
            fixed[f"{name}|{n}"] = {
                "名单人数": n,
                "覆盖认购人数": tp,
                "覆盖率": round(tp / int(y_valid.sum()), 4),
                "名单精确率": round(tp / n, 4),
            }
    print(json.dumps(fixed, ensure_ascii=False, indent=1), flush=True)

    summary = {
        "阈值遍历步长": "0.05~0.95，步长0.01",
        "最优阈值": chosen,
        "固定名单规模": fixed,
        "验证集正样本数": int(y_valid.sum()),
        "验证集样本数": int(len(y_valid)),
        "基线0.5阈值": {name: metrics_at(y_valid, probas[name], 0.5) for name in probas},
    }
    (OUT / "场景C_摘要.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                     encoding="utf-8")

    # ── 图：PR 曲线 + 阈值曲线 ─────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.6))
    colors = {"LightGBM": "#2878B5", "高斯朴素贝叶斯": "#D46226"}
    short = {"LightGBM": "LGB", "高斯朴素贝叶斯": "GNB"}
    for name, proba in probas.items():
        prec, rec, _ = precision_recall_curve(y_valid, proba)
        axes[0].plot(rec, prec, color=colors[name], lw=1.6, label=name)
        m05 = summary["基线0.5阈值"][name]
        b = chosen[name]["指标"]
        axes[0].scatter([m05["yes类召回率"]], [m05["yes类精确率"]], s=48, marker="o",
                        facecolor="white", edgecolor=colors[name], zorder=5)
        axes[0].scatter([b["yes类召回率"]], [b["yes类精确率"]], s=64, marker="D",
                        color=colors[name], zorder=5)
        dx, dy = (-46, 8) if name == "高斯朴素贝叶斯" else (6, 8)
        axes[0].annotate(f"{short[name]} 0.5", (m05["yes类召回率"], m05["yes类精确率"]),
                         fontsize=7, xytext=(dx, dy), textcoords="offset points",
                         color=colors[name])
        dx2, dy2 = (-58, -16) if name == "高斯朴素贝叶斯" else (8, -14)
        axes[0].annotate(f"{short[name]} 最优 {b['threshold']:.2f}",
                         (b["yes类召回率"], b["yes类精确率"]),
                         fontsize=7, xytext=(dx2, dy2), textcoords="offset points",
                         color=colors[name])
    axes[0].set_xlabel("认购客户召回率 (Recall)")
    axes[0].set_ylabel("认购客户精确率 (Precision)")
    axes[0].set_title("Precision-Recall 曲线", fontsize=11)
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].grid(alpha=0.3)
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)

    for name in probas:
        sub = sweep_df[sweep_df["模型"] == name]
        axes[1].plot(sub["threshold"], sub["宏F1"], color=colors[name], lw=1.6,
                     label=f"{name} 宏F1")
        t = chosen[name]["阈值"]
        axes[1].axvline(t, color=colors[name], ls="--", lw=1, alpha=0.7)
        axes[1].axvline(0.5, color="gray", ls=":", lw=1, alpha=0.7)
    axes[1].set_xlabel("分类阈值")
    axes[1].set_ylabel("宏 F1")
    axes[1].set_title("宏 F1 随阈值变化", fontsize=11)
    axes[1].legend(fontsize=8, frameon=False)
    axes[1].grid(alpha=0.3)
    axes[1].set_xlim(0.05, 0.95)
    fig.tight_layout()
    fig.savefig(OUT / "场景C_PR曲线与阈值.png", dpi=220, facecolor="white")
    plt.close(fig)
    print("saved figures", flush=True)


if __name__ == "__main__":
    main()

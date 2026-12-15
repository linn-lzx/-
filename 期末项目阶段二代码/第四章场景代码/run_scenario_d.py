# -*- coding: utf-8 -*-
"""阶段二 · 场景 D（黑盒白化与归因）：SHAP 全局 Top3 + 一个误判样本的 Force Plot。

模型沿用第三章调优后的 LightGBM。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# 目录约定与第三章一致；可用环境变量覆盖。
CODE_DIR = Path(__file__).resolve().parent
STAGE2 = CODE_DIR.parent
STAGE1 = Path(os.environ.get("STAGE1_DIR", STAGE2.parent / "期末项目阶段一"))
DATA = Path(os.environ.get("TRAIN_CLEAN", STAGE1 / "清洗与EDA结果" / "train_clean.csv"))
OUT = Path(os.environ.get("SCENARIO_OUT", CODE_DIR / "results"))
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False


def stratified_split(y, valid_size, seed):
    rng = np.random.default_rng(seed)
    train_idx, valid_idx = [], []
    for label in sorted(y.dropna().unique()):
        idx = np.flatnonzero(y.to_numpy() == label)
        rng.shuffle(idx)
        n_valid = max(1, int(round(len(idx) * valid_size)))
        valid_idx.extend(idx[:n_valid].tolist())
        train_idx.extend(idx[n_valid:].tolist())
    return np.array(sorted(train_idx)), np.array(sorted(valid_idx))


CATEGORY_CN = {
    "job": "职业", "marital": "婚姻", "education": "学历", "default": "违约",
    "housing": "房贷", "loan": "贷款", "contact": "联系方式", "month": "月份",
    "day_of_week": "星期", "poutcome": "上次结果",
}
VALUE_CN = {
    "cellular": "手机", "telephone": "座机", "yes": "有", "no": "无",
    "unknown": "未知", "success": "成功", "failure": "失败", "nonexistent": "无记录",
    "mon": "周一", "tue": "周二", "wed": "周三", "thu": "周四", "fri": "周五",
    "jan": "1月", "feb": "2月", "mar": "3月", "apr": "4月", "may": "5月",
    "jun": "6月", "jul": "7月", "aug": "8月", "sep": "9月", "oct": "10月",
    "nov": "11月", "dec": "12月",
}
NUMERIC_CN = {
    "age": "年龄", "campaign": "本次联系次数", "pdays": "距上次联系天数",
    "previous": "历史联系次数", "emp_var_rate": "就业变化率",
    "cons_price_index": "消费价格指数", "cons_conf_index": "消费者信心指数",
    "lending_rate3m": "3月期贷款利率", "nr_employed": "就业人数",
}


def translate(name: str) -> str:
    if name in NUMERIC_CN:
        return NUMERIC_CN[name]
    for prefix in sorted(CATEGORY_CN, key=len, reverse=True):
        if name.startswith(prefix + "_"):
            value = name[len(prefix) + 1:]
            return f"{CATEGORY_CN[prefix]}={VALUE_CN.get(value, value)}"
    return name


def main():
    clean = pd.read_csv(DATA)
    target = clean.pop("subscribe")
    tr_idx, va_idx = stratified_split(target, 0.2, SEED)
    train, valid = clean.iloc[tr_idx], clean.iloc[va_idx]
    y_train = target.iloc[tr_idx].eq("yes").astype(int).to_numpy()
    y_valid = target.iloc[va_idx].eq("yes").astype(int).to_numpy()
    numeric = clean.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in clean if c not in numeric]

    ct = ColumnTransformer([
        ("num", "passthrough", numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ], verbose_feature_names_out=False).set_output(transform="pandas")
    X_train = ct.fit_transform(train)
    X_valid = ct.transform(valid)

    model = LGBMClassifier(
        n_estimators=160, learning_rate=0.06, num_leaves=23,
        min_child_samples=40, reg_lambda=1.0, class_weight={0: 1, 1: 3},
        random_state=SEED, n_jobs=1, verbose=-1,
    ).fit(X_train, y_train)

    proba = model.predict_proba(X_valid)[:, 1]
    pred = (proba >= 0.5).astype(int)
    fn = np.flatnonzero((pred == 0) & (y_valid == 1))
    fp = np.flatnonzero((pred == 1) & (y_valid == 0))
    print("FP count", len(fp), "FN count", len(fn), flush=True)
    print("max FP proba", float(proba[fp].max()), "min FN proba", float(proba[fn].min()),
          flush=True)

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_valid)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    ev = explainer.expected_value
    ev = float(ev[1]) if np.ndim(ev) else float(ev)
    print("shap shape", sv.shape, "base value", round(ev, 4), flush=True)

    # 全局重要性
    importance = pd.Series(np.abs(sv).mean(axis=0), index=X_valid.columns.values)
    importance = importance.sort_values(ascending=False)
    importance.head(20).to_csv(OUT / "场景D_全局重要性_top20.csv",
                               encoding="utf-8-sig", header=["平均绝对SHAP"])
    print(importance.head(10).round(4).to_string(), flush=True)

    # 全局图（Top 12，中文标签）
    top = importance.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.barh([translate(x) for x in top.index], top.values, color="#2878B5")
    for i, v in enumerate(top.values):
        ax.text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=8)
    ax.set_xlabel("平均 |SHAP| 值（对认购概率的平均影响强度）")
    ax.set_title("LightGBM 全局特征重要性（SHAP，验证集 4,500 条）", fontsize=12)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "场景D_SHAP全局重要性.png", dpi=220, facecolor="white")
    plt.close(fig)

    # 挑一个“困难样本”：漏报（FN）中预测概率最高的，即最接近阈值、只差一点就被识别的一个
    i = int(fn[np.argmax(proba[fn])])
    print("chosen FN index", i, "proba", round(float(proba[i]), 4), flush=True)
    row = pd.DataFrame({
        "特征": X_valid.columns.values,
        "取值": X_valid.iloc[i].values,
        "SHAP": sv[i],
    })
    row["绝对SHAP"] = row["SHAP"].abs()
    row = row.sort_values("绝对SHAP", ascending=False)
    row.to_csv(OUT / "场景D_误判样本解释.csv", index=False, encoding="utf-8-sig")
    print(row.head(12).to_string(index=False), flush=True)

    # Force plot（中文标签）
    row_features = pd.Series(X_valid.iloc[i].values,
                             index=[translate(c) for c in X_valid.columns.values])
    shap.force_plot(ev, sv[i], row_features, matplotlib=True, show=False,
                    figsize=(16, 3.6), text_rotation=18)
    fig = plt.gcf()
    for text in fig.findobj(matplotlib.text.Text):
        content = text.get_text()
        if content == "higher":
            text.set_text("推高认购概率")
        elif content == "lower":
            text.set_text("拉低认购概率")
        elif content == "base value":
            text.set_text("基准值")
        elif content.startswith("$f(x)$"):
            text.set_text("模型输出（对数几率）")
        elif content == "f(x)":
            text.set_text("模型输出")
    fig.savefig(OUT / "场景D_误判样本ForcePlot.png", dpi=200, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)

    payload = {
        "base_value": ev,
        "样本索引(验证集)": i,
        "真实标签": "yes",
        "模型阈值0.5的预测": "no",
        "预测概率": float(proba[i]),
        "全局Top3": importance.head(3).round(4).to_dict(),
        "误判样本Top10": row.head(10)[["特征", "取值", "SHAP"]].to_dict("records"),
        "FP人数": int(len(fp)),
        "FN人数": int(len(fn)),
    }
    (OUT / "场景D_摘要.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()

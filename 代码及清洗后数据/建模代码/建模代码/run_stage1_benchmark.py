"""阶段一统一基准：7 类算法默认参数跑通 + 计时 + 热力图数据。

统一基准：
  - 同一分层划分（train 18,000 / valid 4,500, seed=42，来自预处理摘要）
  - 同一预处理产物：需尺度统一的模型用 *_ohe_zscore.csv，树模型用 *_ohe_unscaled.csv
  - 同一计时口径：训练耗时 = 独立重复 3 次 fit 的均值；推理耗时 = 对 4,500 行验证集
    predict 3 次的均值
  - 不调参：全部使用 sklearn / xgboost / lightgbm 默认超参数
"""
from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

from sklearn.linear_model import LogisticRegression          # noqa: E402
from sklearn.neighbors import KNeighborsClassifier           # noqa: E402
from sklearn.naive_bayes import GaussianNB                  # noqa: E402
from sklearn.tree import DecisionTreeClassifier              # noqa: E402
from sklearn.svm import SVC                                  # noqa: E402
from sklearn.ensemble import RandomForestClassifier          # noqa: E402
from sklearn.metrics import (accuracy_score, f1_score,       # noqa: E402
                             precision_score, recall_score,
                             confusion_matrix, roc_auc_score)

BASE = Path(__file__).resolve().parent
PROJ = BASE.parent
ENC = PROJ / "数据清洗结果" / "data" / "encoded"
OUT = BASE / "results"
OUT.mkdir(exist_ok=True)

TARGET = "subscribe"
REPEATS = int(os.environ.get("REPEATS", "3"))


def load(version: str):
    tr = pd.read_csv(ENC / f"train_ohe_{version}.csv")
    va = pd.read_csv(ENC / f"valid_ohe_{version}.csv")
    y_tr = (tr.pop(TARGET).astype(str) == "yes").astype(int).to_numpy()
    y_va = (va.pop(TARGET).astype(str) == "yes").astype(int).to_numpy()
    return tr.to_numpy(dtype=np.float64), y_tr, va.to_numpy(dtype=np.float64), y_va


def build_models() -> list[tuple[str, str, str, callable]]:
    """(算法名, 实现库, 使用的预处理版本, 构造函数)"""
    models = [
        ("逻辑回归", "sklearn", "zscore", lambda: LogisticRegression(max_iter=1000)),
        ("KNN (k=5)", "sklearn", "zscore", lambda: KNeighborsClassifier()),
        ("高斯朴素贝叶斯", "sklearn", "zscore", lambda: GaussianNB()),
        ("决策树", "sklearn", "unscaled", lambda: DecisionTreeClassifier(random_state=42)),
        ("SVM (RBF)", "sklearn", "zscore", lambda: SVC()),
        ("随机森林", "sklearn", "unscaled",
         lambda: RandomForestClassifier(random_state=42, n_jobs=1)),
    ]
    try:
        from xgboost import XGBClassifier
        models.append(("XGBoost", "xgboost", "unscaled",
                       lambda: XGBClassifier(random_state=42, n_jobs=1,
                                             eval_metric="logloss", verbosity=0)))
    except Exception as exc:  # pragma: no cover
        print("xgboost unavailable:", exc, flush=True)
    try:
        from lightgbm import LGBMClassifier
        models.append(("LightGBM", "lightgbm", "unscaled",
                       lambda: LGBMClassifier(random_state=42, n_jobs=1, verbose=-1)))
    except Exception as exc:  # pragma: no cover
        print("lightgbm unavailable:", exc, flush=True)
    return models


def main():
    data = {v: load(v) for v in ("zscore", "unscaled")}
    rows, details = [], []
    test_preds = {}
    only = [s.strip() for s in os.environ.get("ONLY", "").split(",") if s.strip()]
    suffix = os.environ.get("SUFFIX", "")

    for name, lib, version, factory in build_models():
        if only and not any(k.lower() in name.lower() for k in only):
            continue
        X_tr, y_tr, X_va, y_va = data[version]
        train_times, predict_times = [], []
        model = None
        for _ in range(REPEATS):
            model = factory()
            t0 = time.perf_counter()
            model.fit(X_tr, y_tr)
            train_times.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            model.predict(X_va)
            predict_times.append(time.perf_counter() - t0)

        pred = model.predict(X_va)
        proba = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_va)[:, 1]
        elif hasattr(model, "decision_function"):
            proba = model.decision_function(X_va)

        cm = confusion_matrix(y_va, pred)
        row = {
            "算法": name,
            "实现库": lib,
            "预处理版本": "OHE+Z-score" if version == "zscore" else "OHE(未标准化)",
            "准确率": round(float(accuracy_score(y_va, pred)), 4),
            "宏F1": round(float(f1_score(y_va, pred, average="macro")), 4),
            "yes类F1": round(float(f1_score(y_va, pred, pos_label=1)), 4),
            "yes类精确率": round(float(precision_score(y_va, pred, zero_division=0)), 4),
            "yes类召回率": round(float(recall_score(y_va, pred, zero_division=0)), 4),
            "AUC": round(float(roc_auc_score(y_va, proba)), 4) if proba is not None else None,
            "预测yes占比": round(float(pred.mean()), 4),
            "训练耗时s_均值": round(float(np.mean(train_times)), 4),
            "训练耗时s_标准差": round(float(np.std(train_times)), 4),
            "推理耗时s_均值": round(float(np.mean(predict_times)), 5),
            "TP": int(cm[1, 1]), "FN": int(cm[1, 0]),
            "FP": int(cm[0, 1]), "TN": int(cm[0, 0]),
        }
        rows.append(row)
        print(name, row["准确率"], row["宏F1"], row["训练耗时s_均值"], row["推理耗时s_均值"],
              flush=True)

        # 最终预测用的 test 集预测（供附录/提交用）
        te = pd.read_csv(ENC / f"test_ohe_{version}.csv")
        te_pred = model.predict(te.to_numpy(dtype=np.float64))
        test_preds[name] = te_pred

        # 归因素材：逻辑回归收敛情况、树模型特征重要性
        if name == "逻辑回归":
            details.append({"算法": name,
                            "迭代次数": int(model.n_iter_[0]),
                            "说明": "默认数据下L1/C无正则化调整"})
        if name in ("随机森林", "决策树", "XGBoost", "LightGBM"):
            if hasattr(model, "feature_importances_"):
                imp = pd.Series(model.feature_importances_,
                                index=pd.read_csv(ENC / f"train_ohe_{version}.csv",
                                                  nrows=0).columns[:-1])
                top = imp.sort_values(ascending=False).head(10).round(4).to_dict()
                details.append({"算法": name, "Top10特征重要性": top})

    res = pd.DataFrame(rows).sort_values("宏F1", ascending=False)
    res.to_csv(OUT / f"stage1_default_benchmark{suffix}.csv", index=False,
               encoding="utf-8-sig")
    (OUT / f"stage1_details{suffix}.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")

    # 用验证集宏F1最优模型的 test 预测生成提交文件
    best = res.iloc[0]["算法"]
    te_ids = pd.read_csv(PROJ / "数据清洗结果" / "data" / "raw" / "test.csv")["id"]
    sub = pd.DataFrame({"id": te_ids,
                        "subscribe": np.where(test_preds[best] == 1, "yes", "no")})
    sub.to_csv(OUT / f"submission_{best}.csv", index=False, encoding="utf-8-sig")
    print("best:", best, "-> yes rate", round(float(sub["subscribe"].eq("yes").mean()), 4),
          flush=True)
    print(res.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()


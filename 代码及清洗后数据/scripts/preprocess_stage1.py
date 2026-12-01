"""阶段一预处理：分层划分后做One-Hot编码，并输出标准化/未标准化版本。

只依赖 pandas 和 numpy。所有编码类别、均值、标准差只从训练划分拟合，
再应用到验证集和无标签test，避免验证信息泄漏。
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_DIR = BASE_DIR / "data" / "cleaned"
OUT_DIR = BASE_DIR / "data" / "encoded"
TARGET = "subscribe"
VALID_SIZE = 0.20
RANDOM_STATE = 42


def stratified_split(y: pd.Series, valid_size: float, seed: int):
    """返回可复现的分层训练/验证行号；不依赖scikit-learn。"""
    rng = np.random.default_rng(seed)
    train_idx, valid_idx = [], []
    for label in sorted(y.dropna().unique()):
        idx = np.flatnonzero(y.to_numpy() == label)
        rng.shuffle(idx)
        n_valid = max(1, int(round(len(idx) * valid_size)))
        valid_idx.extend(idx[:n_valid].tolist())
        train_idx.extend(idx[n_valid:].tolist())
    return np.array(sorted(train_idx)), np.array(sorted(valid_idx))


def fit_one_hot(train: pd.DataFrame, other_sets: list[pd.DataFrame], cat_cols: list[str]):
    """在训练划分拟合类别字典；未知类别转为全0列。"""
    vocab = {c: sorted(train[c].fillna("__MISSING__").astype(str).unique().tolist()) for c in cat_cols}
    train_parts, other_parts = [], [[] for _ in other_sets]
    num_cols = [c for c in train.columns if c not in cat_cols]
    for c in num_cols:
        train_parts.append(train[[c]].astype(float).reset_index(drop=True))
    for out in other_parts:
        out.extend([None] * len(num_cols))
    # Keep original column order semantics: numeric block then categorical one-hot block.
    for c in cat_cols:
        cats = vocab[c]
        tr = pd.Categorical(train[c].fillna("__MISSING__").astype(str), categories=cats)
        block = pd.get_dummies(tr, prefix=c, dtype=float)
        block.columns = [str(x) for x in block.columns]
        train_parts.append(block.reset_index(drop=True))
        for i, frame in enumerate(other_sets):
            vals = frame[c].fillna("__MISSING__").astype(str)
            cat = pd.Categorical(vals, categories=cats)
            ob = pd.get_dummies(cat, prefix=c, dtype=float).reindex(columns=block.columns, fill_value=0.0)
            other_parts[i].append(ob.reset_index(drop=True))
    encoded_train = pd.concat(train_parts, axis=1)
    encoded_others = []
    for out_parts in other_parts:
        # The temporary None slots keep structure clear; only encoded category blocks are needed.
        cats_only = out_parts[len(num_cols):]
        encoded_others.append(pd.concat(cats_only, axis=1) if cats_only else pd.DataFrame(index=range(len(other_sets[len(encoded_others)]))))
    # Add numeric columns to other frames in the same order as training.
    for i, frame in enumerate(other_sets):
        numeric = frame[num_cols].astype(float).reset_index(drop=True)
        encoded_others[i] = pd.concat([numeric, encoded_others[i]], axis=1).reindex(columns=encoded_train.columns, fill_value=0.0)
    return encoded_train, encoded_others, vocab, num_cols


def main():
    OUT_DIR.mkdir(exist_ok=True)
    train = pd.read_csv(INPUT_DIR / "train_clean.csv")
    test = pd.read_csv(INPUT_DIR / "test_clean.csv")
    y = train[TARGET].astype(str)
    X = train.drop(columns=[TARGET])
    tr_idx, va_idx = stratified_split(y, VALID_SIZE, RANDOM_STATE)
    X_tr, X_va = X.iloc[tr_idx].reset_index(drop=True), X.iloc[va_idx].reset_index(drop=True)
    y_tr, y_va = y.iloc[tr_idx].reset_index(drop=True), y.iloc[va_idx].reset_index(drop=True)
    X_test = test[X.columns].copy().reset_index(drop=True)

    cat_cols = X_tr.select_dtypes(include=["object", "str"]).columns.tolist()
    encoded_tr, (encoded_va, encoded_test), vocab, num_cols = fit_one_hot(
        X_tr, [X_va, X_test], cat_cols)

    # Z-score参数只在训练划分拟合；零方差特征使用scale=1。
    means = encoded_tr[num_cols].mean()
    scales = encoded_tr[num_cols].std(ddof=0).replace(0, 1.0)
    scaled_tr, scaled_va, scaled_test = encoded_tr.copy(), encoded_va.copy(), encoded_test.copy()
    for frame in (scaled_tr, scaled_va, scaled_test):
        frame[num_cols] = (frame[num_cols] - means) / scales

    def save(frame, y_part, filename):
        out = frame.copy()
        if y_part is not None:
            out[TARGET] = y_part.to_numpy()
        out.to_csv(OUT_DIR / filename, index=False, encoding="utf-8-sig")

    save(encoded_tr, y_tr, "train_ohe_unscaled.csv")
    save(encoded_va, y_va, "valid_ohe_unscaled.csv")
    save(encoded_test, None, "test_ohe_unscaled.csv")
    save(scaled_tr, y_tr, "train_ohe_zscore.csv")
    save(scaled_va, y_va, "valid_ohe_zscore.csv")
    save(scaled_test, None, "test_ohe_zscore.csv")

    info = {
        "split": {"train_rows": int(len(tr_idx)), "validation_rows": int(len(va_idx)),
                  "validation_fraction": VALID_SIZE, "stratified": True, "random_state": RANDOM_STATE,
                  "train_label_counts": {str(k): int(v) for k, v in y_tr.value_counts().items()},
                  "validation_label_counts": {str(k): int(v) for k, v in y_va.value_counts().items()}},
        "categorical_columns_one_hot_encoded": cat_cols,
        "categories_fit_on_training_partition_only": vocab,
        "numeric_columns_zscore_scaled": num_cols,
        "zscore_fit_on_training_partition_only": {c: {"mean": float(means[c]), "scale": float(scales[c])} for c in num_cols},
        "unseen_validation_categories": {c: sorted(set(X_va[c].astype(str)) - set(vocab[c])) for c in cat_cols},
        "unseen_test_categories": {c: sorted(set(X_test[c].astype(str)) - set(vocab[c])) for c in cat_cols},
        "feature_count_after_one_hot": int(encoded_tr.shape[1]),
        "outputs": "ohe_unscaled适合树模型；ohe_zscore适合逻辑回归/KNN/SVM等需尺度统一的模型。",
        "note": "两组文件是同一分层划分和同一训练集拟合的编码版本；后续比较模型需使用同一划分。朴素贝叶斯使用哪个版本需由建模代码确认。"
    }
    (OUT_DIR / "预处理摘要.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

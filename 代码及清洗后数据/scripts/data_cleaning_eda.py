"""阶段一：银行营销数据质量检查、清洗与探索性分析。

用法：python data_cleaning_eda.py
默认读取脚本所在目录下的 train.csv、test.csv、submission.csv，
结果写入“清洗与EDA结果”子目录。
"""
from pathlib import Path
import json
import html
import sys
BASE_DIR = Path(__file__).resolve().parent.parent

import pandas as pd

# matplotlib及其依赖安装在项目本地；先加载运行时自带的pandas/numpy，再加入依赖路径。
LOCAL_PACKAGES = BASE_DIR / ".python-packages"
if LOCAL_PACKAGES.exists():
    sys.path.insert(0, str(LOCAL_PACKAGES))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "cleaned"
OUT_DIR = BASE_DIR / "results" / "eda"
TARGET = "subscribe"
DROP_FROM_MODEL = ["id", "duration"]  # id是标识；duration在通话后才知道


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(RAW_DIR / "train.csv")
    test = pd.read_csv(RAW_DIR / "test.csv")

    # 基本结构检查：标签应只在训练集；测试集特征列应与训练集（去标签后）一致。
    if TARGET not in train.columns or TARGET in test.columns:
        raise ValueError("训练集/测试集的标签列结构不符合预期。")
    train_features = [c for c in train.columns if c != TARGET]
    if train_features != list(test.columns):
        raise ValueError("train/test 特征列或列顺序不一致，请先检查原始文件。")

    # 记录原始质量问题，再做保守清洗。unknown保留为有效类别；这里不盲目删异常值。
    quality = {}
    for name, df in [("train", train), ("test", test)]:
        quality[name] = {
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "missing_by_column": {k: int(v) for k, v in df.isna().sum().items()},
            "duplicate_rows": int(df.duplicated().sum()),
            "id_unique": bool(df["id"].is_unique) if "id" in df else None,
        }

    # 去除字符串首尾空格；保留 unknown，不将其替换为空值。
    for df in (train, test):
        for col in df.select_dtypes(include=["object", "str"]).columns:
            df[col] = df[col].str.strip()

    # 检查并删除完全重复行（当前数据检查预期为0条）；不按id去重，以便保留审计记录。
    train = train.drop_duplicates().copy()
    test = test.drop_duplicates().copy()

    # 明确检查目标类别与类别比例。
    target_counts = train[TARGET].value_counts(dropna=False)
    target_ratio = train[TARGET].value_counts(normalize=True, dropna=False)

    # 导出字段类型、缺失、类别数与unknown计数，支持报告据实填写。
    field_rows = []
    for col in train.columns:
        s = train[col]
        field_rows.append({
            "field": col,
            "dtype": str(s.dtype),
            "missing_count": int(s.isna().sum()),
            "unique_count": int(s.nunique(dropna=False)),
            "unknown_count": int((s == "unknown").sum()) if str(s.dtype) in ("object", "str") else 0,
        })
    pd.DataFrame(field_rows).to_csv(OUT_DIR / "字段检查.csv", index=False, encoding="utf-8-sig")

    # 数值特征描述统计及IQR标记数量；只报告，不自动删除极端值。
    numeric_cols = train.select_dtypes(include="number").columns.tolist()
    numeric_summary = train[numeric_cols].describe().T
    numeric_summary.to_csv(OUT_DIR / "数值特征描述统计.csv", encoding="utf-8-sig")
    iqr_rows = []
    for col in numeric_cols:
        q1, q3 = train[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        iqr_rows.append({"field": col, "q1": q1, "q3": q3, "iqr_lower": lo,
                         "iqr_upper": hi, "outside_iqr_count": int(((train[col] < lo) | (train[col] > hi)).sum())})
    pd.DataFrame(iqr_rows).to_csv(OUT_DIR / "IQR异常值标记_不删除.csv", index=False, encoding="utf-8-sig")

    # 导出类别分布，方便识别长尾类别和unknown。
    cat_cols = train.select_dtypes(include=["object", "str"]).columns.tolist()
    category_rows = []
    for col in cat_cols:
        counts = train[col].value_counts(dropna=False)
        for value, count in counts.items():
            category_rows.append({"field": col, "category": value, "count": int(count),
                                  "ratio": float(count / len(train))})
    pd.DataFrame(category_rows).to_csv(OUT_DIR / "类别分布.csv", index=False, encoding="utf-8-sig")

    # 正式拨号前建模特征：去掉id与duration；标签保留在训练集。
    drop_cols = [c for c in DROP_FROM_MODEL if c in train.columns]
    X_train = train.drop(columns=drop_cols + [TARGET])
    y_train = train[TARGET]
    X_test = test.drop(columns=drop_cols)
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("清洗后 train/test 特征列不一致。")
    pd.concat([X_train, y_train.rename(TARGET)], axis=1).to_csv(
        CLEAN_DIR / "train_clean.csv", index=False, encoding="utf-8-sig")
    X_test.to_csv(CLEAN_DIR / "test_clean.csv", index=False, encoding="utf-8-sig")

    # 图1：目标类别分布，使用SVG原生绘制，不依赖额外绘图库。
    no_count, yes_count = int(target_counts.get("no", 0)), int(target_counts.get("yes", 0))
    max_count = max(no_count, yes_count, 1)
    bar_svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="720" height="360" viewBox="0 0 720 360">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="360" y="36" text-anchor="middle" font-family="Arial" font-size="22">Training target distribution</text>',
    ]
    for i, (label, count, color) in enumerate([("no", no_count, "#4C78A8"), ("yes", yes_count, "#F58518")]):
        y = 100 + i * 105
        width = int(450 * count / max_count)
        bar_svg.extend([
            f'<text x="90" y="{y+28}" text-anchor="end" font-family="Arial" font-size="18">{label}</text>',
            f'<rect x="110" y="{y}" width="{width}" height="48" fill="{color}"/>',
            f'<text x="{120+width}" y="{y+30}" font-family="Arial" font-size="16">{count:,} ({count/len(train):.1%})</text>',
        ])
    bar_svg.append('</svg>')
    (OUT_DIR / "图1_目标类别分布.svg").write_text("\n".join(bar_svg), encoding="utf-8")
    plt.figure(figsize=(7, 4))
    plt.bar(["no", "yes"], [no_count, yes_count], color=["#4C78A8", "#F58518"])
    plt.title("Training target distribution")
    plt.xlabel("subscribe")
    plt.ylabel("count")
    for i, count in enumerate([no_count, yes_count]):
        plt.text(i, count, f"{count:,} ({count/len(train):.1%})", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "图1_目标类别分布.png", dpi=180)
    plt.close()

    corr_cols = [c for c in numeric_cols if c not in ("id",)]
    corr = train[corr_cols].corr(numeric_only=True)
    corr.to_csv(OUT_DIR / "数值特征相关系数.csv", encoding="utf-8-sig")
    # 图2：相关系数热力图，颜色由蓝（负相关）到红（正相关）。
    cell = 54
    left, top = 190, 70
    width, height = left + cell * len(corr_cols) + 15, top + cell * len(corr_cols) + 20
    heat_svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                '<rect width="100%" height="100%" fill="white"/>',
                f'<text x="{width/2}" y="28" text-anchor="middle" font-family="Arial" font-size="20">Numeric feature correlation</text>']
    def corr_color(v):
        # 插值：负值蓝，零值近白，正值红。
        v = max(-1.0, min(1.0, float(v)))
        if v < 0:
            t = 1 + v
            rgb = (int(49 + (255-49)*t), int(130 + (255-130)*t), int(189 + (255-189)*t))
        else:
            t = v
            rgb = (255, int(255*(1-t) + 65*t), int(255*(1-t) + 54*t))
        return "#%02x%02x%02x" % rgb
    for i, row_name in enumerate(corr_cols):
        heat_svg.append(f'<text x="{left-8}" y="{top+i*cell+34}" text-anchor="end" font-family="Arial" font-size="11">{html.escape(row_name)}</text>')
        heat_svg.append(f'<text x="{left+i*cell+27}" y="{top-8}" transform="rotate(-55 {left+i*cell+27} {top-8})" text-anchor="start" font-family="Arial" font-size="11">{html.escape(row_name)}</text>')
        for j, col_name in enumerate(corr_cols):
            val = float(corr.loc[row_name, col_name])
            x, y = left + j*cell, top + i*cell
            heat_svg.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{corr_color(val)}" stroke="white"/>')
            heat_svg.append(f'<text x="{x+cell/2}" y="{y+cell/2+4}" text-anchor="middle" font-family="Arial" font-size="10">{val:.2f}</text>')
    heat_svg.append('</svg>')
    (OUT_DIR / "图2_数值特征相关性.svg").write_text("\n".join(heat_svg), encoding="utf-8")
    plt.figure(figsize=(10, 8))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    plt.colorbar(label="correlation")
    plt.xticks(range(len(corr_cols)), corr_cols, rotation=60, ha="right", fontsize=8)
    plt.yticks(range(len(corr_cols)), corr_cols, fontsize=8)
    plt.title("Numeric feature correlation")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "图2_数值特征相关性.png", dpi=180)
    plt.close()

    report = {
        "quality_check_before_cleaning": quality,
        "training_target_counts": {str(k): int(v) for k, v in target_counts.items()},
        "training_target_ratios": {str(k): round(float(v), 6) for k, v in target_ratio.items()},
        "cleaning_actions": {
            "missing_values": "检查后按列报告；当前无常规空值，因此不填补",
            "unknown": "保留为独立类别，不当作空值",
            "duplicates": "检查并删除完全重复行；不按id去重",
            "id": "从正式模型特征中剔除",
            "duration": "因拨号前不可获得，从正式模型特征中剔除",
            "outliers": "用IQR标记并报告，不自动删除；需结合业务判断",
            "encoding_scaling": "由preprocess_stage1.py在训练/验证划分后拟合编码与标准化参数",
        },
        "formal_feature_count": int(X_train.shape[1]),
        "formal_feature_columns": list(X_train.columns),
        "output_dir": str(OUT_DIR),
    }
    (OUT_DIR / "清洗摘要.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

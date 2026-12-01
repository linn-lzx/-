"""阶段一热力图：7 类算法 × (准确率 / 宏F1 / 训练耗时 / 推理耗时)。

耗时两列用相对倍数（以最快算法为 1×）配色，注解同时给出绝对秒数，
避免秒级差异被 0.01s 量级压平。
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE / "results"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DengXian"]
plt.rcParams["axes.unicode_minus"] = False

ALGO_ORDER = ["逻辑回归", "KNN (k=5)", "高斯朴素贝叶斯", "决策树",
              "SVM (RBF)", "随机森林", "XGBoost", "LightGBM"]


def main():
    df = pd.read_csv(OUT / "stage1_default_benchmark.csv")
    df = df.set_index("算法").reindex([a for a in ALGO_ORDER if a in df["算法"].values])

    acc = df["准确率"].to_numpy()
    f1 = df["宏F1"].to_numpy()
    t_train = df["训练耗时s_均值"].to_numpy()
    t_infer = df["推理耗时s_均值"].to_numpy()

    rel_train = t_train / t_train.min()
    rel_infer = t_infer / t_infer.min()

    # 每列单独做 0-1 归一化后拼成一张图；颜色只用于列内比较
    def norm(v):
        lo, hi = v.min(), v.max()
        return np.full_like(v, 0.5) if hi == lo else (v - lo) / (hi - lo)

    matrix = np.column_stack([norm(acc), norm(f1), norm(rel_train), norm(rel_infer)])
    # 精度两列"越高越好"，耗时两列"越低越好"：耗时列反转色阶方向以保持语义一致
    colored = matrix.copy()
    colored[:, 2:] = 1.0 - colored[:, 2:]

    fig, ax = plt.subplots(figsize=(9.6, 5.4), dpi=200)
    im = ax.imshow(colored, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")

    labels = np.empty(matrix.shape, dtype=object)
    for i in range(len(df)):
        labels[i, 0] = f"{acc[i]:.4f}"
        labels[i, 1] = f"{f1[i]:.4f}"
        labels[i, 2] = f"{t_train[i]:.2f}s\n({rel_train[i]:.1f}×)"
        labels[i, 3] = f"{t_infer[i]:.3f}s\n({rel_infer[i]:.1f}×)"

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, labels[i, j], ha="center", va="center",
                    fontsize=9, color="black")

    ax.set_xticks(range(4))
    ax.set_xticklabels(["准确率", "宏F1", "训练耗时\n(倍数为相对最快)",
                        "推理耗时\n(倍数为相对最快)"], fontsize=10)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df.index, fontsize=10)
    ax.set_title("7 类算法（默认参数）在验证集上的精度与耗时对比", fontsize=13, pad=12)
    ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(df), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("列内相对水平（绿=更优）", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "图3_7类算法性能对比热力图.png", bbox_inches="tight")
    plt.close(fig)

    # 辅助图：训练耗时对数刻度柱状图，直观展示 SVM 量级差异
    fig, ax = plt.subplots(figsize=(8.4, 4.2), dpi=200)
    order = np.argsort(t_train)
    names = [df.index[i] for i in order]
    ax.bar(names, t_train[order], color="#4C72B0")
    ax.set_yscale("log")
    ax.set_ylabel("训练耗时 / s（对数刻度）", fontsize=10)
    ax.set_title("默认参数下训练耗时对比（对数刻度）", fontsize=12)
    for i, v in enumerate(t_train[order]):
        ax.text(i, v * 1.08, f"{v:.2f}", ha="center", fontsize=8)
    plt.xticks(rotation=20, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "图4_训练耗时对数柱状图.png", bbox_inches="tight")
    plt.close(fig)
    print("figures written", flush=True)


if __name__ == "__main__":
    main()

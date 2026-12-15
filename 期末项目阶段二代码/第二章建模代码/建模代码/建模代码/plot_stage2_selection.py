"""
机器学习课程期末项目
阶段二：冠军模型选型与可视化

主要功能：
1. 读取阶段一七类算法的实验结果
2. 整理模型性能指标
3. 绘制七类算法性能对比图
4. 绘制两个冠军模型认购识别效果对比图
5. 统一四项性能指标的百分比显示格式
"""

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ==========================================
# 1. 设置文件路径及绘图环境
# ==========================================

RESULTS_DIR = Path(
    r"C:\Users\liyux\Desktop\数据\建模代码\建模代码\results"
)

# 阶段一实验结果文件
DATA_FILE = RESULTS_DIR / "stage1_default_benchmark.csv"

# 设置中文字体
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei"
]

# 正常显示负号
plt.rcParams["axes.unicode_minus"] = False


# ==========================================
# 2. 读取阶段一实验数据
# ==========================================

df = pd.read_csv(
    DATA_FILE,
    encoding="utf-8-sig"
)

print("=" * 50)
print("阶段一模型实验结果")
print("=" * 50)

print(df[[
    "算法",
    "准确率",
    "宏F1",
    "AUC",
    "yes类召回率"
]].to_string(index=False))

# 按宏F1从高到低排序
df = df.sort_values(
    by="宏F1",
    ascending=False
).reset_index(drop=True)


# ==========================================
# 3. 确定两个冠军模型
# ==========================================

champions = [
    "LightGBM",
    "高斯朴素贝叶斯"
]

# 标记是否入选
df["选型结果"] = df["算法"].apply(
    lambda x: "入选" if x in champions else "未入选"
)

# 计算预测认购人数
df["预测认购人数"] = df["TP"] + df["FP"]

# 保存整理后的模型选型结果
df.to_csv(
    RESULTS_DIR / "stage2_selection_baseline.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 50)
print("阶段二入选的冠军模型")
print("=" * 50)

print(
    df[df["算法"].isin(champions)][[
        "算法",
        "准确率",
        "宏F1",
        "AUC",
        "yes类召回率",
        "选型结果"
    ]].to_string(index=False)
)


# ==========================================
# 4. 绘制七类分类算法性能对比图
# ==========================================

# 需要展示的四项性能指标
metrics = [
    "准确率",
    "宏F1",
    "AUC",
    "yes类召回率"
]

# 四张子图的标题
titles = [
    "准确率",
    "宏 F1",
    "AUC",
    "认购召回率"
]

# 设置不同模型的颜色
colors = []

for model in df["算法"]:

    if model == "LightGBM":
        colors.append("#2878B5")

    elif model == "高斯朴素贝叶斯":
        colors.append("#E07A35")

    else:
        colors.append("#A9B8C5")


# 创建2行2列的子图
fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 9)
)


# 循环绘制四项性能指标
for ax, metric, title in zip(
        axes.flatten(), metrics, titles):

    values = df[metric]

    # 绘制水平柱状图
    bars = ax.barh(
        df["算法"],
        values,
        color=colors,
        height=0.6
    )

    # 反转纵坐标，使排名靠前的模型位于上方
    ax.invert_yaxis()

    # 设置子图标题
    ax.set_title(
        title,
        fontsize=15,
        fontweight="bold"
    )

    # 保持原始横坐标设置
    ax.set_xlim(
        0,
        values.max() * 1.2
    )

    # 添加背景网格
    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    # ======================================
    # 四项指标统一使用百分比数值标签
    # 保留两位小数
    # ======================================

    for bar, value in zip(bars, values):

        # 将小数统一转换为百分比显示
        label = f"{value:.2%}"

        # 在柱状图末尾添加数值
        ax.text(
            value + values.max() * 0.015,
            bar.get_y() + bar.get_height() / 2,
            label,
            va="center",
            fontsize=10
        )

    # 隐藏上边框与右边框
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# 设置总标题
fig.suptitle(
    "七类分类算法的验证集性能对比",
    fontsize=20,
    fontweight="bold"
)

# 添加颜色说明
fig.text(
    0.5,
    0.02,
    "蓝色：LightGBM    橙色：高斯朴素贝叶斯    灰色：其他模型",
    ha="center",
    fontsize=12
)

# 自动调整图片布局
plt.tight_layout(
    rect=[0, 0.05, 1, 0.95]
)

# 保存第一张图片，自动覆盖原图
plt.savefig(
    RESULTS_DIR / "阶段二_图1_七类算法选型对比.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\n图1生成成功！")
print("四项性能指标已统一为百分比格式。")


# ==========================================
# 5. 绘制两个冠军模型识别效果对比图
# ==========================================

# 提取两个冠军模型的数据
selected = df.set_index("算法").loc[champions]

# 设置横坐标类别
categories = [
    "正确识别认购客户",
    "漏报认购客户",
    "误报未认购客户"
]


# 提取LightGBM的实验结果
lightgbm = selected.loc[
    "LightGBM",
    ["TP", "FN", "FP"]
].astype(int).values


# 提取高斯朴素贝叶斯的实验结果
bayes = selected.loc[
    "高斯朴素贝叶斯",
    ["TP", "FN", "FP"]
].astype(int).values


# 设置横坐标位置
x = np.arange(len(categories))

# 设置柱状图宽度
width = 0.32

# 创建画布
fig, ax = plt.subplots(
    figsize=(11, 6)
)


# 绘制LightGBM柱状图
bars1 = ax.bar(
    x - width / 2,
    lightgbm,
    width,
    label="LightGBM",
    color="#2878B5"
)


# 绘制高斯朴素贝叶斯柱状图
bars2 = ax.bar(
    x + width / 2,
    bayes,
    width,
    label="高斯朴素贝叶斯",
    color="#E07A35"
)


# 添加LightGBM数值标签
ax.bar_label(
    bars1,
    padding=4,
    fontsize=12
)


# 添加高斯朴素贝叶斯数值标签
ax.bar_label(
    bars2,
    padding=4,
    fontsize=12
)


# 设置横坐标
ax.set_xticks(x)

ax.set_xticklabels(
    categories,
    fontsize=12
)


# 设置纵坐标
ax.set_ylabel(
    "客户数量（人）",
    fontsize=13
)


# 设置图片标题
ax.set_title(
    "两种冠军模型的认购客户识别效果对比",
    fontsize=17,
    fontweight="bold",
    pad=20
)


# 设置纵坐标范围
ax.set_ylim(
    0,
    max(max(lightgbm), max(bayes)) * 1.25
)


# 设置图例
ax.legend(
    fontsize=11
)


# 设置背景网格
ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.3
)

ax.set_axisbelow(True)


# 隐藏上边框与右边框
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)


# 自动调整布局
plt.tight_layout()


# 保存第二张图片，自动覆盖原图
plt.savefig(
    RESULTS_DIR / "阶段二_图2_认购识别与误报.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\n图2生成成功！")


# ==========================================
# 6. 输出实验完成提示
# ==========================================

print("\n" + "=" * 50)
print("阶段二冠军模型选型分析完成！")
print("=" * 50)

print("已生成以下文件：")
print("1. 阶段二_图1_七类算法选型对比.png")
print("2. 阶段二_图2_认购识别与误报.png")
print("3. stage2_selection_baseline.csv")

print("\n文件保存位置：")
print(RESULTS_DIR)

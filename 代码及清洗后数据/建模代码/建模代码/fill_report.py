# -*- coding: utf-8 -*-
"""只填“统一实验基准（第三节）+ 七类算法跑通记录（第四节）”。

按分工，第五节的图、第六节的归因、第七节的选型、第八节的自查都留给其他组员，
这里保持原报告的模板状态不动。
"""
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Cm

PROJ = Path(__file__).resolve().parent.parent
SRC = PROJ / "report_stage1.docx"
DST = PROJ / "机器学习课程期末项目_阶段一过程性报告_第四组_模型算法部分填写稿.docx"

doc = Document(str(SRC))


def set_text(par, text):
    """保留段落首个 run 的格式，替换文字。"""
    runs = par.runs
    if not runs:
        par.add_run(text)
        return
    runs[0].text = text
    for r in runs[1:]:
        r._element.getparent().remove(r._element)


def cell_set(cell, idx, text):
    set_text(cell.paragraphs[idx], text)


def set_col_widths(table, widths_cm):
    table.autofit = False
    tblPr = table._tbl.tblPr
    layout = tblPr.find(qn("w:tblLayout"))
    if layout is None:
        layout = tblPr.makeelement(qn("w:tblLayout"), {})
        tblPr.append(layout)
    layout.set(qn("w:type"), "fixed")
    for row in table.rows:
        for cell, w in zip(row.cells, widths_cm):
            cell.width = Cm(w)


# ── 第三节 实验环境与统一基准设置 ───────────────────────────────────────────
T_ENV = doc.tables[2]
cell_set(T_ENV.rows[1].cells[1], 0,
         "建模运行环境：Python 3.13.5（Anaconda 发行版）、scikit-learn 1.6.1、"
         "lightgbm 4.7.0、NumPy 2.1.3、pandas 2.2.3，绘图使用 matplotlib 3.10.0。")
cell_set(T_ENV.rows[2].cells[1], 0,
         "Windows 11；AMD Ryzen 7 8845H（8 核 16 线程）；全部模型单进程运行（n_jobs=1），"
         "关闭多线程并行以免干扰计时；未使用 GPU。")
set_text(T_ENV.rows[2].cells[1].paragraphs[1], "清洗脚本与建模脚本在同一台机器上运行。")
cell_set(T_ENV.rows[4].cells[1], 0,
         "单次分层留出（训练∶验证 = 4∶1，验证集 4,500 条，随机种子 42），不做 K 折交叉验证——"
         "阶段一只需横向跑通对比，K 折留待阶段二调参时再引入。分类指标填准确率与宏 F1"
         "（yes 为少数类，宏 F1 把两类同等看待，能暴露只会预测 no 的模型）；"
         "另记录 AUC 与 yes 类精确率/召回率作为辅助证据，不进入主表。")
cell_set(T_ENV.rows[5].cells[1], 0,
         "训练耗时 = 同一数据、同一超参下独立 fit 3 次的均值（取平均以抵消系统抖动）；"
         "推理耗时 = 对 4,500 条验证集调用 predict 3 次的均值。计时窗口只包含 fit / predict 本身，"
         "不含数据读入与预处理；全部单进程运行。")

# ── 第四节 七类算法跑通记录 ────────────────────────────────────────────────
T4 = doc.tables[3]
rows = {
    1: ("0.12", "0.002", "仅放宽迭代上限至 1000，其余默认；预测 yes 仅 4.4%"),
    2: ("0.01", "0.590", "推理需遍历 18,000 条样本，全表最慢；稀疏距离区分度弱"),
    3: ("0.03", "0.007", "宏 F1 最高但 AUC 仅 0.7662，见第六节"),
    4: ("0.51", "0.003", "未剪枝单树：训练集近全对，验证集错误 18.4%"),
    5: ("14.58", "3.812", "训练/推理均最慢；支持向量 6,320 个（35.1%）"),
    6: ("4.95", "0.119", "—"),
    7: ("0.35", "0.031", "本机无 xgboost，改用 lightgbm 4.7.0；准确率与 AUC 最高"),
}
labels = {
    1: "准确率 0.8687 / 宏F1 0.5895",
    2: "准确率 0.8642 / 宏F1 0.6101",
    3: "准确率 0.8424 / 宏F1 0.6673",
    4: "准确率 0.8162 / 宏F1 0.6130",
    5: "准确率 0.8716 / 宏F1 0.5724",
    6: "准确率 0.8751 / 宏F1 0.6145",
    7: "准确率 0.8784 / 宏F1 0.6443",
}
for r, (t_train, t_infer, note) in rows.items():
    cells = T4.rows[r].cells
    cell_set(cells[2], 0, "☑适用　□不适用")
    cell_set(cells[3], 0, labels[r])
    cell_set(cells[4], 0, t_train)
    cell_set(cells[5], 0, t_infer)
    cell_set(cells[6], 0, note)
cell_set(T4.rows[7].cells[1], 0, "lightgbm")

# 列宽 + 跨页重复表头（不改变文字内容，只让表更好读）
set_col_widths(T4, [2.5, 1.5, 1.9, 2.9, 1.5, 1.5, 4.8])
hdr_trPr = T4.rows[0]._tr.get_or_add_trPr()
hdr_trPr.append(hdr_trPr.makeelement(qn("w:tblHeader"), {}))
for row in T4.rows:
    row._tr.get_or_add_trPr().append(
        row._tr.get_or_add_trPr().makeelement(qn("w:cantSplit"), {}))

doc.save(str(DST))
print("saved", DST)

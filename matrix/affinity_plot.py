import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 无显示环境下保存图片
import matplotlib.pyplot as plt
from pathlib import Path


def load_results(input_path):
    """
    读取结果CSV。input_path 可以是结果CSV文件,也可以是包含结果CSV的文件夹
    (优先 results.csv, 否则取唯一的 *_results.csv)。
    Returns:
        (DataFrame, csv_path) 或 (None, None)
    """
    p = Path(input_path)
    if p.is_dir():
        cand = p / "results.csv"
        if not cand.exists():
            hits = sorted(p.glob("*_results.csv"))
            if len(hits) == 1:
                cand = hits[0]
            elif len(hits) > 1:
                print(f"错误: {p} 下有多个 *_results.csv,请用 -i 指定具体文件: "
                      f"{[h.name for h in hits]}")
                return None, None
        p = cand
    if not p.exists():
        print(f"错误: 找不到结果文件: {p}")
        return None, None
    try:
        df = pd.read_csv(p)
    except Exception as e:
        print(f"错误: 读取CSV失败: {e}")
        return None, None
    return df, p


def detect_columns(df):
    """
    识别 protein 列与 ligand 名字列(不区分大小写)。
    protein 列固定为 'protein';ligand 名字列优先 'ID',回退 'ligand_id'。
    Returns:
        (protein_col, ligand_col) 或 (None, None)
    """
    cols = {str(c).strip().lower(): c for c in df.columns}
    protein_col = cols.get("protein")
    ligand_col = cols.get("id") or cols.get("ligand_id")
    if protein_col is None or ligand_col is None:
        print(f"错误: 结果文件需包含 'protein' 列和 'ID' 列; 当前列: {list(df.columns)}")
        return None, None
    return protein_col, ligand_col


def make_pivot(df, protein_col, ligand_col, value_col):
    """
    构建 蛋白(行) × 配体(列) 的透视表,保留它们在原表中的首次出现顺序。
    """
    proteins = list(dict.fromkeys(df[protein_col].astype(str)))
    ligands = list(dict.fromkeys(df[ligand_col].astype(str)))
    pivot = df.pivot_table(
        index=protein_col, columns=ligand_col, values=value_col, aggfunc="mean"
    )
    # 按原始顺序重排行列
    pivot = pivot.reindex(index=proteins, columns=ligands)
    return pivot


def plot_heatmap(pivot, title, cbar_label, out_path, cmap, fmt="{:.2f}"):
    """
    将透视表绘制成带数值标注的热图并保存。
    """
    data = pivot.to_numpy(dtype=float)
    n_rows, n_cols = data.shape

    # 图尺寸随矩阵大小自适应
    fig_w = max(6.0, 1.1 * n_cols + 2.5)
    fig_h = max(4.0, 0.8 * n_rows + 2.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    masked = np.ma.masked_invalid(data)
    cmap_obj = matplotlib.colormaps.get_cmap(cmap).copy()
    cmap_obj.set_bad(color="lightgrey")  # 缺失组合显示灰色
    im = ax.imshow(masked, cmap=cmap_obj, aspect="auto")

    # 坐标轴刻度
    ax.set_xticks(np.arange(n_cols))
    ax.set_yticks(np.arange(n_rows))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(pivot.index, fontsize=10)
    ax.set_xlabel("Ligand", fontsize=11)
    ax.set_ylabel("Protein", fontsize=11)
    ax.set_title(title, fontsize=13, pad=12)

    # 颜色条
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label, fontsize=10)

    # 单元格数值标注,文字颜色按背景明暗自动选择
    if masked.count() > 0:
        norm = im.norm
        cmap_used = im.cmap
        for i in range(n_rows):
            for j in range(n_cols):
                val = data[i, j]
                if np.isnan(val):
                    continue
                r, g, b, _ = cmap_used(norm(val))
                luminance = 0.299 * r + 0.587 * g + 0.114 * b
                color = "white" if luminance < 0.5 else "black"
                ax.text(j, i, fmt.format(val), ha="center", va="center",
                        color=color, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ 已保存: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="导出 蛋白×配体 的亲和力矩阵透视图 (affinity_kcal_per_mol 与 confidence_score 两张热图)"
    )
    parser.add_argument("-i", "--input", required=True, type=str,
                        help="results.csv 文件路径,或包含 results.csv 的文件夹")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="图片输出目录 (默认: 与输入文件同目录)")

    args = parser.parse_args()

    df, csv_path = load_results(args.input)
    if df is None:
        return

    protein_col, ligand_col = detect_columns(df)
    if protein_col is None:
        return

    out_dir = Path(args.output) if args.output else csv_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    n_p = df[protein_col].nunique()
    n_l = df[ligand_col].nunique()
    print(f"读取 {len(df)} 行 | {n_p} 个蛋白 × {n_l} 个配体")

    # 两个待绘制的指标: (列名, 标题, 颜色条标签, 输出文件名, colormap)
    plots = [
        ("affinity_kcal_per_mol", "Affinity matrix  (protein x ligand)",
         "affinity (kcal/mol)", "affinity_kcal_per_mol_matrix.png", "viridis"),
        ("confidence_score", "Confidence matrix  (protein x ligand)",
         "confidence_score", "confidence_score_matrix.png", "YlGnBu"),
    ]

    for value_col, title, cbar_label, fname, cmap in plots:
        if value_col not in df.columns:
            print(f"跳过: 结果文件中没有列 '{value_col}'")
            continue
        pivot = make_pivot(df, protein_col, ligand_col, value_col)
        fmt = "{:.2f}" if value_col == "affinity_kcal_per_mol" else "{:.3f}"
        plot_heatmap(pivot, title, cbar_label, out_dir / fname, cmap, fmt=fmt)
        # 同时把透视表导出为CSV,方便查阅
        pivot.to_csv(out_dir / fname.replace(".png", ".csv"))

    print("\n完成!")


if __name__ == "__main__":
    main()

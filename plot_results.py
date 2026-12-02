import argparse
import json
from pathlib import Path

import matplotlib

# 直接生成图片文件，无需弹出绘图窗口。
matplotlib.use("Agg")

import matplotlib.pyplot as plt


def main():
    # 接收检索结果文件的路径。
    parser = argparse.ArgumentParser(
        description="读取检索结果，绘制相似度柱状图"
    )
    parser.add_argument(
        "results_file",
        type=Path,
        help="demo.py 导出的 results.json 路径"
    )
    args = parser.parse_args()

    # 检查文件是否存在。
    if not args.results_file.is_file():
        parser.error(f"找不到结果文件：{args.results_file}")

    # 读取已保存的检索结果，不需要加载模型。
    with args.results_file.open(encoding="utf-8") as file:
        results = json.load(file)

    if not results:
        parser.error("结果列表为空，无法绘图")

    # 排名对应导出的图片编号：Top 1 对应 01.jpg。
    labels = []
    scores = []
    for rank, result in enumerate(results, start=1):
        labels.append(f"Top {rank}")
        scores.append(float(result["score"]))

    # 第一名用橙色突出显示，其他结果使用蓝色。
    colors = ["#E67E22"] + ["#3498DB"] * (len(results) - 1)

    # 创建画布，根据结果数量调整高度。
    fig, ax = plt.subplots(
        figsize=(8, max(3, len(results) * 0.6))
    )

    # 横向柱状图：纵轴是排名，横轴是相似度。
    bars = ax.barh(labels, scores, color=colors)

    # 将第一名放在最上面，并显示具体分数。
    ax.invert_yaxis()
    ax.bar_label(bars, fmt="%.4f", padding=5)

    # 余弦相似度可为负数，因此保留负半轴。
    # 两侧留一点空间，避免分数文字被截断。
    ax.set_xlim(-1.1, 1.1)
    ax.axvline(0, color="gray", linewidth=0.8)

    ax.set_xlabel("Cosine similarity")
    ax.set_title("Top retrieval results")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)

    # 保存到 results.json 所在目录。
    output_path = args.results_file.parent / "scores.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")

    # 释放画布占用的资源。
    plt.close(fig)
    print(f"柱状图已保存：{output_path.resolve()}")


if __name__ == "__main__":
    main()
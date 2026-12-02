import argparse
from pathlib import Path

# 复用现有的模型加载、图库编码、检索和结果保存功能。
# 导入 test.py 不会自动执行它的 main()。
from test import Test


def main():
    # 创建命令行参数解析器。
    parser = argparse.ArgumentParser(
        description="图文检索演示：显示排名靠前的匹配结果"
    )

    # 文字查询和图片查询必须二选一。
    query = parser.add_mutually_exclusive_group(required=True)
    query.add_argument("--text", help="用于寻找图片的文字描述")
    query.add_argument("--image", type=Path, help="用于寻找描述的图片路径")

    # 默认显示三个结果，也可以自行指定数量。
    parser.add_argument("--top-k", type=int, default=3)

    # 只有指定输出目录时，才保存结果图片和文字。
    parser.add_argument("--output", type=Path, help="结果保存目录")

    args = parser.parse_args()

    # 在加载模型前检查参数，避免输入有误却等待很久。
    if args.top_k < 1:
        parser.error("--top-k 必须大于或等于 1")

    if args.text is not None and not args.text.strip():
        parser.error("--text 不能是空文字")

    if args.image is not None and not args.image.is_file():
        parser.error(f"找不到图片文件：{args.image}")

    # 模型及图库只加载一次，后续检索使用同一个对象。
    print("正在加载模型并计算图库特征，请稍候……", flush=True)
    lab = Test()

    # 返回数量不能超过图库中的候选数量。
    top_k = min(args.top_k, len(lab.gallery))

    if args.text is not None:
        # 文字编码后，与图库中的图片特征进行比较。
        results = lab.text_to_image(args.text, top_k=top_k)
        print(f"\n文字搜图片：{args.text}")
    else:
        # 图片编码后，与图库中的文字特征进行比较。
        results = lab.image_to_text(args.image, top_k=top_k)
        print(f"\n图片搜文字：{args.image}")

    # enumerate 从 1 开始编号，依次展示每条检索结果。
    for rank, result in enumerate(results, start=1):
        print(f"\n第 {rank} 名")
        print(f"相似度：{result['score']:.6f}")
        print(f"图片：{result['image']}")
        print(f"描述：{result['caption']}")
        print(f"标题：{result['headline']}")

    # 使用现有保存功能，导出图片、描述和 results.json。
    if args.output is not None:
        lab.save(results, args.output)
        print(f"\n结果已保存到：{args.output.resolve()}")


# 只有直接运行 demo.py 时，才执行 main()。
if __name__ == "__main__":
    main()
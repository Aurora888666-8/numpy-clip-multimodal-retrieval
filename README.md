# NumPy 图文编码与检索

使用 NumPy 完成 OpenCLIP ViT-B-32 的图像编码、文本编码、相似度和目标函数练习，并实现双向图文检索。课程原题包含 **TODO-01 至 TODO-09，共 45 处步骤空位**。实现位于 `image_encoder.py`、`text_encoder.py` 和 `clip.py`。

| 练习 | 文件与方法 | 原题步骤数 | 内容 |
| --- | --- | ---: | --- |
| TODO-01 | `image_encoder.py` / `ImageEncoder.patchify` | 3 | Patch 分块与轴顺序 |
| TODO-02 | `image_encoder.py` / `MultiHeadAttention.split_heads` | 2 | 多头拆分 |
| TODO-03 | `image_encoder.py` / `MultiHeadAttention.__call__` | 11 | Q/K/V、注意力分数、系数与输出 |
| TODO-04 | `image_encoder.py` / `TransformerBlock.__call__` | 8 | Norm、MLP 与两次残差 |
| TODO-05 | `image_encoder.py` / `ImageEncoder.embed` | 3 | Patch 投影、CLS 与位置 |
| TODO-06 | `image_encoder.py` / `ImageEncoder.__call__` | 7 | 图像编码与单位化 |
| TODO-07 | `text_encoder.py` / `TextEncoder.__call__` | 4 | 因果文本编码与 EOT 池化 |
| TODO-08 | `clip.py` / `CLIP.similarity` | 1 | 图文相似度 |
| TODO-09 | `clip.py` / `CLIP.contrastive_loss` | 6 | 对称 CLIP 目标函数 |

## 项目流程

首次查询时，系统对图库中的图像和文字分别编码并缓存特征。后续查询只编码新输入，用余弦相似度对另一种模态的候选排序，并展示前三名和全库分数图。图中红框表示本项目实现的部分，蓝框表示课程提供或复用的部分。

![NumPy CLIP 流程图，展示图库特征缓存、文字搜图、图片搜文及结果排序](images/clip-retrieval-flowchart.png)

## 环境与运行

使用 Python 3.9 或更新版本；仅需 NumPy 和 Pillow。无需 GPU。先安装依赖，再在本 README 所在目录运行命令：

```bash
python -m pip install -r requirements.txt
python -B test.py --check
python -B test.py --text "a person riding a bicycle"
python -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
python -B test.py --interactive
python -B test.py --text "a basketball player" --output results
```

直接运行 `python -B test.py` 会进入连续交互，输入 `q` 退出。文搜图返回最佳图片路径；图搜文返回最佳 caption 和 headline。学生版尚未完成时会以退出码 2 提示首个缺失步骤；填完后再运行完整检查。可以从其他目录用脚本的相对路径启动，模型和演示数据会按脚本位置查找；查询图片及 `--output` 路径按当前工作目录解释。

## 复用已完成的 P1 图像编码器

如果已经完成并通过 P1 检查，可将**自己完成的 P1 `image_encoder.py`** 与 P1 给定的 **`helpers.py`** 一起复制到本目录，覆盖对应文件。两版 P4 都已附带同一份给定 `helpers.py`，它是 P1 的数值辅助代码，供复用时直接导入。

`ImageEncoder(weights)`、`LayerNorm`、`TransformerBlock(weights, prefix, heads)` 及 `causal` 开关保持兼容。覆盖后继续使用本包完整的 `openclip.npz`，并运行 `python -B test.py --check`；P1 的仅图像参数文件不能替换它。保留本包 `text_encoder.py`、`clip.py` 和预处理/检查入口，继续完成 TODO-07 至 TODO-09。基础学生包仍保留原九组、45 处空位；复用自己已完成的 P1 是另一条完成图像部分的路径。

## 模型与文件

图像输入为 `[B,3,224,224]`，文本输入为 `[B,77]`；图像和文本各输出归一化的 `[B,512]`。使用现有完整微调权重，图像塔 12 层、宽度 768、12 个头；文本塔 12 层、宽度 512、8 个头。保留原有英文 Step 注释及尺寸约定，使用基础 NumPy 与 Python 完成题目。

- 六个原始 Python 模块：图像/文本预处理、图像/文本编码、CLIP 运算、检索与检查入口；另附给定 `helpers.py`，供复用完成的 P1 图像编码器。
- `openclip.npz`：原有完整图像与文本参数及 BPE merges，两版相同。不要用 P1 的仅图像权重替代。
- `requirements.txt`：NumPy、Pillow；其余依赖来自 Python 标准库。
- 根目录 `data.csv`：原始 20,000 条记录，字节不变；用于保留完整数据来源。
- `demo_data/data.csv`：按既有十条案例顺序抽取的完整源记录，包含原始文本、网址与图片 SHA-256。
- `demo_data/images/`、`cases.json`、`reference.npz`：完整的十案例本地运行材料，参考来自已有教师 FP32 文件。
- `SOURCE-MANIFEST.json`：每个文件的来源、SHA-256、复制/链接动作与有意改动。

本便携发放包只附十条演示的图片与运行材料；`test.py` 的外部 `--full-gallery` 模式已移除。根 CSV 保留 20,000 条原始记录，并不表示随包附带全部图片或全量候选特征。训练工程及大数据训练材料未附带；这里保留原推理与目标函数练习。

运行、检查均使用本地文件，无需联网。十个精选案例用于代码核对，不代表完整数据集准确率。请保留整个目录结构，并将 `openclip.npz` 与六个原始模块及 `helpers.py` 置于同一目录；`demo_data/` 不可拆走。数据恢复说明见 [demo_data/README.md](demo_data/README.md)。

## 完成与提交

依据每个空位旁的 Step 说明实现计算，并运行独立参考与十案例检查。记录运行方法、检查结果、主要维度变化及调试过程；保留原九组练习。评分、报告、展示及截止时间以课程已发布要求为准。

学生包不包含完整实现或逐步答案。

## 我的完成情况

- 已完成 TODO-01 至 TODO-09。
- 已通过图像、文本编码的教师 FP32 参考检查。
- 已通过对比损失检查。
- 已通过十个精选图文检索案例。

在 VS Code 的 PowerShell 终端中，使用项目虚拟环境运行检查：

```powershell
.\.venv\Scripts\python.exe -B test.py --check
```

本次运行中，图像和文本特征与教师 FP32 参考一致。对比损失约为 `1.2922e-05`，通过了有限且非负的检查。文字搜图和图片搜文各通过 5 个精选案例。

主要数组维度（`B` 为一次处理的样本数）：

| 过程 | 维度变化 |
| --- | --- |
| 图像编码 | 输入 `[B,3,224,224]` → 分块 `[B,49,3072]` → 含 CLS 的序列 `[B,50,768]` → 图像特征 `[B,512]` |
| 文本编码 | token 编号 `[B,77]` → 序列特征 `[B,77,512]` → 提取 EOT 位置并投影得到文本特征 `[B,512]` |
| 相似度 | `N` 张图的 `[N,512]` 特征乘以 `M` 条文本转置后的 `[512,M]` 特征，得到 `[N,M]` 个配对分数 |

调试记录：首次运行曾在 GELU 处遇到 `MemoryError`。排查确认 Python 是 64 位，Windows 的可用内存提交额度不足。遇到同样问题时，可以查看任务管理器「性能 → 内存」中的「已提交」，关闭暂时不用的程序后再运行检查。之后的完整检查通过了全部 10 个案例。

模型权重 openclip.npz 未上传到 GitHub。
运行前，请从课程原始项目包中取得该文件，
并放在与 clip.py、test.py 相同的目录下。

## Top-K 检索和分数图表

安装演示依赖：

```powershell
python -m pip install -r requirements-demo.txt
```

检索前三名并导出结果：

```powershell
python -B demo.py --text "a person riding a bicycle" --output results/top3-text
```

根据结果生成柱状图：

```powershell
python -B plot_results.py results/top3-text/results.json
```

输出图片为 `results/top3-text/scores.png`。
相似度用于比较候选结果，不表示正确率或概率。

### 文字搜图演示

输入 `a panda`，第一名是成都大熊猫繁育研究基地的一张熊猫照片，余弦相似度为 `0.7133`。

![熊猫图片检索的前三名余弦相似度](images/panda-scores.png)

### 图片搜文演示

将[熊猫照片](demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg)作为查询，在图库的 10 条已有描述中取前三名：

```powershell
.\.venv\Scripts\python.exe -B demo.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg" --output results/top3-image
```

第一名的描述为 “A panda relaxing at the Chengdu Research Base of Giant Panda Breeding.”，余弦相似度为 `0.8119`。导出目录中的 `01.txt` 保存了第一名的描述和文章标题，`results.json` 保存了前三名和对应分数。

## P1–P4 综合网页

在包含 `web_app.py` 的目录中打开 VS Code PowerShell 终端。先把课程权重 `openclip.npz` 放到此目录，再运行：

```powershell
# 安装网页服务和绘图依赖。
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt

# 启动本地服务。演示结束时按 Ctrl + C。
.\.venv\Scripts\python.exe -B -m uvicorn web_app:app --host 127.0.0.1 --port 8765
```

打开 [本地图文检索](http://127.0.0.1:8765)。

1. 选择「文字搜图」，输入 `a panda` 并点击「开始检索」。课程演示图库中，第一名是第 08 条熊猫照片，分数约为 `0.7133`。
2. 选择「图片搜文」，上传这张熊猫照片，也可以选择「使用熊猫示例」。第一名是第 08 条的熊猫描述，分数约为 `0.8119`。
3. 查询后查看前三名和全图库柱状图。图中的 `Row 08` 与卡片上的「图库 08」对应。

网页使用 FastAPI 和 Uvicorn。检索复用 P4 的图像编码器、文本编码器和相似度计算，Matplotlib 为图库的每条记录绘制一根分数柱。图库由本地图片及 JSON 描述组成。首次检索会计算每条记录的图像和文本特征，两组 NumPy 数组保存在服务进程内供后续查询使用。

如需自建图库，把图片和 JSON 清单放在同一图库目录，图片路径从清单所在目录算起。清单格式如下，`headline` 可省略，描述建议用英文：

```json
{
  "gallery": [
    {
      "image": "photos/panda.jpg",
      "caption": "A giant panda sitting beside bamboo.",
      "headline": "Panda at the zoo"
    }
  ]
}
```

启动前在同一终端执行 `$env:CLIP_GALLERY = "D:/my-gallery/gallery.json"`，将路径换成自己的清单。恢复课程演示图库时运行 `Remove-Item Env:CLIP_GALLERY`，再重启服务。

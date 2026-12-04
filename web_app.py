"""P1–P4 综合展示：用现有 NumPy CLIP 编码器搜索本地图文库。"""

import base64
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from clip import CLIP


ROOT = Path(__file__).resolve().parent
DEMO_GALLERY = ROOT / "demo_data" / "cases.json"
WEIGHTS = ROOT / "openclip.npz"
WEB_DIR = ROOT / "web"
MAX_UPLOAD = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000
TOP_K = 3


@dataclass(frozen=True)
class GalleryRow:
    number: int
    image: Path
    caption: str
    text: str
    headline: str

    def display(self):
        return {
            "row": self.number,
            "image_url": f"/gallery/{self.number}",
            "caption": self.caption,
            "headline": self.headline,
        }


class Gallery:
    def __init__(self, manifest):
        # JSON 记录保留原文和图片路径，图片路径相对于 JSON 文件。
        manifest = Path(manifest).resolve()
        self.is_demo = manifest == DEMO_GALLERY
        records = json.loads(manifest.read_text(encoding="utf-8-sig"))["gallery"]
        if not records:
            raise ValueError("图库至少需要一组图片和描述。")
        self.rows = []
        for number, record in enumerate(records, start=1):
            image = (manifest.parent / record["image"]).resolve()
            if not image.is_relative_to(manifest.parent) or not image.is_file():
                raise ValueError(f"图库第 {number} 条需要指向图库目录中的图片。")
            caption = record["caption"].strip()
            if not caption:
                raise ValueError(f"图库第 {number} 条的描述为空。")
            self.rows.append(
                GalleryRow(number, image, caption, record.get("text") or caption,
                           record.get("headline") or "")
            )

        self.index = None
        self.lock = Lock()

    def load_features(self):
        # 首次查询时计算并保存两组 [图库数量, 512] 特征。逐条编码降低内存峰值。
        if self.index is None:
            model = CLIP(WEIGHTS)
            image_features = np.concatenate([model.encode_image(row.image) for row in self.rows])
            text_features = np.concatenate([model.encode_text(row.text) for row in self.rows])
            self.index = model, image_features, text_features
        return self.index

    def search(self, kind, query):
        # 同一时间处理一次查询，避免重复加载权重或同时执行多次编码。
        with self.lock:
            model, image_features, text_features = self.load_features()
            if kind == "text":
                scores = model.similarity(image_features, model.encode_text(query))[:, 0]
            else:
                scores = model.similarity(model.encode_image(query), text_features)[0]

            order = [int(index) for index in model.rank(scores)]
            # 前三名用于展示，全量分数按图库行号用于画图。
            matches = [
                {**self.rows[index].display(), "score": float(scores[index])}
                for index in order[:TOP_K]
            ]
            return {
                "matches": matches,
                "count": len(self.rows),
                "chart_png": draw_chart(self.rows, scores, order[:TOP_K]),
            }


def draw_chart(rows, scores, top_indices):
    # 用 Agg 在后端直接生成 PNG。每条图库记录占一根柱，前三名突出显示。
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8.6, min(15, max(3.2, 1.0 + 0.32 * len(rows)))), layout="constrained")
    axes = figure.subplots()
    positions = list(range(len(rows)))
    colors = ["#08766b" if index in top_indices else "#a6b9c3" for index in positions]
    bars = axes.barh(positions, scores, height=0.65, color=colors)
    if len(rows) <= 25:
        axes.bar_label(bars, fmt="%.4f", padding=4, fontsize=9)
    ticks = positions[::max(1, (len(rows) + 24) // 25)]
    axes.set_yticks(ticks, labels=[f"Row {rows[index].number:02}" for index in ticks])
    axes.invert_yaxis()
    axes.set_xlim(-1.2, 1.2)
    axes.set_xticks([-1, -0.5, 0, 0.5, 1])
    axes.set_xlabel("Cosine similarity")
    axes.axvline(0, color="#69818a", linewidth=0.8)
    axes.grid(axis="x", color="#dde7ea")
    axes.set_axisbelow(True)
    axes.spines[["top", "right", "left"]].set_visible(False)
    buffer = io.BytesIO()
    FigureCanvasAgg(figure).print_png(buffer)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class TextQuery(BaseModel):
    text: str = Field(max_length=1000)


gallery = Gallery(os.environ.get("CLIP_GALLERY", DEMO_GALLERY))
app = FastAPI(title="NumPy CLIP 图文检索")
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/")
def home():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/gallery")
def gallery_info():
    previews = [7, 4, 6] if gallery.is_demo else list(range(min(3, len(gallery.rows))))
    return {
        "count": len(gallery.rows),
        "is_demo": gallery.is_demo,
        "preview": [gallery.rows[index].display() for index in previews],
    }


@app.get("/gallery/{row_number}")
def gallery_image(row_number: int):
    # 浏览器只传图库行号，服务端从已验证的图库记录取图片路径。
    if not 1 <= row_number <= len(gallery.rows):
        raise HTTPException(404, "找不到这张图库图片。")
    return FileResponse(gallery.rows[row_number - 1].image)


def perform_search(kind, query):
    if not WEIGHTS.is_file():
        raise HTTPException(503, "缺少 openclip.npz。请把课程权重放到项目根目录。")
    try:
        return gallery.search(kind, query)
    except MemoryError as error:
        raise HTTPException(503, "内存不足。关闭暂时不用的程序后，再试一次。") from error


@app.post("/api/search/text")
def search_text(query: TextQuery):
    text = query.text.strip()
    if not text:
        raise HTTPException(400, "请输入英文图片描述。")
    return perform_search("text", text)


@app.post("/api/search/image")
def search_image(file: UploadFile):
    # 上传仅用于本次检索。检查大小和图片内容之后才调用模型。
    contents = file.file.read(MAX_UPLOAD + 1)
    if len(contents) > MAX_UPLOAD:
        raise HTTPException(413, "图片大小不能超过 10 MB。")
    try:
        with Image.open(io.BytesIO(contents)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise HTTPException(400, "请选择 JPG、PNG 或 WebP 图片。")
            width, height = image.size
            resize_pixels = 224 * 224 * max(width, height) / min(width, height)
            if width * height > MAX_PIXELS or resize_pixels > MAX_PIXELS:
                raise HTTPException(400, "图片尺寸过大。请缩小后重试。")
            image.load()
    except (OSError, Image.DecompressionBombError, SyntaxError) as error:
        raise HTTPException(400, "无法读取这张图片。请换一张图片重试。") from error
    return perform_search("image", io.BytesIO(contents))

const byId = (name) => document.getElementById(name);
const form = byId("search-form");
const textMode = byId("text-mode");
const imageMode = byId("image-mode");
const textInput = byId("query-text");
const fileInput = byId("query-image");
const textExample = byId("text-example");
const imageExample = byId("image-example");
const queryPreview = byId("query-preview");
const searchButton = byId("search-button");
const searchStatus = byId("search-status");
const searchError = byId("search-error");

let mode = "text";
let sampleUrl = "";
let chosenSample = false;
let previewObjectUrl = "";
let indexReady = false;

function showError(message = "") {
  searchError.textContent = message;
  searchError.hidden = message === "";
}

function setMode(nextMode) {
  mode = nextMode;
  const isText = mode === "text";
  textMode.setAttribute("aria-pressed", isText);
  imageMode.setAttribute("aria-pressed", !isText);
  byId("text-fields").hidden = !isText;
  byId("image-fields").hidden = isText;
  showError();
}

function previewQuery(url) {
  if (previewObjectUrl) URL.revokeObjectURL(previewObjectUrl);
  previewObjectUrl = url.startsWith("blob:") ? url : "";
  queryPreview.hidden = !url;
  if (url) queryPreview.src = url;
  else queryPreview.removeAttribute("src");
}

function setBusy(busy) {
  for (const control of form.querySelectorAll("button, input, textarea")) {
    control.disabled = busy;
  }
  searchButton.textContent = busy ? "检索中…" : "开始检索";
  byId("results").setAttribute("aria-busy", busy);
}

function element(tag, className, text = "") {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}

function makeCard(row, rank) {
  const card = element("article", "match");
  const image = document.createElement("img");
  image.src = row.image_url;
  image.alt = "";
  const body = element("div", "match-body");
  const meta = element("div", "match-meta");
  const rowLabel = "图库 " + String(row.row).padStart(2, "0");
  meta.append(element("span", "", rank ? "#" + rank + " · " + rowLabel : rowLabel));
  if (rank) meta.append(element("span", "", "相似度 " + row.score.toFixed(4)));
  body.append(meta, element("p", "match-caption", row.caption));
  if (row.headline) body.append(element("p", "match-headline", row.headline));
  card.append(image, body);
  return card;
}

async function requestJSON(path, options) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : "检索失败，请在终端查看服务日志后重试。");
  }
  return data;
}

async function loadGallery() {
  try {
    const gallery = await requestJSON("/api/gallery");
    byId("gallery-count").textContent = gallery.count + " 组本地图文";
    byId("preview-cards").replaceChildren(...gallery.preview.map((row) => makeCard(row)));
    if (gallery.is_demo) {
      sampleUrl = gallery.preview[0].image_url;
      textExample.hidden = false;
      imageExample.hidden = false;
    }
  } catch {
    byId("gallery-count").textContent = "图库读取失败";
    showError("无法读取图库，请确认本地服务已启动。");
  }
}

textMode.addEventListener("click", () => setMode("text"));
imageMode.addEventListener("click", () => setMode("image"));
textExample.addEventListener("click", () => {
  textInput.value = "a panda";
  textInput.focus();
});

fileInput.addEventListener("change", () => {
  chosenSample = false;
  const file = fileInput.files[0];
  if (file && file.size > 10 * 1024 * 1024) {
    fileInput.value = "";
    previewQuery("");
    showError("图片大小不能超过 10 MB。");
    return;
  }
  showError();
  previewQuery(file ? URL.createObjectURL(file) : "");
});

imageExample.addEventListener("click", () => {
  fileInput.value = "";
  chosenSample = true;
  previewQuery(sampleUrl);
  showError();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const isText = mode === "text";
  const file = fileInput.files[0];
  const text = textInput.value.trim();
  if (isText && !text) {
    showError("请输入英文图片描述。");
    textInput.focus();
    return;
  }
  if (!isText && !file && !chosenSample) {
    showError("请选择一张查询图片。");
    fileInput.focus();
    return;
  }

  showError();
  setBusy(true);
  searchStatus.textContent = indexReady ? "正在匹配图库…" : "正在加载模型并计算图库特征，首次查询可能较慢…";
  try {
    let data;
    let queryLabel;
    if (isText) {
      data = await requestJSON("/api/search/text", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      queryLabel = "文字查询 · " + text;
    } else {
      const upload = new FormData();
      if (chosenSample) {
        const sample = await fetch(sampleUrl);
        if (!sample.ok) throw new Error("无法读取示例图片。");
        upload.append("file", await sample.blob(), "panda.jpg");
      } else {
        upload.append("file", file);
      }
      data = await requestJSON("/api/search/image", { method: "POST", body: upload });
      queryLabel = "图片查询 · " + (chosenSample ? "熊猫示例" : file.name);
    }

    byId("query-label").textContent = queryLabel;
    byId("match-cards").replaceChildren(...data.matches.map((row, index) => makeCard(row, index + 1)));
    byId("chart-summary").textContent = "全库 " + data.count + " 条 · 绿色标出前三名";
    byId("score-chart").src = "data:image/png;base64," + data.chart_png;
    byId("gallery-preview").hidden = true;
    byId("search-results").hidden = false;
    byId("chart-panel").hidden = false;
    searchStatus.textContent = "已找到 " + data.matches.length + " 条结果。";
    indexReady = true;
  } catch (failure) {
    showError(failure.message || "连接失败，请确认本地服务已启动。");
    searchStatus.textContent = "";
  } finally {
    setBusy(false);
  }
});

loadGallery();

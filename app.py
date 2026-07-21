# -*- coding: utf-8 -*-
"""Gradio 入口：连铸机故障知识库 RAG 系统。

统一流程：新问题/追问 → 三路检索(25) → cross-encoder 重排(Top 6) → LLM 回答。
"""
import os
import re
import sys
import time
from html import escape
from urllib.parse import quote


APP_TITLE = "工业智能助手"

DEMO_FOLLOWUP_SCRIPTS = {
    "二冷水压力异常应该怎么排查？": [
        ["会造成哪些现场影响？", "最严重的风险是什么？", "优先检查哪些回路？", "怎么快速排查？"],
        ["怎么解决最关键的问题？", "需要看哪些压力和流量信号？", "相关故障单元有哪些？", "怎样防止反复报警？"],
        ["还有别的处理方法吗？", "现场处理顺序怎么排？", "哪些情况需要停机处理？", "怎么确认已经恢复正常？"],
        ["日常巡检重点是什么？", "哪些参数需要长期监控？", "怎么预防再次发生？", "交接班要记录哪些信息？"],
    ],
    "结晶器出口厚度异常怎么处理？": [
        ["可能由哪些设备故障引起？", "对铸坯质量有什么影响？", "最需要优先排查什么？", "怎么处理比较稳妥？"],
        ["需要核对哪些传感器和参数？", "会不会和调宽系统有关？", "最严重的后果是什么？", "还有哪些相近故障？"],
        ["现场怎么验证处理有效？", "有没有其他调整方法？", "哪些信号最容易漏查？", "什么情况下需要降速处理？"],
        ["如何预防厚度异常反复出现？", "质量复盘要看哪些数据？", "需要跟踪哪些趋势？", "交接班怎么描述这个问题？"],
    ],
    "引锭头跟踪位置异常是什么问题？": [
        ["会影响哪些启动流程？", "最常见原因是什么？", "优先检查哪个信号？", "怎么排查？"],
        ["1号和2号引锭头要分开看吗？", "编码器或限位信号怎么确认？", "最严重会造成什么？", "怎么恢复跟踪位置？"],
        ["还有别的处理办法吗？", "如何判断是机械还是电气问题？", "需要检查哪些联锁？", "怎么确认位置恢复正常？"],
        ["如何避免再次丢位置？", "启动前需要确认哪些条件？", "维护点检重点是什么？", "交接班要提醒什么？"],
    ],
    "压缩空气总管压力异常会影响什么，怎么处理？": [
        ["会影响哪些设备动作？", "最严重的风险是什么？", "优先检查哪里？", "怎么处理？"],
        ["需要看哪些阀和压力信号？", "会关联仪表气故障吗？", "哪些故障单元可能一起出现？", "现场先做什么？"],
        ["有没有备用处理方案？", "怎么确认气源已经恢复？", "哪些情况要通知公辅？", "如何判断是泄漏还是供气不足？"],
        ["怎么预防压力波动？", "日常巡检看哪些点？", "需要长期监控哪些趋势？", "交接班要记录哪些异常？"],
    ],
    "塞棒相对位置异常会造成什么后果？": [
        ["会造成哪些浇铸风险？", "最严重的是哪个？", "优先排查什么？", "怎么解决？"],
        ["要检查哪些位置反馈信号？", "会不会影响液位控制？", "相关故障单元有哪些？", "现场处理顺序是什么？"],
        ["还有别的方法吗？", "怎么确认塞棒控制恢复正常？", "哪些情况需要降速或停浇？", "如何判断是机械卡阻还是信号问题？"],
        ["怎么预防再次异常？", "浇铸过程中重点观察什么？", "需要复核哪些控制参数？", "交接班要说明哪些风险？"],
    ],
    "内外弧扭矩差异常一般是什么原因？": [
        ["可能由哪些机械原因导致？", "会造成什么后果？", "最严重的风险是什么？", "怎么排查？"],
        ["优先检查哪些辊和传动部件？", "是否和液压或润滑有关？", "相关故障单元有哪些？", "怎么处理？"],
        ["还有别的排查方法吗？", "怎么判断是否已经消除？", "哪些参数需要持续观察？", "什么情况下需要停机检查？"],
        ["如何预防扭矩差再次异常？", "日常点检重点是什么？", "需要关注哪些趋势变化？", "交接班怎么记录处理结果？"],
    ],
}
DEMO_TOPIC_QUESTIONS = list(DEMO_FOLLOWUP_SCRIPTS.keys())

DEMO_INTERNAL_REWRITES = {
    ("结晶器出口厚度异常怎么处理？", "质量复盘要看哪些数据？"):
        "针对MD_出口_厚度异常，质量复盘要看哪些数据？",
    ("压缩空气总管压力异常会影响什么，怎么处理？", "交接班要记录哪些异常？"):
        "针对压缩空气_总管压力异常，交接班要记录哪些异常？",
    ("塞棒相对位置异常会造成什么后果？", "怎么预防再次异常？"):
        "针对浇铸位_塞棒_相对位置异常，怎么预防再次异常？",
    ("塞棒相对位置异常会造成什么后果？", "怎么解决？"):
        "针对浇铸位_塞棒_相对位置异常，怎么解决？",
}

_LOCAL_NO_PROXY_HOSTS = ("127.0.0.1", "localhost", "::1")


def _ensure_localhost_no_proxy():
    """Keep Gradio's localhost self-check away from system proxies."""
    for key in ("NO_PROXY", "no_proxy"):
        raw = os.environ.get(key, "")
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        existing = {p.lower() for p in parts}
        for host in _LOCAL_NO_PROXY_HOSTS:
            if host.lower() not in existing:
                parts.append(host)
        os.environ[key] = ",".join(parts)


_ensure_localhost_no_proxy()

# ============ 1. sys.path 配置 ============
# 项目根目录
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# libs 目录（trae-sandbox 环境兼容，config.py 也会处理）
_LIBS_DIR = os.path.join(_PROJECT_ROOT, "libs")
_IS_WINDOWS = os.name == "nt"
_USE_BUNDLED_LIBS = os.environ.get(
    "RAG_USE_BUNDLED_LIBS",
    "1" if _IS_WINDOWS else "0",
).lower() in {"1", "true", "yes", "on"}
if _USE_BUNDLED_LIBS and os.path.exists(_LIBS_DIR) and _LIBS_DIR not in sys.path:
    sys.path.insert(0, _LIBS_DIR)

# 补充 Python31314 site-packages（含 torch/sentence_transformers，conda 环境下使用）
_py31314_sp = os.environ.get(
    "RAG_EXTRA_SITE_PACKAGES",
    r"D:\CHT_SOFTWARE\Python31314\Lib\site-packages" if _IS_WINDOWS else "",
)
if os.path.exists(_py31314_sp) and _py31314_sp not in sys.path:
    sys.path.append(_py31314_sp)

# pywin32 路径修复（conda 环境缺 pywin32，借用 Python31314 的完整安装）
# 1) win32/lib → pywintypes.py loader
# 2) win32 → _win32sysloader.pyd
# 3) pywin32_system32 → pywintypes313.dll（DLL 搜索路径）
_py31314_win32_lib = os.path.join(_py31314_sp, "win32", "lib")
_py31314_win32 = os.path.join(_py31314_sp, "win32")
_py31314_sys32 = os.path.join(_py31314_sp, "pywin32_system32")
for _p in (_py31314_win32_lib, _py31314_win32) if _IS_WINDOWS else ():
    if os.path.exists(_p) and _p not in sys.path:
        sys.path.append(_p)
if os.path.exists(_py31314_sys32):
    try:
        os.add_dll_directory(_py31314_sys32)
    except (OSError, AttributeError):
        pass
    os.environ["PATH"] = _py31314_sys32 + os.pathsep + os.environ.get("PATH", "")

# ============ 2. 导入项目模块 ============
import gradio as gr

from src.config import (
    AUTO_REBUILD_INDEX,
    INDEX_MANIFEST_PATH,
    INDEX_DIR,
    QDRANT_PATH,
    QDRANT_COLLECTION,
    GRADIO_SERVER_NAME,
    GRADIO_SERVER_PORT,
    GRADIO_SHARE,
)
from src.indexer import build_all, get_index_staleness, load_index_manifest
from src.rag_pipeline import RAGPipeline
from src.reranker import warmup_reranker


EMBEDDING_GIF_REL_DIR = os.path.join("deliverables", "embedding_demo", "questions", "vector_v4")
EMBEDDING_GIF_DIR = os.path.join(_PROJECT_ROOT, EMBEDDING_GIF_REL_DIR)
EMBEDDING_GIF_BASE_FILE = "embedding_recall_q00_document_embeddings_base.svg"
EMBEDDING_GIF_OPTIONS = [
    ("二冷水压力异常应该怎么排查？", "embedding_recall_q01_secondary_cooling_water_pressure.svg"),
    ("引锭头跟踪位置异常是什么问题？", "embedding_recall_q03_dummy_bar_tracking_position.svg"),
    ("压缩空气总管压力异常会影响什么，怎么处理？", "embedding_recall_q04_compressed_air_header_pressure.svg"),
    ("塞棒相对位置异常会造成什么后果？", "embedding_recall_q05_stopper_relative_position.svg"),
    ("结晶器出口厚度异常怎么处理？", "embedding_recall_q02_mold_exit_thickness.svg"),
    ("内外弧扭矩差异常一般是什么原因？", "embedding_recall_q06_inner_outer_arc_torque_difference.svg"),
]


APP_CSS = """
body, .gradio-container {
  font-family: "Microsoft YaHei", "Segoe UI", Arial, sans-serif !important;
  background: #f7f8fa;
  color: #263238;
}
.app-shell {
  max-width: 1480px;
  margin: 0 auto;
  padding: 14px 18px 18px;
}
.topbar {
  align-items: center !important;
  gap: 12px;
  margin-bottom: 18px;
}
.app-title h1 {
  margin: 0;
  font-size: 24px;
  font-weight: 650;
  letter-spacing: 0;
  color: #1f2d2b;
}
.animation-open-btn {
  max-width: 260px;
  min-width: 260px;
  margin-top: 24px;
  margin-right: 6px;
}
.animation-open-btn button {
  min-height: 54px !important;
  border-radius: 6px !important;
  border: 1px solid #2f6f65 !important;
  background: #ffffff !important;
  color: #285c51 !important;
  font-size: 24px !important;
  font-weight: 650 !important;
  box-shadow: none !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  text-align: center !important;
}
.animation-open-btn button:hover {
  background: #eef6f3 !important;
}
.main-left, .evidence-pane {
  min-width: 0;
}
.chat-card, .followup-card, .demo-card, .input-card, .side-section {
  border: 1px solid #dfe5e3;
  border-radius: 8px;
  background: #ffffff;
}
.chat-card, .followup-card, .demo-card, .input-card {
  padding: 10px;
}
.chat-card {
  min-height: 0;
}
.followup-card, .demo-card, .input-card {
  margin-top: 10px;
}
.user-question-accordion {
  margin-top: 10px;
}
.side-section {
  padding: 12px;
}
.section-title {
  margin: 2px 0 8px;
  font-size: 13px;
  font-weight: 650;
  color: #33423f;
}
.helper-label {
  margin: 8px 0 10px;
  font-size: 14px;
  font-weight: 650;
  color: #1f2d2b;
}
.suggest-row button, .demo-row button {
  min-height: 32px !important;
  border-radius: 16px !important;
  border: 1px solid #d6dedb !important;
  background: #ffffff !important;
  color: #33423f !important;
  font-size: 13px !important;
  font-weight: 500 !important;
  box-shadow: none !important;
}
.suggest-hint {
  margin: 0 0 8px;
  padding: 0;
  border: 0;
  border-radius: 0;
  background: transparent;
  color: #53615d;
  font-size: 13px;
}
.suggest-row {
  margin: 0;
  padding: 0;
  border: 0;
  border-radius: 0;
  background: transparent;
}
.suggest-row button {
  background: #eef6f3 !important;
  border-color: #c7ddd5 !important;
  color: #285c51 !important;
}
.demo-row button:hover, .suggest-row button:hover {
  border-color: #2f6f65 !important;
  color: #204f48 !important;
}
.send-row {
  align-items: center !important;
  gap: 12px;
}
.send-row textarea {
  font-size: 14px !important;
  min-height: 44px !important;
  height: 44px !important;
  line-height: 22px !important;
  padding: 10px 12px !important;
}
.send-row button {
  border-radius: 6px !important;
  min-height: 44px !important;
  height: 44px !important;
  margin-top: 0 !important;
  align-self: center !important;
}
.process-panel {
  border: 0;
  border-radius: 0;
  background: transparent;
  padding: 0;
}
.status-head {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  align-items: center;
  margin-bottom: 10px;
}
.status-title {
  font-size: 13px;
  font-weight: 650;
  color: #33423f;
}
.status-current {
  padding: 3px 8px;
  border-radius: 999px;
  background: #eef6f3;
  color: #2f6f65;
  font-size: 12px;
  font-weight: 650;
}
.status-steps {
  display: grid;
  grid-template-columns: 1fr;
  gap: 6px;
}
.status-step {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
  color: #7a8581;
}
.status-dot {
  width: 8px;
  height: 8px;
  border-radius: 99px;
  background: #cfd8d5;
}
.status-step.done {
  color: #2f6f65;
}
.status-step.done .status-dot {
  background: #2f6f65;
}
.status-step.active {
  color: #9a5a00;
  font-weight: 650;
}
.status-step.active .status-dot {
  background: #c77700;
}
.debug-meta {
  padding: 11px 12px;
  border: 1px solid #dfe5e3;
  border-radius: 8px;
  background: #ffffff;
  color: #40504c;
  font-size: 12px;
  line-height: 1.7;
}
.empty-evidence {
  padding: 18px 10px;
  color: #7a8581;
  text-align: center;
  font-size: 13px;
}
.debug-table {
  width: 100%;
  border-collapse: separate;
  border-spacing: 0;
  font-size: 12px;
  color: #34423f;
}
.debug-table th {
  position: sticky;
  top: 0;
  z-index: 1;
  background: #f1f4f3;
  color: #33423f;
  font-weight: 650;
  text-align: left;
}
.debug-table th, .debug-table td {
  border-bottom: 1px solid #e5ebe8;
  padding: 7px 6px;
  vertical-align: top;
}
.debug-rank {
  color: #68736f;
  text-align: center;
  white-space: nowrap;
}
.debug-score {
  color: #9a5a00;
  text-align: left;
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
}
.route-badge {
  display: inline-block;
  min-width: 28px;
  padding: 2px 6px;
  border-radius: 999px;
  background: #eef6f3;
  color: #2f6f65;
  text-align: center;
  font-weight: 650;
}
.top-hit {
  background: #fbf8ef;
}
.legend {
  margin-top: 8px;
  color: #7a8581;
  font-size: 11px;
  line-height: 1.6;
}
button {
  border-radius: 6px !important;
}
.animation-overlay {
  position: fixed !important;
  inset: 0;
  z-index: 9999;
  padding: 32px 24px;
  background: rgba(31, 45, 43, 0.35);
}
.animation-modal {
  max-width: 1180px;
  max-height: calc(100vh - 64px);
  margin: 0 auto;
  padding: 14px;
  border: 1px solid #dfe5e3;
  border-radius: 8px;
  background: #ffffff;
  box-shadow: 0 18px 44px rgba(19, 33, 30, 0.2);
  overflow: auto;
}
.animation-modal-head {
  align-items: center !important;
  gap: 12px;
  padding-bottom: 10px;
  border-bottom: 1px solid #e5ebe8;
}
.animation-modal-title h3 {
  margin: 0;
  color: #1f2d2b;
  font-size: 18px;
  font-weight: 650;
}
.animation-close-btn {
  max-width: 72px;
  min-width: 72px;
}
.animation-close-btn button {
  min-height: 32px !important;
  background: #ffffff !important;
  border: 1px solid #d6dedb !important;
  color: #33423f !important;
  box-shadow: none !important;
}
.animation-body {
  gap: 14px;
  padding-top: 12px;
}
.embedding-gif-wrap {
  display: flex;
  align-items: center;
  justify-content: center;
  min-height: 560px;
  border: 1px solid #dfe5e3;
  border-radius: 8px;
  background: #f4f6f5;
  overflow: hidden;
  touch-action: none;
  cursor: grab;
  user-select: none;
}
.embedding-gif {
  display: block;
  width: min(100%, 960px);
  height: min(68vh, 660px);
  border: 0;
  background: transparent;
  cursor: grab;
  transform-origin: center center;
  transition: transform 120ms ease-out;
  will-change: transform;
  user-select: none;
  -webkit-user-drag: none;
}
.animation-zoom-row {
  justify-content: center;
  gap: 10px;
  margin-top: 10px;
}
.animation-zoom-row button {
  max-width: 96px !important;
  min-height: 32px !important;
  border-radius: 6px !important;
  border: 1px solid #d6dedb !important;
  background: #ffffff !important;
  color: #33423f !important;
  font-size: 13px !important;
  font-weight: 650 !important;
  box-shadow: none !important;
}
.animation-zoom-row button:hover {
  border-color: #2f6f65 !important;
  background: #eef6f3 !important;
  color: #204f48 !important;
}
.embedding-missing {
  padding: 28px;
  color: #7a8581;
  font-size: 14px;
}
.animation-menu {
  min-width: 250px;
}
.animation-menu-title {
  margin: 2px 0 10px;
  font-size: 13px;
  font-weight: 650;
  color: #33423f;
}
.animation-menu button {
  width: 100% !important;
  min-height: 38px !important;
  margin-bottom: 8px !important;
  border-radius: 6px !important;
  border: 1px solid #d6dedb !important;
  background: #ffffff !important;
  color: #33423f !important;
  font-size: 13px !important;
  font-weight: 500 !important;
  text-align: left !important;
  box-shadow: none !important;
  white-space: normal !important;
}
.animation-menu button:hover {
  border-color: #2f6f65 !important;
  background: #eef6f3 !important;
  color: #204f48 !important;
}
"""

APP_HEAD = """
<script>
(function() {
  var scale = 1;
  var offsetX = 0;
  var offsetY = 0;
  var lastSrc = "";
  var dragging = false;
  var dragStartX = 0;
  var dragStartY = 0;
  var dragOriginX = 0;
  var dragOriginY = 0;
  var dragWrap = null;

  function image() {
    return document.querySelector(".embedding-gif");
  }

  function applyTransform() {
    document.querySelectorAll(".embedding-gif").forEach(function(img) {
      img.style.transform = "translate(" + offsetX + "px, " + offsetY + "px) scale(" + scale + ")";
      img.style.cursor = dragging ? "grabbing" : "grab";
    });
    document.querySelectorAll(".embedding-gif-wrap").forEach(function(wrap) {
      wrap.style.cursor = dragging ? "grabbing" : "grab";
    });
  }

  function applyScale(nextScale) {
    scale = Math.max(0.5, Math.min(4, Math.round(nextScale * 100) / 100));
    applyTransform();
  }

  function resetView() {
    scale = 1;
    offsetX = 0;
    offsetY = 0;
    applyTransform();
  }

  window.embeddingGifZoomIn = function() {
    var img = image();
    if (img && img.contentWindow && typeof img.contentWindow.embeddingVectorZoomIn === "function") {
      img.contentWindow.embeddingVectorZoomIn();
    }
  };

  window.embeddingGifZoomOut = function() {
    var img = image();
    if (img && img.contentWindow && typeof img.contentWindow.embeddingVectorZoomOut === "function") {
      img.contentWindow.embeddingVectorZoomOut();
    }
  };

  window.embeddingGifZoomReset = function() {
    var img = image();
    if (img && img.contentWindow && typeof img.contentWindow.embeddingVectorZoomReset === "function") {
      img.contentWindow.embeddingVectorZoomReset();
    }
  };

  document.addEventListener("wheel", function(event) {
    var target = event.target;
    var wrap = target && target.closest ? target.closest(".embedding-gif-wrap") : null;
    if (!wrap || !wrap.querySelector(".embedding-gif")) {
      return;
    }
    event.preventDefault();
    event.stopPropagation();
    applyScale(scale + (event.deltaY < 0 ? 0.2 : -0.2));
  }, { passive: false, capture: true });

  document.addEventListener("mousedown", function(event) {
    var target = event.target;
    var wrap = target && target.closest ? target.closest(".embedding-gif-wrap") : null;
    if (!wrap || !wrap.querySelector(".embedding-gif") || event.button !== 0) {
      return;
    }
    event.preventDefault();
    dragging = true;
    dragWrap = wrap;
    dragStartX = event.clientX;
    dragStartY = event.clientY;
    dragOriginX = offsetX;
    dragOriginY = offsetY;
    applyTransform();
  }, true);

  document.addEventListener("mousemove", function(event) {
    if (!dragging || !dragWrap) {
      return;
    }
    event.preventDefault();
    offsetX = dragOriginX + event.clientX - dragStartX;
    offsetY = dragOriginY + event.clientY - dragStartY;
    applyTransform();
  }, true);

  document.addEventListener("mouseup", function() {
    if (!dragging) {
      return;
    }
    dragging = false;
    dragWrap = null;
    applyTransform();
  }, true);

  document.addEventListener("dblclick", function(event) {
    var target = event.target;
    var wrap = target && target.closest ? target.closest(".embedding-gif-wrap") : null;
    if (wrap && wrap.querySelector(".embedding-gif")) {
      event.preventDefault();
      resetView();
    }
  }, true);

  setInterval(function() {
    var img = image();
    var source = img ? (img.data || img.src || "") : "";
    if (img && source !== lastSrc) {
      lastSrc = source;
      resetView();
    }
  }, 300);
})();
</script>
"""


# ============ 3. Gradio 6.x 多模态内容处理工具函数 ============

def _extract_text(content) -> str:
    """从 Gradio 6.x 多模态 content 中提取纯文本。

    支持格式：
      - 纯字符串: "hello"
      - 列表格式: [("text", "hello"), {"type": "text", "text": "world"}]
      - Message 对象: 含 .text / .content 属性
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(item.get("text") or item.get("content") or "")
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                # ("text", "实际内容") 形式
                if item[0] in ("text", "content"):
                    parts.append(item[1])
                else:
                    parts.append(str(item[1]))
            elif hasattr(item, "text"):
                parts.append(getattr(item, "text", ""))
            elif hasattr(item, "content"):
                parts.append(getattr(item, "content", ""))
        return "".join(parts)
    if isinstance(content, dict):
        return content.get("text") or content.get("content") or ""
    if hasattr(content, "text"):
        return getattr(content, "text", "")
    if hasattr(content, "content"):
        return getattr(content, "content", "")
    return str(content)


def _get_msg_text(message) -> str:
    """从 Gradio Chatbot 消息对象/字典中提取 role 与 text。"""
    if isinstance(message, dict):
        return _extract_text(message.get("content"))
    if hasattr(message, "content"):
        return _extract_text(getattr(message, "content"))
    return _extract_text(message)


def _embedding_gif_file_url(filename: str) -> tuple[str, str]:
    """Return a portable Gradio file URL and absolute path for an embedding GIF."""
    filename = os.path.basename(filename)
    path = os.path.abspath(os.path.join(EMBEDDING_GIF_DIR, filename))
    if not os.path.exists(path):
        return "", path
    rel_path = os.path.join(EMBEDDING_GIF_REL_DIR, filename).replace("\\", "/")
    return f"/gradio_api/file={quote(rel_path, safe='/')}", path


def _format_embedding_gif_html(filename: str = EMBEDDING_GIF_BASE_FILE) -> str:
    """Render the embedding demo GIF in a stable img tag."""
    src, path = _embedding_gif_file_url(filename)
    if not src:
        return (
            '<div class="embedding-gif-wrap">'
            f'<div class="embedding-missing">未找到演示动画文件：{escape(path)}</div>'
            '</div>'
        )
    alt = filename.rsplit(".", 1)[0]
    return (
        '<div class="embedding-gif-wrap">'
        f'<object class="embedding-gif" data="{escape(src, quote=True)}" '
        f'type="image/svg+xml" aria-label="{escape(alt, quote=True)}">'
        f'<span class="embedding-missing">无法加载演示动画：{escape(alt)}</span>'
        '</object>'
        '</div>'
    )


def open_embedding_demo():
    """Show the embedding animation modal with the base diagram."""
    return gr.update(visible=True), _format_embedding_gif_html()


def close_embedding_demo():
    """Hide the embedding animation modal."""
    return gr.update(visible=False)


def select_embedding_demo(filename: str):
    """Switch the animation shown in the modal."""
    return _format_embedding_gif_html(filename)


# ============ 4. RAG Pipeline 初始化 ============

_pipeline: RAGPipeline = None


def _get_pipeline() -> RAGPipeline:
    """懒加载 RAG Pipeline。"""
    global _pipeline
    if _pipeline is None:
        print("初始化 RAG Pipeline...")
        _pipeline = RAGPipeline()
        print("Pipeline 就绪！")
    return _pipeline


STATUS_STEPS = [
    ("rewrite", "理解问题"),
    ("classify", "判断类型"),
    ("retrieve", "初步查询"),
    ("rerank", "精选查询"),
    ("generate", "生成答案"),
]


def _friendly_status_label(step: str, label: str) -> str:
    """把流程中的内部技术状态转成客户能理解的短文案。"""
    if label in {"等待提问", "准备处理", "处理中", "完成", "处理失败"}:
        return label
    if step == "context":
        return "沿用上轮结果"
    return {
        "rewrite": "理解问题",
        "classify": "判断类型",
        "retrieve": "初步查询",
        "rerank": "精选查询",
        "generate": "生成答案",
    }.get(step, label)


def _format_process_html(step: str = "idle", label: str = "等待提问") -> str:
    """格式化状态栏。"""
    label = _friendly_status_label(step, label)
    order = {name: i for i, (name, _) in enumerate(STATUS_STEPS)}
    if step == "context":
        active_idx = order["rewrite"]
    elif step == "done":
        active_idx = len(STATUS_STEPS)
    else:
        active_idx = order.get(step, -1)

    rows = []
    for idx, (name, text) in enumerate(STATUS_STEPS):
        cls = ""
        if step == "done" or (active_idx >= 0 and idx < active_idx):
            cls = "done"
        if name == step or (step == "context" and name == "rewrite"):
            cls = "active"
        rows.append(
            f'<div class="status-step {cls}">'
            f'<span class="status-dot"></span><span>{text}</span></div>'
        )

    return (
        '<div class="process-panel">'
        '<div class="status-head">'
        '<span class="status-title">处理进度</span>'
        f'<span class="status-current">{escape(label)}</span>'
        '</div>'
        f'<div class="status-steps">{"".join(rows)}</div>'
        '</div>'
    )


def _empty_panel(text: str) -> str:
    return f'<div class="empty-evidence">{escape(text)}</div>'


def _format_meta_html(debug: dict) -> str:
    if not debug:
        return _empty_panel("提交问题后显示本轮查询信息")

    stage_label = "追问" if debug.get("stage") == "follow_up" else "新问题"
    entities = debug.get("entities") or {}
    entity_parts = []
    if entities.get("fault_code"):
        entity_parts.append(f"故障单元：{escape(str(entities['fault_code']))}")
    if entities.get("area"):
        entity_parts.append(f"区域：{escape(str(entities['area']))}")
    if entities.get("component"):
        entity_parts.append(f"组件：{escape(str(entities['component']))}")
    entity_text = "；".join(entity_parts) if entity_parts else "未提取到结构化实体"

    lines = [
        f"<b>问题阶段：</b>{stage_label}",
        f"<b>识别意图：</b>{escape(str(debug.get('intent') or '-'))}",
        f"<b>实体识别：</b>{entity_text}",
    ]
    if debug.get("rewritten_query"):
        lines.append(f"<b>改写查询：</b>{escape(str(debug['rewritten_query']))}")
    if debug.get("context_topic"):
        lines.append(f"<b>上下文主题：</b>{escape(str(debug['context_topic']))}")
    if debug.get("current_focus_title"):
        lines.append(f"<b>当前聚焦：</b>{escape(str(debug['current_focus_title']))}")
    if debug.get("used_previous_candidates"):
        lines.append("<b>追问依据：</b>使用上一轮候选结果")
    if debug.get("llm_calls_estimate"):
        lines.append(f"<b>本轮大模型调用：</b>约 {debug['llm_calls_estimate']} 次")

    return '<div class="debug-meta">' + "<br>".join(lines) + "</div>"


def _format_source_label(source: str) -> str:
    """展示内部召回路径缩写。"""
    raw = str(source or "-")
    return raw


def _format_rerank_html(debug: dict) -> str:
    rows = (debug or {}).get("reranked_6") or []
    if not rows:
        return _empty_panel("回答生成后显示最相关的参考结果")

    body = []
    for row in rows:
        body.append(
            "<tr>"
            f'<td class="debug-rank">{row.get("rank", "")}</td>'
            f'<td>{escape(str(row.get("title", "")))}</td>'
            f'<td class="debug-score">{float(row.get("rerank_score", 0.0)):.4f}</td>'
            f'<td><span class="route-badge">{escape(_format_source_label(row.get("source", "-")))}</span></td>'
            "</tr>"
        )
    return (
        '<table class="debug-table"><thead><tr>'
        '<th style="width:34px">#</th><th>元数据</th>'
        '<th style="width:72px">分数</th>'
        '<th style="width:82px">命中方式</th></tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table>'
    )


def _format_fused_html(debug: dict) -> str:
    rows = (debug or {}).get("fused_25") or []
    if not rows:
        return _empty_panel("提交问题后显示初步查询命中")

    body = []
    for row in rows:
        tr_cls = "top-hit" if row.get("in_top6") else ""
        body.append(
            f'<tr class="{tr_cls}">'
            f'<td class="debug-rank">{row.get("rank", "")}</td>'
            f'<td>{escape(str(row.get("title", "")))}</td>'
            f'<td class="debug-score">{float(row.get("score", 0.0)):.4f}</td>'
            f'<td><span class="route-badge">{escape(_format_source_label(row.get("source", "-")))}</span></td>'
            "</tr>"
        )
    return (
        '<table class="debug-table"><thead><tr>'
        '<th style="width:48px">#</th><th>元数据</th>'
        '<th style="width:72px">分数</th><th style="width:82px">命中方式</th>'
        f'</tr></thead><tbody>{"".join(body)}</tbody></table>'
    )


def _followup_updates(suggestions=None):
    suggestions = suggestions or []
    updates = []
    for i in range(4):
        if i < len(suggestions) and suggestions[i]:
            updates.append(gr.update(value=suggestions[i], visible=True))
        else:
            updates.append(gr.update(value="", visible=False))
    return updates


def _followup_box_update(suggestions=None):
    return gr.update(visible=bool(suggestions))


def _followup_hint_update(suggestions=None):
    if suggestions:
        return gr.update(
            value=(
                '<div class="suggest-hint">'
                '<div>您可以继续追问：</div>'
                '</div>'
            ),
            visible=True,
        )
    return gr.update(value="", visible=False)


def _followup_row_update(suggestions=None):
    return gr.update(visible=bool(suggestions))


def _evidence_outputs(debug: dict):
    return _format_rerank_html(debug), _format_fused_html(debug)


def _normalize_demo_text(text: str) -> str:
    return re.sub(r"[\s，,。？?！!：:；;]+", "", text or "")


_DEMO_TOPIC_BY_NORMALIZED = {
    _normalize_demo_text(question): question
    for question in DEMO_TOPIC_QUESTIONS
}


def _canonical_demo_topic(text: str):
    return _DEMO_TOPIC_BY_NORMALIZED.get(_normalize_demo_text(text))


def demo_internal_query(topic: str, question: str) -> str:
    """Return fixed-demo internal query rewrite; empty string means no rewrite."""
    topic = _canonical_demo_topic(topic) or (topic or "")
    question = (question or "").strip()
    return DEMO_INTERNAL_REWRITES.get((topic, question), "")


def _blank_demo_follow_state():
    return {"topic": "", "next_round": 0, "pending_internal_query": ""}


def _demo_follow_state(topic: str = "", next_round: int = 0, pending_internal_query: str = ""):
    return {
        "topic": topic or "",
        "next_round": int(next_round or 0),
        "pending_internal_query": pending_internal_query or "",
    }


def _script_suggestions_after_answer(user_text: str, demo_state: dict, fallback_suggestions):
    """优先返回固定演示脚本追问；不命中时回退动态推荐。"""
    fallback_suggestions = fallback_suggestions or []
    topic = _canonical_demo_topic(user_text)
    if topic:
        rounds = DEMO_FOLLOWUP_SCRIPTS[topic]
        return rounds[0], _demo_follow_state(topic, 1)

    state = demo_state or {}
    topic = state.get("topic") or ""
    rounds = DEMO_FOLLOWUP_SCRIPTS.get(topic)
    if not rounds:
        return fallback_suggestions, _blank_demo_follow_state()

    next_round = int(state.get("next_round") or 0)
    previous_round = next_round - 1
    if previous_round < 0 or previous_round >= len(rounds):
        return fallback_suggestions, _blank_demo_follow_state()

    # 只有点击当前展示的固定追问按钮，才继续推进固定脚本。
    if user_text not in rounds[previous_round]:
        return fallback_suggestions, _blank_demo_follow_state()

    if next_round < len(rounds):
        return rounds[next_round], _demo_follow_state(topic, next_round + 1)

    return fallback_suggestions, _blank_demo_follow_state()


# ============ 5. 对话回调函数 ============

def user_submit(user_text: str, history, demo_state=None):
    """用户提交：把用户消息追加到历史，清空输入框。"""
    demo_state = demo_state or _blank_demo_follow_state()
    user_text = (user_text or "").strip()
    if not user_text:
        return (
            "",
            history or [],
            _format_process_html(),
            _format_rerank_html(None),
            _format_fused_html(None),
            _followup_box_update(),
            _followup_hint_update(),
            _followup_row_update(),
            *_followup_updates(),
            demo_state,
        )
    history = history or []
    history.append({"role": "user", "content": user_text})
    return (
        "",
        history,
        _format_process_html("classify", "准备处理"),
        _format_rerank_html(None),
        _format_fused_html(None),
        _followup_box_update(),
        _followup_hint_update(),
        _followup_row_update(),
        *_followup_updates(),
        demo_state,
    )


def fill_input(question: str):
    """用户问题按钮只填入输入框，不自动提交。"""
    return question


def bot_respond(history, demo_state=None):
    """机器人响应：流式调用 RAG Pipeline，同时返回状态和检索详情。"""
    demo_state = demo_state or _blank_demo_follow_state()
    if not history:
        yield (
            history,
            _format_process_html(),
            _format_rerank_html(None),
            _format_fused_html(None),
            _followup_box_update(),
            _followup_hint_update(),
            _followup_row_update(),
            *_followup_updates(),
            demo_state,
        )
        return

    last_user_msg = history[-1]
    user_text = _get_msg_text(last_user_msg)
    if not user_text.strip():
        yield (
            history,
            _format_process_html(),
            _format_rerank_html(None),
            _format_fused_html(None),
            _followup_box_update(),
            _followup_hint_update(),
            _followup_row_update(),
            *_followup_updates(),
            demo_state,
        )
        return

    rag_query = (demo_state.get("pending_internal_query") or "").strip() or user_text
    demo_state = dict(demo_state)
    demo_state["pending_internal_query"] = ""

    history = history or []
    history.append({"role": "assistant", "content": ""})
    process_html = _format_process_html("classify", "准备处理")
    rerank_html, fused_html = _evidence_outputs(None)
    followup_box = _followup_box_update()
    followup_hint = _followup_hint_update()
    followup_row = _followup_row_update()
    debug_info = None
    answer_text = ""

    yield (
        history,
        process_html,
        rerank_html,
        fused_html,
        followup_box,
        followup_hint,
        followup_row,
        *_followup_updates(),
        demo_state,
    )

    try:
        pipeline = _get_pipeline()
        for event in pipeline.answer_events(rag_query):
            etype = event.get("type")
            if etype == "status":
                process_html = _format_process_html(
                    event.get("step", "classify"),
                    event.get("label", "处理中"),
                )
            elif etype == "debug":
                debug_info = event.get("debug")
                rerank_html, fused_html = _evidence_outputs(debug_info)
            elif etype == "delta":
                answer_text += event.get("text", "")
                history[-1]["content"] = answer_text
            elif etype == "done":
                answer_text = event.get("answer") or answer_text
                history[-1]["content"] = answer_text
                debug_info = event.get("debug") or debug_info
                rerank_html, fused_html = _evidence_outputs(debug_info)
                process_html = _format_process_html("done", "完成")

            yield (
                history,
                process_html,
                rerank_html,
                fused_html,
                followup_box,
                followup_hint,
                followup_row,
                *_followup_updates(),
                demo_state,
            )

        dynamic_suggestions = pipeline.suggest_followups()
        suggestions, demo_state = _script_suggestions_after_answer(
            user_text,
            demo_state,
            dynamic_suggestions,
        )
        followup_box = _followup_box_update(suggestions)
        followup_hint = _followup_hint_update(suggestions)
        followup_row = _followup_row_update(suggestions)
    except Exception as e:
        import traceback
        _write_error_log(f"处理问题失败: {user_text}\n{traceback.format_exc()}")
        history[-1]["content"] = "处理时遇到问题。请检查索引、模型或 API 配置后重试。"
        process_html = _format_process_html("done", "处理失败")
        suggestions = []
        followup_box = _followup_box_update()
        followup_hint = _followup_hint_update()
        followup_row = _followup_row_update()

    yield (
        history,
        process_html,
        rerank_html,
        fused_html,
        followup_box,
        followup_hint,
        followup_row,
        *_followup_updates(suggestions),
        demo_state,
    )


def _format_debug_html(debug: dict) -> str:
    """将检索详情格式化为 HTML（右栏展示）。"""
    if debug is None:
        return '<div style="color:#7b8794;padding:18px;text-align:center;">提交问题后，可在这里查看召回与重排证据</div>'

    # 元信息
    stage_label = "追问" if debug["stage"] == "follow_up" else "新问题"
    ent = debug["entities"]
    ent_parts = []
    if ent.get("fault_code"):
        ent_parts.append(f"故障码=<b>{ent['fault_code']}</b>")
    if ent.get("area"):
        ent_parts.append(f"区域=<b>{ent['area']}</b>")
    if ent.get("component"):
        ent_parts.append(f"组件=<b>{ent['component']}</b>")
    ent_str = " | ".join(ent_parts) if ent_parts else "无（纯自然语言）"

    header = f"""
    <div class="debug-meta">
      <b>阶段</b>: {stage_label} |
      <b>意图</b>: {debug['intent']} |
      <b>实体</b>: {ent_str}
    """
    if debug.get("rewritten_query"):
        header += f"<br><b>改写查询</b>: <span style='color:#666'>{debug['rewritten_query']}</span>"
    if debug.get("context_topic"):
        header += f"<br><b>上下文主题</b>: <span style='color:#666'>{debug['context_topic']}</span>"
    if debug.get("current_focus_title"):
        header += f"<br><b>当前聚焦故障</b>: <span style='color:#666'>{debug['current_focus_title']}</span>"
    if debug.get("used_previous_candidates"):
        header += "<br><b>追问依据</b>: <span style='color:#1f7a4d'>使用上一轮候选结果</span>"
    header += "</div>"

    # 精排 Top 6 表格（放在上面更醒目）
    rerank_rows = ""
    for r in debug["reranked_6"]:
        source = r.get("source") or "-"
        path_color = {"A": "#4CAF50", "B": "#FF9800", "C": "#2196F3"}.get(source[0], "#64748b")
        rerank_rows += (
            f"<tr>"
            f"<td style='text-align:center'>{r['rank']}</td>"
            f"<td style='font-size:12px'>{r['title']}</td>"
            f"<td style='text-align:left;color:#d32f2f;font-weight:bold'>{r['rerank_score']:.4f}</td>"
            f"<td style='text-align:center'><span style='color:{path_color};font-weight:bold'>{_format_source_label(source)}</span></td>"
            f"</tr>"
        )

    rerank_table = f"""
    <div style="margin-bottom:16px">
      <div style="font-weight:bold;color:#33423f;margin-bottom:6px">精选参考结果</div>
      <table class="debug-table">
        <thead><tr>
          <th style="width:30px">#</th>
          <th style="text-align:left">元数据</th>
          <th style="width:70px">分数</th>
          <th style="width:76px">命中方式</th>
        </tr></thead>
        <tbody>{rerank_rows}</tbody>
      </table>
    </div>
    """

    # 初筛 Top 25 表格
    fuse_rows = ""
    for r in debug["fused_25"]:
        source = r.get("source") or "-"
        path_color = {"A": "#4CAF50", "B": "#FF9800", "C": "#2196F3"}.get(source[0], "#64748b")
        bg = "#e8f5e9" if r["in_top6"] else ""
        star = " ★" if r["in_top6"] else ""
        fuse_rows += (
            f"<tr style='background:{bg}'>"
            f"<td style='text-align:center'>{r['rank']}{star}</td>"
            f"<td style='font-size:11px'>{r['title']}</td>"
            f"<td style='text-align:left'>{r['score']:.4f}</td>"
            f"<td style='text-align:center'><span style='color:{path_color};font-weight:bold'>{_format_source_label(source)}</span></td>"
            f"</tr>"
        )

    fuse_table = f"""
    <div>
      <div style="font-weight:bold;color:#33423f;margin-bottom:6px">初步查询结果</div>
      <table class="debug-table">
        <thead><tr>
          <th style="width:35px">#</th>
          <th style="text-align:left">元数据</th>
          <th style="width:65px">分数</th>
          <th style="width:76px">命中方式</th>
        </tr></thead>
        <tbody>{fuse_rows}</tbody>
      </table>
    </div>
    """

    return header + rerank_table + fuse_table


def _write_error_log(text: str):
    """写运行时错误日志，避免把 traceback 暴露给演示界面。"""
    log_path = os.path.join(_PROJECT_ROOT, "app_runtime.log")
    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write("\n" + "=" * 80 + "\n")
            f.write(text)
            f.write("\n")
    except OSError:
        pass


def _format_status_html() -> str:
    """展示知识库和索引状态。"""
    try:
        manifest = load_index_manifest()
    except Exception:
        manifest = None
    if not manifest:
        return (
            '<div class="status-strip">'
            '<span class="status-pill">索引状态：未生成或待重建</span>'
            f'<span>索引目录：{INDEX_DIR}</span>'
            '</div>'
        )
    health = manifest.get("health", {})
    built_at = manifest.get("built_at", "-")
    parents = manifest.get("parents_count", health.get("parents_count", "-"))
    children = manifest.get("children_count", health.get("children_count", "-"))
    docs = manifest.get("documents", [])
    doc_names = "，".join(os.path.basename(d.get("path", "")) for d in docs) or "-"
    return (
        '<div class="status-strip">'
        f'<span class="status-pill">故障单元：{parents}</span>'
        f'<span class="status-pill">章节块：{children}</span>'
        f'<span>知识库：{doc_names}</span>'
        f'<span>索引时间：{built_at}</span>'
        '</div>'
    )


def submit_preset(question: str, history, demo_state=None):
    """快捷问题/追问按钮：直接追加用户消息。"""
    state = dict(demo_state or _blank_demo_follow_state())
    state["pending_internal_query"] = demo_internal_query(state.get("topic", ""), question)
    return user_submit(question, history, state)


def reset_chat():
    """重置对话。"""
    global _pipeline
    if _pipeline is not None:
        _pipeline.reset()
    return (
        [],
        "",
        _format_process_html(),
        _format_rerank_html(None),
        _format_fused_html(None),
        _followup_box_update(),
        _followup_hint_update(),
        _followup_row_update(),
        *_followup_updates(),
        _blank_demo_follow_state(),
    )


# ============ 6. UI 构建 ============

def build_ui():
    """构建 Gradio 双栏界面：左栏对话 + 右栏检索详情。"""
    print(">> build_ui() 开始...")

    with gr.Blocks(title=APP_TITLE) as demo:
        demo_follow_state = gr.State(_blank_demo_follow_state())
        with gr.Column(elem_classes=["app-shell"]):
            with gr.Row(elem_classes=["topbar"]):
                gr.Markdown(f"# {APP_TITLE}", elem_classes=["app-title"], scale=1)
                animation_open_btn = gr.Button("向量空间", size="sm", elem_classes=["animation-open-btn"])

            with gr.Row(equal_height=False):
                with gr.Column(scale=2, min_width=620, elem_classes=["main-left"]):
                    with gr.Column(elem_classes=["chat-card"]):
                        chatbot = gr.Chatbot(
                            label="对话窗口",
                            height=540,
                            avatar_images=(None, None),
                        )

                    with gr.Column(elem_classes=["followup-card"], visible=False) as followup_box:
                        gr.Markdown('<div class="helper-label">推荐追问</div>')
                        followup_hint = gr.HTML(value="", visible=False)
                        with gr.Row(elem_classes=["suggest-row"], visible=False) as followup_row:
                            follow_buttons = [
                                gr.Button("", size="sm", visible=False, scale=1)
                                for _ in range(4)
                            ]

                    with gr.Column(elem_classes=["input-card"]):
                        with gr.Row(elem_classes=["send-row"]):
                            user_input = gr.Textbox(
                                placeholder="输入故障相关问题，或点击用户问题填入...",
                                scale=9,
                                show_label=False,
                                autofocus=True,
                                lines=1,
                                max_lines=1,
                            )
                            submit_btn = gr.Button("发送", variant="primary", scale=1)
                            reset_btn = gr.Button("新会话", variant="stop", scale=1)

                    with gr.Accordion(
                        "用户问题",
                        open=False,
                        elem_classes=["user-question-accordion"],
                    ):
                        with gr.Row(elem_classes=["demo-row"]):
                            topic_buttons = [gr.Button(q, size="sm") for q in DEMO_TOPIC_QUESTIONS[:3]]
                        with gr.Row(elem_classes=["demo-row"]):
                            topic_buttons += [gr.Button(q, size="sm") for q in DEMO_TOPIC_QUESTIONS[3:]]

                with gr.Column(scale=1, min_width=360, elem_classes=["evidence-pane"]):
                    with gr.Column(elem_classes=["side-section"]):
                        process_panel = gr.HTML(value=_format_process_html())
                    with gr.Accordion("精选参考结果", open=True):
                        rerank_panel = gr.HTML(value=_format_rerank_html(None))
                    with gr.Accordion("初步查询结果", open=False):
                        fused_panel = gr.HTML(value=_format_fused_html(None))

            with gr.Column(visible=False, elem_classes=["animation-overlay"]) as animation_overlay:
                with gr.Column(elem_classes=["animation-modal"]):
                    with gr.Row(elem_classes=["animation-modal-head"]):
                        gr.Markdown("### 向量空间", elem_classes=["animation-modal-title"], scale=1)
                        animation_close_btn = gr.Button("关闭", size="sm", elem_classes=["animation-close-btn"])
                    with gr.Row(elem_classes=["animation-body"]):
                        with gr.Column(scale=5, min_width=620):
                            animation_gif = gr.HTML(value=_format_embedding_gif_html())
                            with gr.Row(elem_classes=["animation-zoom-row"]):
                                animation_zoom_in_btn = gr.Button("放大", size="sm")
                                animation_zoom_out_btn = gr.Button("缩小", size="sm")
                                animation_zoom_reset_btn = gr.Button("复位", size="sm")
                        with gr.Column(scale=2, min_width=260, elem_classes=["animation-menu"]):
                            gr.Markdown('<div class="animation-menu-title">推荐问题</div>')
                            animation_question_buttons = [
                                gr.Button(label, size="sm")
                                for label, _filename in EMBEDDING_GIF_OPTIONS
                            ]

        # 事件绑定
        common_outputs = [
            user_input,
            chatbot,
            process_panel,
            rerank_panel,
            fused_panel,
            followup_box,
            followup_hint,
            followup_row,
            *follow_buttons,
            demo_follow_state,
        ]
        bot_outputs = [
            chatbot,
            process_panel,
            rerank_panel,
            fused_panel,
            followup_box,
            followup_hint,
            followup_row,
            *follow_buttons,
            demo_follow_state,
        ]

        submit_btn.click(
            user_submit,
            inputs=[user_input, chatbot, demo_follow_state],
            outputs=common_outputs,
        ).then(
            bot_respond,
            inputs=[chatbot, demo_follow_state],
            outputs=bot_outputs,
        )

        user_input.submit(
            user_submit,
            inputs=[user_input, chatbot, demo_follow_state],
            outputs=common_outputs,
        ).then(
            bot_respond,
            inputs=[chatbot, demo_follow_state],
            outputs=bot_outputs,
        )

        reset_btn.click(
            reset_chat,
            outputs=[
                chatbot,
                user_input,
                process_panel,
                rerank_panel,
                fused_panel,
                followup_box,
                followup_hint,
                followup_row,
                *follow_buttons,
                demo_follow_state,
            ],
        )

        for btn, question in zip(topic_buttons, DEMO_TOPIC_QUESTIONS):
            btn.click(
                fill_input,
                inputs=[gr.State(question)],
                outputs=[user_input],
            )

        for btn in follow_buttons:
            btn.click(
                submit_preset,
                inputs=[btn, chatbot, demo_follow_state],
                outputs=common_outputs,
            ).then(
                bot_respond,
                inputs=[chatbot, demo_follow_state],
                outputs=bot_outputs,
            )

        animation_open_btn.click(
            open_embedding_demo,
            outputs=[animation_overlay, animation_gif],
        )

        animation_close_btn.click(
            close_embedding_demo,
            outputs=[animation_overlay],
        )

        for btn, (_label, filename) in zip(animation_question_buttons, EMBEDDING_GIF_OPTIONS):
            btn.click(
                select_embedding_demo,
                inputs=[gr.State(filename)],
                outputs=[animation_gif],
            )

        animation_zoom_in_btn.click(
            fn=None,
            inputs=None,
            outputs=None,
            js="() => window.embeddingGifZoomIn && window.embeddingGifZoomIn()",
            queue=False,
        )
        animation_zoom_out_btn.click(
            fn=None,
            inputs=None,
            outputs=None,
            js="() => window.embeddingGifZoomOut && window.embeddingGifZoomOut()",
            queue=False,
        )
        animation_zoom_reset_btn.click(
            fn=None,
            inputs=None,
            outputs=None,
            js="() => window.embeddingGifZoomReset && window.embeddingGifZoomReset()",
            queue=False,
        )

    print(">> build_ui() 完成，准备 launch...")
    return demo


# ============ 7. 启动检查 + 主入口 ============

def _check_index():
    """启动前检查索引文件是否就绪。"""
    issues = []
    lock_issue = None
    if not os.path.exists(QDRANT_PATH):
        issues.append(f"  [X] Qdrant 索引目录不存在: {QDRANT_PATH}")
    else:
        # 检查 meta.json 是否存在（Qdrant 持久化标志）
        meta_path = os.path.join(QDRANT_PATH, "meta.json")
        if not os.path.exists(meta_path):
            issues.append(f"  [X] Qdrant 元数据缺失: {meta_path}")
        lock_path = os.path.join(QDRANT_PATH, ".lock")
        if os.path.exists(lock_path):
            lock_issue = (
                f"  [!] Qdrant 锁文件存在: {lock_path}；"
                "确认没有其他进程占用后再删除"
            )
            issues.append(lock_issue)
    bm25_path = os.path.join(os.path.dirname(QDRANT_PATH), "bm25.pkl")
    parents_path = os.path.join(os.path.dirname(QDRANT_PATH), "parents.pkl")
    if not os.path.exists(bm25_path):
        issues.append(f"  [X] BM25 索引缺失: {bm25_path}")
    if not os.path.exists(parents_path):
        issues.append(f"  [X] 父块存储缺失: {parents_path}")

    stale_reasons = []
    if not issues:
        try:
            stale_reasons = get_index_staleness()
        except Exception as e:
            stale_reasons = [f"索引 manifest 检查失败: {e}"]

    rebuild_reasons = issues + [f"  [!] {reason}" for reason in stale_reasons]
    if rebuild_reasons and AUTO_REBUILD_INDEX and not lock_issue:
        print("=" * 60)
        print("[!] 索引需要重建，AUTO_REBUILD_INDEX=1，开始自动重建")
        for item in rebuild_reasons:
            print(item)
        print("=" * 60)
        try:
            build_all()
            print("[OK] 自动重建索引完成")
            return True
        except Exception as e:
            import traceback
            print(f"[X] 自动重建索引失败: {e}")
            print(traceback.format_exc())
            return False

    if issues:
        print("=" * 60)
        print("[!] 索引检查发现问题，请先运行: python build_index.py")
        for i in issues:
            print(i)
        if AUTO_REBUILD_INDEX and lock_issue:
            print("    检测到 Qdrant 锁文件，本次不会自动重建索引")
        print("=" * 60)
        return False

    if stale_reasons:
        print("=" * 60)
        print("[!] 索引可能已过期，建议运行: python build_index.py")
        print(f"    manifest: {INDEX_MANIFEST_PATH}")
        for reason in stale_reasons:
            print(f"  [!] {reason}")
        print("    如需启动时自动重建，可设置 AUTO_REBUILD_INDEX=1")
        print("=" * 60)
        return True

    print(f"[OK] 索引检查通过 (Qdrant collection={QDRANT_COLLECTION})")
    return True


if __name__ == "__main__":
    _check_index()
    warmup_reranker()
    demo = build_ui()
    demo.launch(
        server_name=GRADIO_SERVER_NAME,
        server_port=GRADIO_SERVER_PORT,
        share=GRADIO_SHARE,
        show_error=False,
        inbrowser=False,
        prevent_thread_lock=True,
        theme=gr.themes.Soft(),
        css=APP_CSS,
        head=APP_HEAD,
        allowed_paths=[EMBEDDING_GIF_DIR],
    )
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        demo.close()

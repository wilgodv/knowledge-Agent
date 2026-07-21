# -*- coding: utf-8 -*-
"""全局配置：路径、模型参数、API、检索阈值。"""
import os
import sys

# ============ libs 目录加入 sys.path（trae-sandbox 环境兼容） ============
IS_WINDOWS = os.name == "nt"
USE_BUNDLED_LIBS = os.environ.get(
    "RAG_USE_BUNDLED_LIBS",
    "1" if IS_WINDOWS else "0",
).lower() in {"1", "true", "yes", "on"}
LIBS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "libs")
if USE_BUNDLED_LIBS and os.path.exists(LIBS_DIR) and LIBS_DIR not in sys.path:
    sys.path.insert(0, LIBS_DIR)

# ============ 外部 site-packages（承接原 TRAE 开发环境） ============
EXTRA_SITE_PACKAGES = os.environ.get(
    "RAG_EXTRA_SITE_PACKAGES",
    r"D:\CHT_SOFTWARE\Python31314\Lib\site-packages" if IS_WINDOWS else "",
)
if os.path.exists(EXTRA_SITE_PACKAGES) and EXTRA_SITE_PACKAGES not in sys.path:
    sys.path.append(EXTRA_SITE_PACKAGES)

# ============ pywin32 DLL 路径修复（兼容旧依赖，无 pywin32 时自动跳过） ============
for _base in (LIBS_DIR, EXTRA_SITE_PACKAGES) if IS_WINDOWS else ():
    _win32_lib = os.path.join(_base, "win32", "lib")
    _win32 = os.path.join(_base, "win32")
    _pywin32_sys32 = os.path.join(_base, "pywin32_system32")
    for _p in (_win32_lib, _win32):
        if os.path.exists(_p) and _p not in sys.path:
            sys.path.append(_p)
    if os.path.exists(_pywin32_sys32):
        try:
            os.add_dll_directory(_pywin32_sys32)
        except (OSError, AttributeError):
            pass
        os.environ["PATH"] = _pywin32_sys32 + os.pathsep + os.environ.get("PATH", "")

# ============ 路径配置 ============
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
INDEX_DIR = os.path.join(PROJECT_ROOT, "index")

DOC_PATH = os.path.join(DATA_DIR, "知识库文档.docx")
DOC_GLOB = os.environ.get("RAG_DOC_GLOB", "知识库文档.docx")
EMB_MODEL_PATH = os.path.join(MODELS_DIR, "bge-large-zh-v1.5")
RERANKER_MODEL_PATH = os.path.join(MODELS_DIR, "bge-reranker-v2-m3")
BM25_PATH = os.path.join(INDEX_DIR, "bm25.pkl")
JIEBA_DICT_PATH = os.path.join(INDEX_DIR, "domain_dict.txt")
INDEX_MANIFEST_PATH = os.path.join(INDEX_DIR, "index_manifest.json")

# ============ Qdrant 向量库配置 ============
QDRANT_PATH = os.path.join(INDEX_DIR, "qdrant")
QDRANT_COLLECTION = "fault_children"

# ============ Embedding 配置 ============
EMBEDDING_DIM = 1024  # bge-large-zh-v1.5 输出维度

# ============ LLM 配置 (DashScope 兼容 OpenAI 接口) ============
DASHSCOPE_API_KEY = os.environ.get("DASHSCOPE_API_KEY", "")
DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen3-32b")  # 可改为其他 qwen 模型
LLM_TEMPERATURE = 0.3
LLM_MAX_TOKENS = 2048

# ============ 检索参数 ============
# 各路召回数量
RECALL_TOP_K = int(os.environ.get("RAG_RECALL_TOP_K", "50"))          # 每路最多召回数
# RRF 融合参数
RRF_K = 60                 # RRF 常数
# 阶段一：宽召回后的候选数
STAGE1_CANDIDATES = int(os.environ.get("RAG_STAGE1_CANDIDATES", "35"))
# 阶段二：重排后保留数
STAGE2_TOP_K = int(os.environ.get("RAG_STAGE2_TOP_K", "6"))
# 直接回答模式的命中阈值
DIRECT_ANSWER_THRESHOLD = 3  # 命中 ≤3 直接答
# 追问主题切换检测阈值
TOPIC_SWITCH_SIM_THRESHOLD = 0.45

# ============ 模型参数 ============
EMB_MAX_SEQ_LENGTH = 512
RERANKER_MAX_LENGTH = int(os.environ.get("RAG_RERANKER_MAX_LENGTH", "512"))
RERANKER_DEVICE = os.environ.get("RAG_RERANKER_DEVICE", "cuda").strip().lower()
RERANKER_BATCH_SIZE = int(os.environ.get("RAG_RERANKER_BATCH_SIZE", "8"))
RERANKER_WARMUP = os.environ.get("RAG_RERANKER_WARMUP", "1").lower() in {
    "1", "true", "yes", "on",
}
# bge 查询指令（bge-large-zh 使用 "为这个句子生成表示以用于检索相关文章："）
EMB_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

# ============ 四个标准章节 ============
SECTION_HEADERS = [
    "一、故障核心含义与影响",
    "二、可能原因分析",
    "三、系统性排查与解决步骤",
    "四、总结",
]
SECTION_HEADER_ALIASES = [
    ["一、故障核心含义与影响", "故障核心含义与影响"],
    ["二、可能原因分析", "可能原因分析"],
    ["三、系统性排查与解决步骤", "系统性排查与解决步骤"],
    ["四、总结", "总结"],
]

# ============ 新知识库解析健康检查 ============
EXPECTED_PARENT_MIN = int(os.environ.get("EXPECTED_PARENT_MIN", "1600"))
EXPECTED_PARENT_MAX = int(os.environ.get("EXPECTED_PARENT_MAX", "1900"))
EXPECTED_CHILD_MIN = int(os.environ.get("EXPECTED_CHILD_MIN", "6400"))
EXPECTED_CHILD_MAX = int(os.environ.get("EXPECTED_CHILD_MAX", "7600"))
MAX_PARENT_TEXT_LENGTH = int(os.environ.get("MAX_PARENT_TEXT_LENGTH", "12000"))
MAX_MISSING_SECTIONS = int(os.environ.get("MAX_MISSING_SECTIONS", "5"))
STRICT_INDEX_HEALTH_CHECK = os.environ.get("STRICT_INDEX_HEALTH_CHECK", "1").lower() in {
    "1", "true", "yes", "on",
}

# ============ jieba 领域自定义词典 ============
DOMAIN_TERMS = [
    "拉矫机", "扇形段", "比例阀", "辊缝", "铸坯", "鼓肚", "中心偏析",
    "零点漂移", "压力传感器", "液压缸", "油缸", "变频器", "通讯中断",
    "PR", "SEG", "MD", "CH2", "CH3", "TRG", "OB86", "OB87", "M01", "M02", "M03", "M04",
    "PID", "PLC", "HMI", "L1", "L2", "AD", "DA",
    "关闭压力", "打开压力", "压差", "阀位", "扭矩", "转速",
    "偏差异常", "TRG异常",
    "二冷水", "二冷气", "引锭头", "引锭杆", "引锭杆卷扬", "结晶器",
    "内弧", "外弧", "左侧", "右侧", "热电偶", "调宽电机", "宽面",
    "压缩空气", "仪表气", "蓄能器", "油温", "油位", "液压系统污染",
    "磁尺", "锥度", "温度", "AVG异常", "总管压力", "跟踪位置",
]

# ============ 会话记忆参数 ============
MEMORY_MAX_TURNS = 5  # 超过则 LLM 压缩

# ============ Gradio 配置 ============
GRADIO_SERVER_NAME = os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1").strip() or "127.0.0.1"
GRADIO_SERVER_PORT = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
GRADIO_SHARE = os.environ.get("GRADIO_SHARE", "0").lower() in {
    "1", "true", "yes", "on",
}
AUTO_REBUILD_INDEX = os.environ.get("AUTO_REBUILD_INDEX", "").lower() in {
    "1", "true", "yes", "on",
}


def get_doc_paths(data_dir: str = None, pattern: str = None) -> list[str]:
    """发现待入库 docx 文档。

    默认扫描 data/*.docx；可通过 RAG_DOC_GLOB 指定多个分号分隔的 glob。
    绝对 glob 按原样使用，相对 glob 以 data_dir 为基准。
    """
    import glob

    data_dir = data_dir or DATA_DIR
    pattern = pattern or DOC_GLOB
    patterns = [p.strip() for p in pattern.split(";") if p.strip()]
    if not patterns:
        patterns = ["*.docx"]

    paths = []
    for pat in patterns:
        glob_pat = pat if os.path.isabs(pat) else os.path.join(data_dir, pat)
        paths.extend(glob.glob(glob_pat))

    unique_paths = {
        os.path.abspath(p)
        for p in paths
        if os.path.isfile(p) and not os.path.basename(p).startswith("~$")
    }
    return sorted(unique_paths)

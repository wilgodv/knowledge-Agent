# -*- coding: utf-8 -*-
"""文档解析：docx → 父子 chunk + 标题结构化解析。"""
import os
import re
from dataclasses import dataclass, field
from typing import List, Optional

from . import config
from docx import Document


# ============ 数据结构 ============

@dataclass
class ChildChunk:
    """子块：章节级，用于语义向量召回。"""
    chunk_id: str           # 如 "unit_003_section_2"
    unit_id: int            # 父块编号
    title: str              # 父块标题
    section_type: str       # "含义影响" / "原因分析" / "排查步骤" / "总结"
    section_index: int      # 0-3
    text: str               # 该章节全文
    source_doc: str = ""     # 来源文档文件名
    search_text: str = ""    # 标题 + 章节名 + 正文，用于向量入库


@dataclass
class ParentChunk:
    """父块：完整故障单元，用于返回完整上下文。"""
    unit_id: int            # 单元编号
    title: str              # 完整标题
    normalized_title: str   # 归一化标题（用于精确/模糊标题命中）
    area: str               # "01" / "02"
    component: str          # "PR" / "SEG"
    system_or_area: str     # 泛化系统/区域（如 MD/CH2/外弧/01）
    equipment: str          # 泛化设备/对象（如 PR/SEG/引锭头/压缩空气）
    middle: str             # 标题中间部分（子组件+参数等）
    parameter: str          # 主参数（从 middle 中提取，尽力而为）
    anomaly_type: str       # "异常" / "偏差异常" / "TRG异常"
    intro: str              # 标题后的引言段
    sections: List[str] = field(default_factory=list)  # 4 个章节正文
    full_text: str = ""     # 完整文本（intro + 4 章节）
    source_doc: str = ""     # 来源文档文件名
    search_text: str = ""    # 标题 + intro + 章节，用于 BM25
    rerank_text: str = ""    # 标题 + 核心含义 + 总结，用于 reranker


# ============ 标题解析 ============

# 兼容旧格式: 01#PR_关闭压力_TRG异常 / 01#SEG_出口_辊缝_工艺_TRG异常
LEGACY_TITLE_PATTERN = re.compile(r'^(\d+)#([A-Z]+)_(.*?)(偏差异常|TRG异常|异常)$')

# 通用标题：MD_出口_厚度异常 / CH2_MD振动_油温异常 / 压缩空气_总管压力异常
TITLE_PATTERN = re.compile(r'^(?!根据您提供)(?![一二三四]、).{2,120}(偏差异常|TRG异常|异常)$')
ANOMALY_TYPES = ("偏差异常", "TRG异常", "异常")

# 章节标题映射到简短名
SECTION_NAMES = ["含义影响", "原因分析", "排查步骤", "总结"]


def parse_title(title: str) -> Optional[dict]:
    """解析标题为结构化字段。

    Returns:
        dict with legacy/general structured fields; None if not matched.
    """
    title = title.strip()
    if not is_fault_title(title):
        return None

    anomaly_type = _extract_anomaly_type(title)
    core = title[: -len(anomaly_type)].rstrip("_") if anomaly_type else title
    normalized_title = normalize_title(title)

    area = ""
    component = ""
    system_or_area = ""
    equipment = ""
    middle = core

    legacy = LEGACY_TITLE_PATTERN.match(title)
    if legacy:
        area, component, middle, anomaly_type = legacy.groups()
        area = area.zfill(2)
        component = component.upper()
        system_or_area = area
        equipment = component
    else:
        num_prefix = re.match(r'^(\d+)#([^_]+)_(.+)$', core)
        if num_prefix:
            area = num_prefix.group(1).zfill(2)
            equipment = num_prefix.group(2)
            component = equipment
            system_or_area = area
            middle = num_prefix.group(3)
        else:
            parts_for_system = [p for p in core.split("_") if p]
            equipment = parts_for_system[0] if parts_for_system else core
            system_or_area = equipment
            middle = "_".join(parts_for_system[1:]) if len(parts_for_system) > 1 else core

    parts = middle.rsplit('_', 1)
    parameter = parts[-1] if len(parts) > 1 else middle
    return {
        "area": area,
        "component": component,
        "system_or_area": system_or_area,
        "equipment": equipment,
        "middle": middle,
        "parameter": parameter,
        "anomaly_type": anomaly_type,
        "normalized_title": normalized_title,
    }


def normalize_title(text: str) -> str:
    """标题/查询归一化：去空白和常见中文/英文标点，便于精确匹配。"""
    text = (text or "").strip().lower()
    return re.sub(r'[\s_＿\-—`"“”\'‘’：:，,。；;、（）()【】\[\]<>《》？?！!]+', "", text)


def _extract_anomaly_type(title: str) -> str:
    for anomaly_type in ANOMALY_TYPES:
        if title.endswith(anomaly_type):
            return anomaly_type
    return ""


def is_fault_title(text: str) -> bool:
    """判断一行文本是否像故障标题。"""
    text = (text or "").strip()
    if not text or len(text) > 120:
        return False
    if text.startswith("根据您提供") or text.startswith("这指") or text.startswith("这是"):
        return False
    if get_section_index(text) is not None:
        return False
    return bool(TITLE_PATTERN.match(text))


def get_section_index(text: str) -> Optional[int]:
    """返回章节索引，兼容少量标题别名。"""
    text = (text or "").strip()
    for idx, aliases in enumerate(config.SECTION_HEADER_ALIASES):
        if text in aliases:
            return idx
    return None


def _find_title_indices(paragraphs: List[str]) -> List[int]:
    """基于第一章节标题向前寻找故障标题，避免漏掉非 PR/SEG 标题。"""
    title_indices = []
    seen = set()
    for idx, line in enumerate(paragraphs):
        if get_section_index(line) != 0:
            continue

        title_idx = None
        # 常见结构：标题 → 引言 → 一、故障核心含义与影响
        for back in range(1, 6):
            cand_idx = idx - back
            if cand_idx < 0:
                break
            candidate = paragraphs[cand_idx].strip()
            if get_section_index(candidate) is not None:
                break
            if is_fault_title(candidate):
                title_idx = cand_idx
                break

        if title_idx is not None and title_idx not in seen:
            seen.add(title_idx)
            title_indices.append(title_idx)

    title_indices.sort()
    return title_indices


def get_parent_search_text(parent: ParentChunk) -> str:
    """BM25 检索文本：标题权重前置，避免标题类查询被正文淹没。"""
    parts = [parent.title, parent.intro] + list(parent.sections)
    return "\n".join(p for p in parts if p)


def get_child_search_text(child: ChildChunk) -> str:
    """向量入库文本：标题 + 章节名 + 章节正文。"""
    return "\n".join(p for p in [child.title, child.section_type, child.text] if p)


def get_rerank_text(parent: ParentChunk) -> str:
    """重排文本：标题 + 核心含义 + 总结，兼顾区分度和长度。"""
    meaning = parent.sections[0] if len(parent.sections) > 0 else ""
    summary = parent.sections[3] if len(parent.sections) > 3 else ""
    return "\n".join(p for p in [parent.title, meaning, summary] if p)


# ============ 文档解析 ============

def process_document(doc_path: str = None, unit_id_offset: int = 0) -> List[ParentChunk]:
    """解析 docx 文档，返回父块列表。

    每个 ParentChunk 包含完整 4 章节 + 结构化标题字段。
    """
    if doc_path is None:
        doc_path = config.DOC_PATH

    source_doc = os.path.basename(doc_path)
    doc = Document(doc_path)
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]

    # 识别所有标题行索引
    title_indices = _find_title_indices(paragraphs)

    parents = []
    for n, idx in enumerate(title_indices):
        title = paragraphs[idx]
        parsed = parse_title(title)
        if not parsed:
            continue

        # 确定该单元的文本范围
        end = title_indices[n + 1] if n + 1 < len(title_indices) else len(paragraphs)
        block = [t for t in paragraphs[idx + 1:end] if t]  # 跳过空行

        # 提取 intro（标题后、第一个章节前的内容）
        intro_parts = []
        section_start = 0
        for j, line in enumerate(block):
            if get_section_index(line) is not None:
                section_start = j
                break
            intro_parts.append(line)
        intro = "\n".join(intro_parts)

        # 提取 4 个章节
        sections = ["", "", "", ""]
        current_section = -1
        for line in block[section_start:]:
            section_idx = get_section_index(line)
            if section_idx is not None:
                current_section = section_idx
            elif current_section >= 0:
                if sections[current_section]:
                    sections[current_section] += "\n" + line
                else:
                    sections[current_section] = line

        full_text = intro + "\n" + "\n".join(sections) if intro else "\n".join(sections)

        parent = ParentChunk(
            unit_id=unit_id_offset + len(parents),
            title=title,
            source_doc=source_doc,
            normalized_title=parsed["normalized_title"],
            area=parsed["area"],
            component=parsed["component"],
            system_or_area=parsed["system_or_area"],
            equipment=parsed["equipment"],
            middle=parsed["middle"],
            parameter=parsed["parameter"],
            anomaly_type=parsed["anomaly_type"],
            intro=intro,
            sections=sections,
            full_text=full_text,
            search_text="",
            rerank_text="",
        )
        parent.search_text = get_parent_search_text(parent)
        parent.rerank_text = get_rerank_text(parent)
        parents.append(parent)

    return parents


def process_documents(doc_paths: List[str] = None) -> List[ParentChunk]:
    """解析多份 docx 文档，返回全局 unit_id 连续的父块列表。"""
    if doc_paths is None:
        doc_paths = config.get_doc_paths()
    if not doc_paths:
        raise FileNotFoundError(f"未发现可入库的 docx 文档: {config.DATA_DIR}")

    parents = []
    for doc_path in doc_paths:
        parents.extend(process_document(doc_path, unit_id_offset=len(parents)))
    return parents


def build_child_chunks(parents: List[ParentChunk]) -> List[ChildChunk]:
    """从父块构建子块（按 4 章节切分）。"""
    children = []
    for parent in parents:
        for si, (section_text, section_name) in enumerate(
            zip(parent.sections, SECTION_NAMES)
        ):
            if not section_text.strip():
                continue
            child = ChildChunk(
                chunk_id=f"unit_{parent.unit_id:03d}_section_{si}",
                unit_id=parent.unit_id,
                title=parent.title,
                source_doc=getattr(parent, "source_doc", ""),
                section_type=section_name,
                section_index=si,
                text=section_text,
                search_text="",
            )
            child.search_text = get_child_search_text(child)
            children.append(child)
    return children


def get_summary(parent: ParentChunk) -> str:
    """提取父块的'总结'章节。"""
    return parent.sections[3] if len(parent.sections) > 3 else ""


def analyze_document_health(parents: List[ParentChunk], children: List[ChildChunk] = None) -> dict:
    """生成解析健康检查信息。"""
    children = children or build_child_chunks(parents)
    missing_sections = [
        {
            "unit_id": p.unit_id,
            "title": p.title,
            "missing": [SECTION_NAMES[i] for i, s in enumerate(p.sections) if not s.strip()],
        }
        for p in parents
        if any(not s.strip() for s in p.sections)
    ]
    long_parents = [
        {
            "unit_id": p.unit_id,
            "title": p.title,
            "length": len(p.full_text),
        }
        for p in parents
        if len(p.full_text) > config.MAX_PARENT_TEXT_LENGTH
    ]
    return {
        "parents_count": len(parents),
        "children_count": len(children),
        "missing_sections_count": len(missing_sections),
        "missing_sections": missing_sections[:20],
        "long_parents_count": len(long_parents),
        "long_parents": long_parents[:20],
        "max_parent_length": max((len(p.full_text) for p in parents), default=0),
    }


def validate_document_health(
    parents: List[ParentChunk],
    children: List[ChildChunk] = None,
    strict: bool = None,
) -> dict:
    """校验解析结果；strict=True 时发现异常直接抛错。"""
    if strict is None:
        strict = config.STRICT_INDEX_HEALTH_CHECK
    health = analyze_document_health(parents, children)

    issues = []
    if not (config.EXPECTED_PARENT_MIN <= health["parents_count"] <= config.EXPECTED_PARENT_MAX):
        issues.append(
            f"父块数量异常: {health['parents_count']} "
            f"(期望 {config.EXPECTED_PARENT_MIN}-{config.EXPECTED_PARENT_MAX})"
        )
    if not (config.EXPECTED_CHILD_MIN <= health["children_count"] <= config.EXPECTED_CHILD_MAX):
        issues.append(
            f"子块数量异常: {health['children_count']} "
            f"(期望 {config.EXPECTED_CHILD_MIN}-{config.EXPECTED_CHILD_MAX})"
        )
    if health["long_parents_count"] > 0:
        issues.append(
            f"存在 {health['long_parents_count']} 个超长父块 "
            f"(阈值 {config.MAX_PARENT_TEXT_LENGTH})"
        )
    if health["missing_sections_count"] > config.MAX_MISSING_SECTIONS:
        issues.append(
            f"章节缺失父块过多: {health['missing_sections_count']} "
            f"(允许最多 {config.MAX_MISSING_SECTIONS})"
        )

    health["issues"] = issues
    if strict and issues:
        detail = "\n".join(f"- {issue}" for issue in issues)
        raise ValueError(f"文档解析健康检查未通过:\n{detail}")
    return health


# ============ 自测 ============

if __name__ == "__main__":
    parents = process_document()
    children = build_child_chunks(parents)

    print(f"父块数: {len(parents)}")
    print(f"子块数: {len(children)}")

    # 验证第一个单元
    p0 = parents[0]
    print(f"\n第一个父块:")
    print(f"  title: {p0.title}")
    print(f"  area={p0.area}, component={p0.component}, middle={p0.middle}")
    print(f"  parameter={p0.parameter}, anomaly_type={p0.anomaly_type}")
    print(f"  intro (前80字): {p0.intro[:80]}...")
    print(f"  sections 长度: {[len(s) for s in p0.sections]}")
    print(f"  full_text 长度: {len(p0.full_text)}")

    # 验证标题解析的边界情况
    print("\n标题解析边界测试:")
    test_titles = [
        "01#PR_关闭压力_TRG异常",
        "01#PR_扭矩(Nm)异常",
        "01#SEG_出口_辊缝_工艺_TRG异常",
        "02#PR_上电机_M03_转速偏差异常",
    ]
    for t in test_titles:
        print(f"  {t} -> {parse_title(t)}")

    # 子块分布统计
    from collections import Counter
    sec_dist = Counter(c.section_type for c in children)
    print(f"\n子块章节分布: {dict(sec_dist)}")

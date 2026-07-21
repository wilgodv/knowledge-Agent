# -*- coding: utf-8 -*-
"""三路检索：A路结构化过滤 + B路BM25 + C路语义向量(Qdrant)，RRF融合。"""
import re
from typing import List, Optional, Tuple

from . import config  # 必须最先导入，负责把 libs 加入 sys.path

import jieba
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

from .document_processor import ParentChunk, normalize_title
from .indexer import tokenize, load_bm25_index, load_parents, get_qdrant_client


# ============ 检索结果数据结构 ============

class RetrievalResult:
    """单条检索结果。"""
    def __init__(self, unit_id: int, title: str, score: float, source: str,
                 summary: str = "", parent: ParentChunk = None,
                 section_index: int = None, section_type: str = "",
                 section_text: str = ""):
        self.unit_id = unit_id
        self.title = title
        self.score = score
        self.source = source        # "A" / "B" / "C" / "AC" / "AB" / "BC" / "ABC"
        self.summary = summary
        self.parent = parent
        self.section_index = section_index
        self.section_type = section_type
        self.section_text = section_text

    def __repr__(self):
        return f"RetrievalResult(unit_id={self.unit_id}, title={self.title}, score={self.score:.4f}, source={self.source})"


# ============ 模型懒加载 ============

_embedding_model: Optional[SentenceTransformer] = None
_bm25 = None
_qdrant: Optional[QdrantClient] = None
_parents: List[ParentChunk] = None


def _get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(
            config.EMB_MODEL_PATH,
            model_kwargs={"torch_dtype": "float32"},
        )
        _embedding_model.max_seq_length = config.EMB_MAX_SEQ_LENGTH
    return _embedding_model


def _get_bm25():
    global _bm25
    if _bm25 is None:
        _bm25 = load_bm25_index()
    return _bm25


def _get_qdrant() -> QdrantClient:
    global _qdrant
    if _qdrant is None:
        _qdrant = get_qdrant_client()
    return _qdrant


def _get_parents() -> List[ParentChunk]:
    global _parents
    if _parents is None:
        _parents = load_parents()
    return _parents


# ============ 查询实体提取 ============

def extract_query_entities(query: str) -> dict:
    """从查询中提取结构化实体。"""
    normalized_query = normalize_title(query)
    result = {
        "fault_code": None,
        "area": None,
        "component": None,
        "normalized_query": normalized_query,
        "query": query,
        "has_area": False,
        "has_component": False,
    }

    # 1. 尝试匹配完整/通用故障标题
    title_match = re.search(r'([A-Za-z0-9#_\u4e00-\u9fff（）()]+?(?:偏差异常|TRG异常|异常))', query)
    if title_match:
        result["fault_code"] = title_match.group(0)
        legacy_match = re.match(r'(\d+)#([A-Z]+)_', result["fault_code"])
        if legacy_match:
            result["area"] = legacy_match.group(1).zfill(2)
            result["component"] = legacy_match.group(2)
            result["has_area"] = True
            result["has_component"] = True
        return result

    # 2. 匹配区域号
    for pat in [r'(?:^|\D)(0[1-9]|1[0-9])(?:\D|$)', r'(\d{1,2})号(?!码)', r'(\d{1,2})区']:
        m = re.search(pat, query)
        if m:
            area = m.group(1)
            if len(area) == 1:
                area = f"0{area}"
            result["area"] = area
            result["has_area"] = True
            break

    # 3. 匹配组件
    if "PR" in query.upper() or "拉矫机" in query:
        result["component"] = "PR"
        result["has_component"] = True
    elif "SEG" in query.upper() or "扇形段" in query:
        result["component"] = "SEG"
        result["has_component"] = True
    else:
        component_keywords = [
            "MD", "CH2", "CH3", "二冷水", "二冷气", "引锭头", "引锭杆",
            "内弧", "外弧", "压缩空气", "仪表气", "结晶器",
        ]
        for keyword in component_keywords:
            if keyword.lower() in query.lower():
                result["component"] = keyword
                result["has_component"] = True
                break

    return result


# ============ A路：结构化过滤 ============

def retrieve_by_filter(entities: dict, top_k: int = None) -> List[RetrievalResult]:
    """A路：标题优先命中 + 结构化字段过滤。"""

    if top_k is None:
        top_k = config.RECALL_TOP_K

    parents = _get_parents()
    results = []
    query = entities.get("query") or ""
    normalized_query = entities.get("normalized_query") or normalize_title(query)
    normalized_fault = normalize_title(entities.get("fault_code") or "")
    stop_terms = {"异常", "偏差异常", "TRG异常", "故障", "原因", "哪些", "怎么", "处理"}

    for p in parents:
        score = 0.0
        normalized_title = getattr(p, "normalized_title", "") or normalize_title(p.title)

        # 完整标题/标题片段优先命中
        if normalized_fault and normalized_fault == normalized_title:
            score = max(score, 3.0)
        elif normalized_fault and normalized_fault in normalized_title:
            score = max(score, 2.6)
        elif normalized_title and normalized_title in normalized_query:
            score = max(score, 2.4)
        elif normalized_query and normalized_query in normalized_title and len(normalized_query) >= 4:
            score = max(score, 2.0)

        # 标题关键词覆盖，用于“外弧第4排温度异常”这类非完整标题查询
        title_terms = [
            t for t in re.split(r'[#_\s]+', p.title)
            if len(t) >= 2 and t not in stop_terms and t not in {"PR", "SEG", "MD"}
        ]
        if title_terms:
            overlap = [t for t in title_terms if normalize_title(t) in normalized_query]
            if overlap:
                score = max(score, 1.0 + len(overlap) / max(len(title_terms), 1))

        # 旧结构化过滤兼容
        structured_match = bool(entities.get("has_area") or entities.get("has_component"))
        if structured_match:
            match = True
            if entities["area"] and p.area != entities["area"]:
                match = False
            if entities["component"]:
                comp = entities["component"].lower()
                values = [
                    getattr(p, "component", ""),
                    getattr(p, "equipment", ""),
                    getattr(p, "system_or_area", ""),
                    p.title,
                ]
                if not any(comp in str(v).lower() for v in values):
                    match = False
            if match:
                score = max(score, 1.0)

        if score > 0:
            results.append(RetrievalResult(
                unit_id=p.unit_id,
                title=p.title,
                score=score,
                source="A",
                summary=getattr(p, "rerank_text", "") or (p.sections[3] if len(p.sections) > 3 else ""),
                parent=p,
            ))

    # 精确匹配优先
    if entities.get("fault_code"):
        exact = [r for r in results if normalize_title(r.title) == normalized_fault]
        if exact:
            return exact[:top_k]

    results.sort(key=lambda r: r.score, reverse=True)
    return results[:top_k]


# ============ B路：BM25 关键词检索 ============

def retrieve_by_bm25(query: str, top_k: int = None) -> List[RetrievalResult]:
    """B路：BM25 关键词检索（父块全文级）。"""
    if top_k is None:
        top_k = config.RECALL_TOP_K

    bm25 = _get_bm25()
    parents = _get_parents()

    tokenized_query = tokenize(query)
    if not tokenized_query:
        return []

    scores = bm25.get_scores(tokenized_query)

    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    results = []
    for idx in top_indices:
        if scores[idx] <= 0:
            continue
        p = parents[idx]
        results.append(RetrievalResult(
            unit_id=p.unit_id,
            title=p.title,
            score=float(scores[idx]),
            source="B",
            summary=getattr(p, "rerank_text", "") or (p.sections[3] if len(p.sections) > 3 else ""),
            parent=p,
        ))

    return results


# ============ C路：语义向量检索（Qdrant） ============

def retrieve_by_semantic(query: str, entities: dict = None, top_k: int = None) -> List[RetrievalResult]:
    """C路：Qdrant 语义向量检索（子块级），可选元数据过滤。"""
    if top_k is None:
        top_k = config.RECALL_TOP_K

    model = _get_embedding_model()
    client = _get_qdrant()
    parents = _get_parents()

    # 编码查询
    query_text = config.EMB_QUERY_INSTRUCTION + query
    query_vec = model.encode([query_text], normalize_embeddings=True)[0]

    # 构建元数据过滤条件
    query_filter = None
    if entities and (entities["has_area"] or entities["has_component"]):
        conditions = []
        if entities["area"]:
            conditions.append(FieldCondition(
                key="area", match=MatchValue(value=entities["area"]),
            ))
        if entities["component"]:
            comp_value = entities["component"]
            comp_key = "component" if comp_value in ("PR", "SEG") else "equipment"
            conditions.append(FieldCondition(
                key=comp_key, match=MatchValue(value=comp_value),
            ))
        query_filter = Filter(must=conditions)

    # Qdrant 搜索（取 top_k * 2，后面按父块去重）
    response = client.query_points(
        collection_name=config.QDRANT_COLLECTION,
        query=query_vec.tolist(),
        query_filter=query_filter,
        limit=top_k * 2,
    )
    hits = response.points

    # 按父块去重，保留最高分
    seen = {}
    for hit in hits:
        m = hit.payload
        uid = m["unit_id"]
        if uid not in seen or hit.score > seen[uid].score:
            p = parents[uid]
            seen[uid] = RetrievalResult(
                unit_id=uid,
                title=p.title,
                score=float(hit.score),
                source="C",
                summary=getattr(p, "rerank_text", "") or (p.sections[3] if len(p.sections) > 3 else ""),
                parent=p,
                section_index=m.get("section_index"),
                section_type=m.get("section_type", ""),
                section_text=m.get("text", ""),
            )

    return list(seen.values())[:top_k]


# ============ RRF 融合 ============

def rrf_fuse(
    a_results: List[RetrievalResult],
    b_results: List[RetrievalResult],
    c_results: List[RetrievalResult],
    top_k: int = None,
) -> List[RetrievalResult]:
    """RRF（Reciprocal Rank Fusion）三路融合。"""
    if top_k is None:
        top_k = config.STAGE1_CANDIDATES

    k = config.RRF_K
    fused = {}

    for results in [a_results, b_results, c_results]:
        for rank, r in enumerate(results):
            uid = r.unit_id
            rrf_score = 1.0 / (k + rank + 1)
            if uid not in fused:
                fused[uid] = [r, rrf_score, set(r.source)]
            else:
                fused[uid][1] += rrf_score
                fused[uid][2].update(r.source)
                if "C" in r.source and getattr(r, "section_text", ""):
                    fused[uid][0].section_index = r.section_index
                    fused[uid][0].section_type = r.section_type
                    fused[uid][0].section_text = r.section_text

    merged = []
    for uid, (r, score, sources) in fused.items():
        r.score = score
        r.source = "".join(sorted(sources))
        merged.append(r)

    merged.sort(key=lambda x: x.score, reverse=True)
    return merged[:top_k]


# ============ 完整检索入口 ============

def retrieve(query: str, top_k: int = None) -> Tuple[List[RetrievalResult], dict]:
    """三路检索 + RRF 融合。"""
    entities = extract_query_entities(query)

    a_results = retrieve_by_filter(entities, top_k=config.RECALL_TOP_K)
    b_results = retrieve_by_bm25(query, top_k=config.RECALL_TOP_K)
    c_results = retrieve_by_semantic(query, entities, top_k=config.RECALL_TOP_K)

    # A路精确命中时提升优先级
    if entities["fault_code"] and a_results:
        fused = rrf_fuse([], b_results, c_results, top_k=top_k)
        target = normalize_title(entities["fault_code"])
        a_exact = [r for r in a_results if normalize_title(r.title) == target]
        if a_exact:
            exact_ids = {r.unit_id for r in a_exact}
            fused = [r for r in fused if r.unit_id not in exact_ids]
            fused = a_exact + fused
            return fused[:top_k or config.STAGE1_CANDIDATES], entities

    fused = rrf_fuse(a_results, b_results, c_results, top_k=top_k)
    return fused, entities

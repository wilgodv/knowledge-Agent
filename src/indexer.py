# -*- coding: utf-8 -*-
"""索引构建：Qdrant 向量库 + BM25 关键词索引。"""
import hashlib
import json
import os
import pickle
from datetime import datetime
from typing import List, Optional

from . import config

import jieba
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from .document_processor import (
    ParentChunk,
    ChildChunk,
    get_child_search_text,
    validate_document_health,
)


# ============ jieba 领域词典 ============

def init_jieba():
    """初始化 jieba 分词，加载领域自定义词典。"""
    os.makedirs(config.INDEX_DIR, exist_ok=True)
    with open(config.JIEBA_DICT_PATH, "w", encoding="utf-8") as f:
        for term in config.DOMAIN_TERMS:
            f.write(f"{term} 100 nz\n")
    jieba.load_userdict(config.JIEBA_DICT_PATH)


def tokenize(text: str) -> List[str]:
    """jieba 分词（供 BM25 使用）。"""
    return [w for w in jieba.lcut(text) if w.strip()]


# ============ Qdrant 向量索引 ============

def build_vector_index(
    children: List[ChildChunk],
    parents: List[ParentChunk],
    model: SentenceTransformer,
):
    """构建 Qdrant 向量索引（子块级）。

    存储: Qdrant collection, 每个点 = 向量 + payload（元数据）
    """
    # 批量编码子块
    texts = [c.search_text or get_child_search_text(c) for c in children]
    embeddings = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    embeddings = np.array(embeddings, dtype=np.float32)

    # 构建 Qdrant 点（向量 + payload 元数据）
    points = []
    for i, (child, parent) in enumerate(zip(children, [parents[c.unit_id] for c in children])):
        payload = {
            "chunk_id": child.chunk_id,
            "unit_id": child.unit_id,
            "title": child.title,
            "normalized_title": getattr(parent, "normalized_title", ""),
            "source_doc": getattr(parent, "source_doc", ""),
            "area": parent.area,
            "component": parent.component,
            "system_or_area": getattr(parent, "system_or_area", ""),
            "equipment": getattr(parent, "equipment", ""),
            "middle": parent.middle,
            "parameter": parent.parameter,
            "anomaly_type": parent.anomaly_type,
            "section_type": child.section_type,
            "section_index": child.section_index,
            "text": child.text,
        }
        points.append(PointStruct(
            id=i,
            vector=embeddings[i].tolist(),
            payload=payload,
        ))

    # 创建 Qdrant 集合
    os.makedirs(config.INDEX_DIR, exist_ok=True)
    client = QdrantClient(path=config.QDRANT_PATH)

    # 集合已存在则删除重建
    if client.collection_exists(config.QDRANT_COLLECTION):
        client.delete_collection(config.QDRANT_COLLECTION)

    client.create_collection(
        collection_name=config.QDRANT_COLLECTION,
        vectors_config=VectorParams(
            size=config.EMBEDDING_DIM,
            distance=Distance.COSINE,
        ),
    )

    # 分批上传点
    batch_size = 100
    for i in range(0, len(points), batch_size):
        client.upload_points(
            collection_name=config.QDRANT_COLLECTION,
            points=points[i:i + batch_size],
        )

    client.close()

    print(f"   Qdrant 向量索引: {len(points)} 个子块, dim={config.EMBEDDING_DIM}")
    return embeddings, [p.payload for p in points]


# Qdrant 客户端单例（检索时使用）
_qdrant_client: Optional[QdrantClient] = None


def get_qdrant_client() -> QdrantClient:
    """获取 Qdrant 客户端单例（检索时使用）。"""
    global _qdrant_client
    if _qdrant_client is None:
        _qdrant_client = QdrantClient(path=config.QDRANT_PATH)
    return _qdrant_client


# ============ BM25 索引 ============

def build_bm25_index(parents: List[ParentChunk]):
    """构建 BM25 索引（标题 + 父块全文级）。"""
    init_jieba()

    corpus = [tokenize(getattr(p, "search_text", "") or p.full_text) for p in parents]
    bm25 = BM25Okapi(corpus)

    os.makedirs(config.INDEX_DIR, exist_ok=True)
    with open(config.BM25_PATH, "wb") as f:
        pickle.dump({
            "bm25": bm25,
            "parents_count": len(parents),
        }, f)

    return bm25


def load_bm25_index() -> BM25Okapi:
    """加载 BM25 索引。"""
    with open(config.BM25_PATH, "rb") as f:
        data = pickle.load(f)
    return data["bm25"]


# ============ 父块存储 ============

PARENTS_PATH = os.path.join(config.INDEX_DIR, "parents.pkl")


def save_parents(parents: List[ParentChunk]):
    """保存父块到 pickle（供检索后返回完整上下文）。"""
    os.makedirs(config.INDEX_DIR, exist_ok=True)
    with open(PARENTS_PATH, "wb") as f:
        pickle.dump(parents, f)


def load_parents() -> List[ParentChunk]:
    """加载父块。"""
    with open(PARENTS_PATH, "rb") as f:
        return pickle.load(f)


# ============ 索引 manifest / 过期检测 ============

def _document_signature(doc_path: str) -> dict:
    """生成源文档签名，用于判断索引是否需要重建。"""
    stat = os.stat(doc_path)
    abs_path = os.path.abspath(doc_path)
    try:
        rel_path = os.path.relpath(abs_path, config.PROJECT_ROOT)
    except ValueError:
        rel_path = abs_path
    digest = hashlib.sha256()
    with open(abs_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": rel_path,
        "abs_path": abs_path,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": digest.hexdigest(),
    }


def _document_snapshot(doc_paths: List[str] = None) -> List[dict]:
    """获取当前源文档快照。"""
    doc_paths = doc_paths or config.get_doc_paths()
    return [_document_signature(path) for path in doc_paths]


def save_index_manifest(
    doc_paths: List[str],
    parents: List[ParentChunk],
    children: List[ChildChunk],
    health: dict = None,
) -> dict:
    """保存索引构建 manifest。"""
    health = health or validate_document_health(parents, children, strict=False)
    manifest = {
        "version": 1,
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "documents": _document_snapshot(doc_paths),
        "parents_count": len(parents),
        "children_count": len(children),
        "health": health,
        "qdrant_collection": config.QDRANT_COLLECTION,
        "embedding_model": os.path.basename(config.EMB_MODEL_PATH),
        "reranker_model": os.path.basename(config.RERANKER_MODEL_PATH),
    }
    os.makedirs(config.INDEX_DIR, exist_ok=True)
    with open(config.INDEX_MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def load_index_manifest() -> Optional[dict]:
    """加载索引 manifest；不存在则返回 None。"""
    if not os.path.exists(config.INDEX_MANIFEST_PATH):
        return None
    with open(config.INDEX_MANIFEST_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def get_index_staleness(doc_paths: List[str] = None) -> List[str]:
    """返回索引过期原因列表；空列表表示 manifest 与当前文档一致。"""
    doc_paths = doc_paths or config.get_doc_paths()
    if not doc_paths:
        return [f"未发现可入库的 docx 文档: {config.DATA_DIR}"]

    manifest = load_index_manifest()
    if manifest is None:
        return [f"索引 manifest 不存在: {config.INDEX_MANIFEST_PATH}"]

    old_docs = manifest.get("documents", [])
    new_docs = _document_snapshot(doc_paths)
    def _doc_key(doc: dict) -> str:
        path = doc.get("path") or doc.get("abs_path") or ""
        return path.replace("\\", "/").lower()

    old_by_path = {_doc_key(d): d for d in old_docs}
    new_by_path = {_doc_key(d): d for d in new_docs}

    reasons = []
    added = sorted(set(new_by_path) - set(old_by_path))
    removed = sorted(set(old_by_path) - set(new_by_path))
    changed = []
    for path in sorted(set(old_by_path) & set(new_by_path)):
        old = old_by_path[path]
        new = new_by_path[path]
        size_changed = old.get("size") != new.get("size")
        old_hash = old.get("sha256")
        new_hash = new.get("sha256")
        hash_changed = bool(old_hash and new_hash and old_hash != new_hash)
        same_host_path = os.path.normcase(old.get("abs_path", "")) == os.path.normcase(
            new.get("abs_path", "")
        )
        mtime_changed = same_host_path and old.get("mtime_ns") != new.get("mtime_ns")
        if size_changed or hash_changed or mtime_changed:
            changed.append(path)

    if added:
        reasons.append(f"新增文档 {len(added)} 个")
    if removed:
        reasons.append(f"删除文档 {len(removed)} 个")
    if changed:
        reasons.append(f"修改文档 {len(changed)} 个")
    return reasons


# ============ 完整构建入口 ============

def build_all():
    """完整构建索引：解析文档 → 编码 → Qdrant向量 + BM25。"""
    from .document_processor import process_documents, build_child_chunks

    print("1. 解析文档...")
    doc_paths = config.get_doc_paths()
    if not doc_paths:
        raise FileNotFoundError(f"未发现可入库的 docx 文档: {config.DATA_DIR}")
    print(f"   文档: {len(doc_paths)} 份")
    for path in doc_paths:
        print(f"   - {os.path.basename(path)}")

    parents = process_documents(doc_paths)
    children = build_child_chunks(parents)
    print(f"   父块: {len(parents)}, 子块: {len(children)}")

    print("2. 文档解析健康检查...")
    health = validate_document_health(parents, children)
    print(
        f"   OK: 父块={health['parents_count']}, 子块={health['children_count']}, "
        f"最长父块={health['max_parent_length']}, 缺章节={health['missing_sections_count']}"
    )

    print("3. 加载 embedding 模型...")
    model = SentenceTransformer(
        config.EMB_MODEL_PATH,
        model_kwargs={"torch_dtype": "float32"},
    )
    model.max_seq_length = config.EMB_MAX_SEQ_LENGTH

    print("4. 构建 Qdrant 向量索引...")
    build_vector_index(children, parents, model)

    print("5. 构建 BM25 关键词索引...")
    build_bm25_index(parents)

    print("6. 保存父块...")
    save_parents(parents)

    print("7. 保存索引 manifest...")
    save_index_manifest(doc_paths, parents, children, health=health)

    print("索引构建完成！")
    return parents, children

# -*- coding: utf-8 -*-
"""Cross-encoder 重排器（bge-reranker-v2-m3）。"""
import time
from typing import List, Optional, Tuple

from sentence_transformers import CrossEncoder

from . import config

_model: Optional[CrossEncoder] = None
_device: Optional[str] = None


def _resolve_device() -> str:
    """选择 reranker 运行设备：auto 优先 CUDA，失败则回退 CPU。"""
    requested = config.RERANKER_DEVICE or "auto"
    if requested != "auto":
        if requested.startswith("cuda"):
            try:
                import torch
                if not torch.cuda.is_available():
                    print(f"[WARN] Reranker 请求使用 {requested}，但当前 PyTorch 不支持 CUDA，回退 CPU。")
                    return "cpu"
            except Exception as exc:
                print(f"[WARN] Reranker 检测 CUDA 失败：{exc}，回退 CPU。")
                return "cpu"
        return requested

    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception as exc:
        print(f"[WARN] Reranker 自动检测 CUDA 失败：{exc}，使用 CPU。")
    return "cpu"


def get_reranker_device() -> str:
    """返回 reranker 计划使用的设备，不强制加载模型。"""
    global _device
    if _device is None:
        _device = _resolve_device()
    return _device


def _get_model() -> CrossEncoder:
    """懒加载 reranker 模型。"""
    global _model, _device
    if _model is None:
        _device = get_reranker_device()
        print(f"[INFO] Reranker device: {_device}")
        _model = CrossEncoder(
            config.RERANKER_MODEL_PATH,
            max_length=config.RERANKER_MAX_LENGTH,
            device=_device,
        )
    return _model


def rerank(
    query: str,
    documents: List[str],
    top_k: int = None,
) -> List[Tuple[int, float]]:
    """对文档列表按与 query 的相关性重排。

    Args:
        query: 查询文本
        documents: 文档文本列表
        top_k: 返回前 K 个，None 表示全部

    Returns:
        [(原始索引, 分数), ...] 按分数降序排列
    """
    if not documents:
        return []

    model = _get_model()
    pairs = [(query, doc) for doc in documents]
    predict_kwargs = {}
    if config.RERANKER_BATCH_SIZE > 0:
        predict_kwargs["batch_size"] = config.RERANKER_BATCH_SIZE
    started = time.perf_counter()
    scores = model.predict(pairs, **predict_kwargs)
    elapsed = time.perf_counter() - started
    print(
        f"[TIMING] rerank pairs={len(pairs)} "
        f"top_k={top_k or len(pairs)} "
        f"device={get_reranker_device()} "
        f"max_len={config.RERANKER_MAX_LENGTH} "
        f"batch={config.RERANKER_BATCH_SIZE or 'default'} "
        f"sec={elapsed:.2f}"
    )

    # 按分数降序排列
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)

    if top_k is not None:
        ranked = ranked[:top_k]

    return ranked


def rerank_with_metadata(
    query: str,
    items: List[dict],
    doc_key: str = "summary",
    top_k: int = None,
) -> List[dict]:
    """重排带元数据的条目。

    Args:
        query: 查询文本
        items: 条目列表，每个条目是 dict
        doc_key: 条目中用于重排的文本字段
        top_k: 返回前 K 个

    Returns:
        重排后的条目列表（附 score 字段）
    """
    if not items:
        return []

    documents = [item.get(doc_key, "") for item in items]
    ranked = rerank(query, documents, top_k=top_k)

    result = []
    for orig_idx, score in ranked:
        item = items[orig_idx].copy()
        item["rerank_score"] = float(score)
        result.append(item)

    return result


def warmup_reranker() -> bool:
    """启动时预热 reranker，避免第一次提问时等待模型加载。"""
    if not config.RERANKER_WARMUP:
        return False
    started = time.perf_counter()
    try:
        rerank(
            "设备故障预热查询",
            [
                "压力异常可能与传感器、阀门、液压系统或控制参数有关。",
                "位置异常可能与编码器、限位信号、机械卡阻或通讯状态有关。",
            ],
            top_k=1,
        )
    except Exception as exc:
        print(f"[WARN] Reranker warmup failed: {exc}")
        return False
    print(f"[OK] Reranker warmup finished in {time.perf_counter() - started:.2f}s")
    return True


if __name__ == "__main__":
    # 快速测试
    print("加载 reranker...")
    q = "压力传感器零点漂移怎么处理"
    docs = [
        "压力传感器零点漂移会导致关闭压力异常，需要定期校准传感器。",
        "辊缝偏差可能由机械磨损引起。",
        "液压油温过高会影响系统性能。",
    ]
    result = rerank(q, docs, top_k=3)
    print(f"查询: {q}")
    for idx, score in result:
        print(f"  [{score:.4f}] {docs[idx][:50]}...")

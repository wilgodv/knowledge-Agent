# -*- coding: utf-8 -*-
"""索引构建脚本（一次性运行）。

用法: python build_index.py
"""
import os
import sys
import time

# 确保项目根目录在 path 中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import config
from src.indexer import build_all


def main():
    print("=" * 60)
    print("Test_RAG_V8 索引构建")
    print("=" * 60)

    # 检查文档
    doc_paths = config.get_doc_paths()
    if not doc_paths:
        print(f"错误: 未发现可入库的 docx 文档: {config.DATA_DIR}")
        print(f"      当前 RAG_DOC_GLOB={config.DOC_GLOB}")
        sys.exit(1)
    print(f"发现文档: {len(doc_paths)} 份")
    for path in doc_paths:
        print(f"  - {os.path.basename(path)}")

    # 检查模型
    if not os.path.exists(config.EMB_MODEL_PATH):
        print(f"错误: Embedding 模型不存在: {config.EMB_MODEL_PATH}")
        sys.exit(1)

    # 检查 API Key（仅构建索引时不需要 LLM，但运行时需要）
    if not config.DASHSCOPE_API_KEY:
        print("警告: DASHSCOPE_API_KEY 未设置（构建索引不需要，但运行时需要）")

    # 确保索引目录存在
    os.makedirs(config.INDEX_DIR, exist_ok=True)

    # Qdrant 本地库被占用时不要强行重建
    lock_path = os.path.join(config.QDRANT_PATH, ".lock")
    if os.path.exists(lock_path):
        print(f"错误: Qdrant 锁文件存在: {lock_path}")
        print("请确认没有 app.py 或其他 Python 进程占用索引后，再删除 .lock 并重建。")
        sys.exit(1)

    # 开始构建
    start = time.time()
    parents, children = build_all()
    elapsed = time.time() - start

    print(f"\n构建完成！耗时 {elapsed:.1f}s")
    print(f"  父块: {len(parents)}")
    print(f"  子块: {len(children)}")
    print(f"  Qdrant 向量库: {config.QDRANT_PATH} (collection={config.QDRANT_COLLECTION})")
    print(f"  BM25: {config.BM25_PATH}")
    print(f"  父块存储: {os.path.join(config.INDEX_DIR, 'parents.pkl')}")
    print(f"  索引 manifest: {config.INDEX_MANIFEST_PATH}")

    print(f"\n现在可以运行: python app.py")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""AutoDL 部署自检：环境、模型、知识库、索引和 GPU。"""
import json
import os
import pickle
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config


ERRORS = []
WARNINGS = []


def ok(message: str) -> None:
    print(f"[OK] {message}")


def fail(message: str) -> None:
    ERRORS.append(message)
    print(f"[X] {message}")


def warn(message: str) -> None:
    WARNINGS.append(message)
    print(f"[!] {message}")


def has_model_weight(model_dir: Path) -> bool:
    suffixes = {".bin", ".safetensors", ".onnx", ".pt"}
    return model_dir.is_dir() and any(
        path.is_file() and path.suffix.lower() in suffixes
        for path in model_dir.rglob("*")
    )


def check_environment() -> None:
    print("\n=== 运行环境 ===")
    ok(f"Python {sys.version.split()[0]}")
    if os.name == "nt":
        warn("当前是 Windows；此脚本主要用于 AutoDL Linux 部署检查")

    try:
        import torch
    except Exception as exc:
        fail(f"无法导入 PyTorch: {exc}")
        return

    ok(f"PyTorch {torch.__version__}")
    if not torch.cuda.is_available():
        fail("PyTorch 未检测到 CUDA GPU")
        return
    ok(f"CUDA GPU: {torch.cuda.get_device_name(0)}")

    if not config.DASHSCOPE_API_KEY:
        fail("DASHSCOPE_API_KEY 未配置")
    else:
        ok("DASHSCOPE_API_KEY 已配置（未发起付费请求）")

    if config.GRADIO_SERVER_NAME != "0.0.0.0":
        fail(f"GRADIO_SERVER_NAME 应为 0.0.0.0，当前为 {config.GRADIO_SERVER_NAME}")
    else:
        ok("Gradio 监听地址为 0.0.0.0")
    if config.GRADIO_SERVER_PORT not in {6006, 6008}:
        warn(f"Gradio 端口为 {config.GRADIO_SERVER_PORT}；AutoDL 建议使用 6006 或 6008")
    else:
        ok(f"Gradio 端口为 {config.GRADIO_SERVER_PORT}")


def check_files() -> None:
    print("\n=== 项目文件 ===")
    for label, path in (
        ("知识库文档", Path(config.DOC_PATH)),
        ("Embedding 模型", Path(config.EMB_MODEL_PATH)),
        ("Reranker 模型", Path(config.RERANKER_MODEL_PATH)),
        ("BM25 索引", Path(config.BM25_PATH)),
        ("父块索引", Path(config.INDEX_DIR) / "parents.pkl"),
        ("索引 manifest", Path(config.INDEX_MANIFEST_PATH)),
    ):
        if label.endswith("模型"):
            if has_model_weight(path):
                ok(f"{label}: {path}")
            else:
                fail(f"{label}缺失或没有权重文件: {path}")
        elif path.exists():
            ok(f"{label}: {path}")
        else:
            fail(f"{label}缺失: {path}")


def check_index() -> None:
    print("\n=== 索引 ===")
    parents_path = Path(config.INDEX_DIR) / "parents.pkl"
    if parents_path.exists():
        try:
            with parents_path.open("rb") as f:
                parents = pickle.load(f)
            if len(parents) == 1750:
                ok("父故障单元数量: 1750")
            else:
                fail(f"父故障单元数量异常: {len(parents)}，预期 1750")
        except Exception as exc:
            fail(f"父块索引读取失败: {exc}")

    manifest_path = Path(config.INDEX_MANIFEST_PATH)
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            children_count = manifest.get("children_count")
            if children_count == 7000:
                ok("章节子块数量: 7000")
            else:
                fail(f"章节子块数量异常: {children_count}，预期 7000")
        except Exception as exc:
            fail(f"索引 manifest 读取失败: {exc}")

    qdrant_path = Path(config.QDRANT_PATH)
    lock_path = qdrant_path / ".lock"
    lock_existed = lock_path.exists()
    client = None
    try:
        from qdrant_client import QdrantClient

        client = QdrantClient(path=str(qdrant_path))
        if not client.collection_exists(config.QDRANT_COLLECTION):
            fail(f"Qdrant collection 不存在: {config.QDRANT_COLLECTION}")
        else:
            count = client.count(config.QDRANT_COLLECTION, exact=True).count
            if count == 7000:
                ok(f"Qdrant collection 可读取，向量数: {count}")
            else:
                fail(f"Qdrant 向量数量异常: {count}，预期 7000")
    except Exception as exc:
        fail(f"Qdrant 本地索引无法打开: {exc}")
    finally:
        if client is not None:
            client.close()
        if not lock_existed and lock_path.exists():
            try:
                lock_path.unlink()
            except OSError:
                warn(f"自检后未能删除临时锁文件: {lock_path}")

    try:
        from src.indexer import get_index_staleness

        reasons = get_index_staleness()
        if reasons:
            warn("索引 manifest 可能过期: " + "；".join(reasons))
        else:
            ok("索引 manifest 与知识库文档一致")
    except Exception as exc:
        fail(f"索引 manifest 校验失败: {exc}")


def main() -> int:
    print(f"项目目录: {PROJECT_ROOT}")
    check_environment()
    check_files()
    check_index()
    print("\n=== 自检结论 ===")
    if WARNINGS:
        print(f"警告: {len(WARNINGS)} 项")
    if ERRORS:
        print(f"失败: {len(ERRORS)} 项，请修复后再启动")
        return 1
    print("通过：AutoDL 基础运行条件已满足")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

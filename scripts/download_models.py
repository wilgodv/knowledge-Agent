# -*- coding: utf-8 -*-
"""通过 modelscope 下载 bge-large-zh-v1.5 和 bge-reranker-v2-m3 到本地 models 目录。"""
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config


MODELS_DIR = Path(config.MODELS_DIR)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

from modelscope import snapshot_download

MODELS = [
    ('BAAI/bge-large-zh-v1.5', 'bge-large-zh-v1.5'),
    ('BAAI/bge-reranker-v2-m3', 'bge-reranker-v2-m3'),
]

MODEL_EXTS = ('.bin', '.safetensors', '.onnx', '.pt')

for repo_id, local_name in MODELS:
    target = MODELS_DIR / local_name
    print(f'\n===== 开始下载 {repo_id} -> {target} =====', flush=True)
    # 只有存在实际模型权重文件才跳过
    if target.exists():
        has_weight = any(
            path.is_file() and path.suffix.lower() in MODEL_EXTS
            for path in target.rglob("*")
        )
        if has_weight:
            print(f'目录已存在模型权重，跳过: {target}', flush=True)
            continue
    path = snapshot_download(
        repo_id,
        local_dir=str(target),
    )
    print(f'完成: {repo_id} -> {path}', flush=True)

print('\n===== 全部下载完成 =====', flush=True)

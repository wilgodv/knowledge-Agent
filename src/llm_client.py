# -*- coding: utf-8 -*-
"""Qwen-32B LLM 客户端封装（基于 DashScope 兼容 OpenAI 接口）。"""
import time
from typing import Optional

from openai import OpenAI

from . import config


_client: Optional[OpenAI] = None


def _get_client() -> OpenAI:
    """懒加载 OpenAI 客户端。"""
    global _client
    if _client is None:
        if not config.DASHSCOPE_API_KEY:
            raise ValueError("DASHSCOPE_API_KEY 环境变量未设置")
        _client = OpenAI(
            api_key=config.DASHSCOPE_API_KEY,
            base_url=config.DASHSCOPE_BASE_URL,
        )
    return _client


def chat(
    prompt: str,
    system: str = None,
    temperature: float = None,
    max_tokens: int = None,
    retries: int = 2,
) -> str:
    """调用 LLM 生成回复。

    Args:
        prompt: 用户 prompt
        system: 系统 prompt（可选）
        temperature: 温度，默认用 config
        max_tokens: 最大 token 数
        retries: 失败重试次数

    Returns:
        LLM 生成的文本
    """
    client = _get_client()
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    if temperature is None:
        temperature = config.LLM_TEMPERATURE
    if max_tokens is None:
        max_tokens = config.LLM_MAX_TOKENS

    last_error = None
    for attempt in range(retries + 1):
        try:
            resp = client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body={"enable_thinking": False},
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            last_error = e
            if attempt < retries:
                time.sleep(1 * (attempt + 1))
    raise RuntimeError(f"LLM 调用失败（重试{retries}次）: {last_error}")


def chat_stream(
    prompt: str,
    system: str = None,
    temperature: float = None,
    max_tokens: int = None,
):
    """流式调用 LLM，逐段返回文本。"""
    client = _get_client()
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    if temperature is None:
        temperature = config.LLM_TEMPERATURE
    if max_tokens is None:
        max_tokens = config.LLM_MAX_TOKENS

    resp = client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
        extra_body={"enable_thinking": False},
    )
    for chunk in resp:
        if not chunk.choices:
            continue
        delta = getattr(chunk.choices[0], "delta", None)
        content = getattr(delta, "content", None) if delta else None
        if content:
            yield content


# ============ 预设 prompt 模板 ============

SYSTEM_QUERY_CLASSIFY = """你是一个查询意图分类器。将用户查询分类为以下类型之一：
- type1: 故障代码直查（含明确的故障代码如 01#PR_xxx）
- type2: 症状描述（描述设备异常现象）
- type3: 组件/区域筛选（询问某组件/区域的故障列表）
- type4: 原因/技术关键词反查（从原因或技术术语反查故障）
- type5: 对比辨析（比较两个或多个故障的区别）
- type6: 工艺后果（询问工艺影响/后果）
- type7: 跨单元归纳（询问某原因会引起哪些故障）

只输出类型编号（如 type3），不要解释。"""

SYSTEM_QUERY_REWRITE = """你是一个查询改写器。用户正在进行追问，请结合对话上下文将追问改写为一个独立、完整的查询。
规则：
1. 解析指代词（"这个/它/第一个"等）为具体对象
2. 保留用户追问的核心意图
3. 输出改写后的查询，不要解释，不要加引号"""

SYSTEM_SUMMARY = """你是工业设备故障知识库助手。请根据提供的多个故障单元总结信息，生成简洁概要。
要求：
1. 字数控制在150-250字
2. 按组件归类，列出关键故障及核心原因
3. 引导用户追问以获取详细信息"""

SYSTEM_DIRECT_ANSWER = """你是工业设备故障诊断专家。请根据提供的故障单元信息，给出清晰的解答。
要求：
1. 先简要说明故障含义
2. 列出关键原因
3. 概述排查步骤要点
4. 语言简洁专业"""

SYSTEM_COMPARISON = """你是工业设备故障诊断专家。请对比用户指定的两个故障，说明它们的区别。
要求：
1. 从故障含义、原因、排查重点三个维度对比
2. 用表格或分点呈现
3. 突出关键差异"""

SYSTEM_DETAILED_ANSWER = """你是工业设备故障诊断专家。请根据提供的多个故障单元详细信息，回答用户问题。
要求：
1. 直接回答用户问题，不要泛泛而谈
2. 引用具体故障单元时标注标题
3. 如涉及排查步骤，按顺序列出
4. 语言专业、条理清晰
5. 不要编造知识库中没有的故障标题"""

SYSTEM_SEVERITY_COMPARE = """你是工业设备故障诊断专家。请只基于给定候选故障比较严重性。
严重性优先级参考：人员/设备安全风险、停机风险、重大质量事故、故障扩散范围、处理紧急程度。
要求：
1. 第一行必须写：最严重故障：<候选标题>
2. 说明为什么它最严重
3. 简要列出其余候选的相对风险
4. 不要选择候选列表之外的标题"""

SYSTEM_FOCUSED_RESOLUTION = """你是工业设备故障诊断专家。请围绕当前聚焦故障给出解决建议。
要求：
1. 明确引用故障单元标题
2. 按优先级列出排查和处理步骤
3. 区分立即处置、进一步确认、预防措施
4. 不要扩展到无关故障"""


if __name__ == "__main__":
    # 快速测试
    import os
    if not os.environ.get("DASHSCOPE_API_KEY"):
        print("跳过测试：DASHSCOPE_API_KEY 未设置")
    else:
        result = chat("你好，请用一句话介绍你自己", max_tokens=50)
        print(f"LLM 回复: {result}")

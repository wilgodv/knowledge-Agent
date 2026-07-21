# -*- coding: utf-8 -*-
"""追问改写：解析指代词，生成独立完整查询。"""
import re
from typing import Optional

from . import config
from .llm_client import chat, SYSTEM_QUERY_REWRITE


def rewrite_query(
    follow_up: str,
    context: str,
    use_llm: bool = True,
) -> str:
    """追问改写。

    Args:
        follow_up: 用户追问文本
        context: 对话上下文（来自 memory.get_rewrite_context()）
        use_llm: 是否使用 LLM 改写（False 则用规则改写）

    Returns:
        改写后的独立查询
    """
    if use_llm:
        return _rewrite_by_llm(follow_up, context)
    else:
        return _rewrite_by_rules(follow_up, context)


def _rewrite_by_llm(follow_up: str, context: str) -> str:
    """LLM 改写。"""
    prompt = f"""对话上下文：
{context}

用户追问：{follow_up}

请将追问改写为一个独立、完整的查询（解析指代词，保留追问意图）："""

    result = chat(prompt, system=SYSTEM_QUERY_REWRITE, max_tokens=100, temperature=0.1)
    result = result.strip().strip('"').strip("'")

    # 如果改写失败或太长，回退到原始追问
    if not result or len(result) > 200:
        return follow_up

    return result


def _rewrite_by_rules(follow_up: str, context: str) -> str:
    """规则改写（简单回退方案）。"""
    # 提取上下文中的故障代码
    codes = re.findall(r'\d+#[A-Z]+_\S+?(?:异常|偏差异常|TRG异常)', context)

    # 如果追问含指代词且有上下文故障代码
    pronouns = ["这个", "它", "该", "此", "第一个", "第二个", "上面"]
    has_pronoun = any(p in follow_up for p in pronouns)

    if codes and has_pronoun:
        # 用第一个代码替换指代
        rewritten = follow_up
        for p in pronouns:
            rewritten = rewritten.replace(p, codes[0])
        return rewritten

    return follow_up


def detect_topic_switch(
    original_query: str,
    new_query: str,
    follow_up: str = None,
    threshold: float = None,
) -> bool:
    """检测是否切换主题。

    优先规则（按顺序判定，命中即返回）：
    1. 若追问原文含指代词 → 非话题切换（一定在追问上文）
    2. 若追问为短查询（≤8字）且无故障代码 → 非话题切换（太短无法独立成问）
    3. 否则用 Jaccard 关键词重叠度判断

    Args:
        original_query: 首轮原始查询
        new_query: LLM 改写后的查询
        follow_up: 用户追问原文（用于指代词/短查询检测）
        threshold: Jaccard 相似度阈值

    Returns:
        True 表示切换了主题（应重新走完整流程）
    """
    if follow_up:
        # 规则1：指代词优先判定
        pronouns = [
            "这个", "那个", "它", "其", "该", "此", "上述", "上面",
            "前面", "刚才", "第一个", "第二个", "第三个", "最后一个",
            "这种", "那种",
        ]
        if any(p in follow_up for p in pronouns):
            return False

        # 规则2：短查询无故障代码 → 依赖上下文的追问
        import re
        has_fault_code = bool(re.search(r'\d+#[A-Z]+_', follow_up))
        if len(follow_up) <= 8 and not has_fault_code:
            return False

    if threshold is None:
        threshold = config.TOPIC_SWITCH_SIM_THRESHOLD

    # Jaccard 相似度
    import jieba
    orig_words = set(w for w in jieba.lcut(original_query) if len(w) > 1)
    new_words = set(w for w in jieba.lcut(new_query) if len(w) > 1)

    if not orig_words or not new_words:
        return True

    intersection = orig_words & new_words
    union = orig_words | new_words
    similarity = len(intersection) / len(union)

    return similarity < threshold


if __name__ == "__main__":
    # 测试
    context = """首屏摘要: 命中3个故障: 01#PR_关闭压力_TRG异常(参数设定错误), 01#PR_关闭压力偏差异常(传感器失准), 01#PR_关闭压力异常(液压泄漏)
原始查询: 01号PR关闭压力异常
上一轮用户: 01号PR关闭压力异常"""

    follow_ups = [
        "第一个的排查步骤呢？",
        "它的原因是什么？",
        "这个故障怎么处理？",
    ]

    print("追问改写测试（规则）:")
    for fu in follow_ups:
        rewritten = _rewrite_by_rules(fu, context)
        print(f"  [{fu}] -> [{rewritten}]")

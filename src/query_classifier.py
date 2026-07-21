# -*- coding: utf-8 -*-
"""查询意图分类：规则优先 + LLM 兜底。"""
import re
from typing import Optional

from . import config
from .llm_client import chat, SYSTEM_QUERY_CLASSIFY


# ============ 规则匹配 ============

# 故障代码模式
FAULT_CODE_PATTERN = re.compile(r'[A-Za-z0-9#_\u4e00-\u9fff（）()]+?(偏差异常|TRG异常|异常)')

# 对比关键词
COMPARISON_KEYWORDS = ["区别", "对比", "和.*比", "vs", "差异", "不同"]

# 归纳关键词
SUMMARY_KEYWORDS = ["哪些", "都有", "汇总", "所有", "总结", "涉及", "引起哪些", "导致哪些"]

# 组件关键词
COMPONENT_KEYWORDS = {
    "PR": ["PR", "拉矫机", "拉矫", "夹送辊"],
    "SEG": ["SEG", "扇形段", "段扇形"],
    "MD": ["MD", "结晶器", "调宽", "宽面", "磁尺"],
    "CH": ["CH2", "CH3", "MD振动", "振动"],
    "SECONDARY_COOLING": ["二冷水", "二冷气", "二冷"],
    "DUMMY_BAR": ["引锭头", "引锭杆", "引锭杆卷扬", "引锭"],
    "ARC": ["内弧", "外弧", "左侧", "右侧", "热电偶"],
    "UTILITY": ["压缩空气", "仪表气"],
}

# 技术术语关键词
TECH_TERMS = ["OB86", "OB87", "PID", "PLC", "HMI", "L1", "L2", "AD", "DA",
              "传感器", "比例阀", "变频器", "通讯", "断线", "零点漂移",
              "液压", "液压系统污染", "污染", "油温", "油位", "电机", "编码器",
              "限位", "蓄能器", "热电偶", "磁尺", "锥度", "调宽", "二冷水", "二冷气"]

# 症状关键词
SYMPTOM_KEYWORDS = ["怎么办", "怎么处理", "怎么排查", "不上", "不下", "异常",
                    "偏高", "偏低", "不稳定", "抖动", "跳变", "丢失", "失败",
                    "无法", "不能", "卡住", "报警"]


def classify_by_rules(query: str) -> Optional[str]:
    """规则分类，返回 type1-type7 或 None（需 LLM 兜底）。

    type1: 故障代码直查
    type2: 症状描述
    type3: 组件/区域筛选
    type4: 原因/技术关键词反查
    type5: 对比辨析
    type6: 工艺后果
    type7: 跨单元归纳
    """
    q = query.strip()

    # type1: 含故障代码
    if FAULT_CODE_PATTERN.search(q):
        # 如果同时含对比关键词，可能是 type5
        for kw in COMPARISON_KEYWORDS:
            if re.search(kw, q):
                return "type5"
        return "type1"

    # type5: 对比辨析
    for kw in COMPARISON_KEYWORDS:
        if re.search(kw, q):
            return "type5"

    # type7: 跨单元归纳（"哪些/都有" + 原因/技术术语）
    has_summary_kw = any(kw in q for kw in SUMMARY_KEYWORDS)
    if has_summary_kw:
        # 如果是问"某组件有哪些故障" → type3
        has_component = any(
            any(ck in q for ck in keywords)
            for keywords in COMPONENT_KEYWORDS.values()
        )
        has_tech = any(term in q for term in TECH_TERMS)
        if has_tech and not has_component:
            return "type7"
        if has_component and not has_tech:
            return "type3"
        return "type7"

    # type3: 组件/区域筛选（含组件名 + 筛选意图）
    has_component = any(
        any(ck in q for ck in keywords)
        for keywords in COMPONENT_KEYWORDS.values()
    )
    if has_component and any(kw in q for kw in ["故障", "异常", "问题", "列表", "汇总", "都有"]):
        return "type3"

    # type2: 症状描述（强求助词优先，避免被 type4 吸走）
    # “怎么办/怎么处理/怎么排查/无法/不能”等是 type2 强特征
    strong_symptom = ["怎么办", "怎么处理", "怎么排查", "无法", "不能", "不上", "不下", "卡住"]
    if any(kw in q for kw in strong_symptom):
        return "type2"

    # type6: 工艺后果（含工艺术语）
    process_terms = ["铸坯", "鼓肚", "中心偏析", "裂纹", "漏钢", "停机", "质量", "后果", "风险"]
    if any(term in q for term in process_terms):
        return "type6"

    # type4: 原因/技术关键词反查（去掉“处理”，避免与 type2 冲突）
    has_tech = any(term in q for term in TECH_TERMS)
    if has_tech and any(kw in q for kw in ["什么", "原因", "引起", "导致", "故障"]):
        return "type4"

    # type2: 症状描述（弱症状词兜底）
    if any(kw in q for kw in SYMPTOM_KEYWORDS):
        return "type2"

    # 无法确定，需 LLM 兜底
    return None


def classify_by_llm(query: str) -> str:
    """LLM 分类兜底。"""
    prompt = f"用户查询：{query}\n\n请分类（只输出 type1-type7 之一）："
    result = chat(prompt, system=SYSTEM_QUERY_CLASSIFY, max_tokens=20, temperature=0.1)
    result = result.strip().lower()

    # 提取 typeX
    m = re.search(r'type[1-7]', result)
    if m:
        return m.group(0)

    # 默认归为 type2
    return "type2"


def classify(query: str) -> str:
    """查询意图分类（规则优先 + LLM 兜底）。

    Returns:
        type1-type7 之一
    """
    result = classify_by_rules(query)
    if result:
        return result
    return classify_by_llm(query)


# ============ 判断是否需要两阶段流程 ============

def should_use_two_stage(intent: str, hit_count: int = 0) -> bool:
    """判断是否走两阶段流程。

    type1: 直接答
    type5: 直接对比答
    type4: ≤3 直接答，>3 两阶段
    type2/3/6/7: 两阶段
    """
    if intent in ("type1", "type5"):
        return False
    if intent == "type4" and hit_count <= config.DIRECT_ANSWER_THRESHOLD:
        return False
    return True


if __name__ == "__main__":
    # 规则分类测试
    test_queries = [
        ("01#PR_关闭压力_TRG异常 怎么处理", "type1"),
        ("01#PR_关闭压力_TRG异常 和 关闭压力异常 有什么区别", "type5"),
        ("1号SEG油缸有哪些故障", "type3"),
        ("OB86通讯中断是什么故障", "type4"),
        ("零点漂移会引起哪些故障", "type7"),
        ("液压缸关闭压力上不去怎么办", "type2"),
        ("铸坯鼓肚可能是什么原因", "type6"),
        ("01号拉矫机故障汇总", "type3"),
    ]
    print("规则分类测试:")
    for q, expected in test_queries:
        result = classify_by_rules(q)
        status = "OK" if result == expected else "XX"
        print(f"  {status} [{result or 'None'}] (期望 {expected}) {q}")

# -*- coding: utf-8 -*-
"""对话记忆模块：管理单会话对话状态。

turns[0] 始终为最近一个新问题，turns[1:] 为其后的追问链。
主题切换时 reset()，新问题成为 turns[0]。
"""
from dataclasses import dataclass
from typing import List, Optional

from . import config


@dataclass
class Turn:
    """单轮对话记录。"""
    query: str                          # 用户原始查询
    rewritten_query: Optional[str]      # 改写后查询（新问题为 None）
    intent: str                         # 意图类型 type1-type7
    response: str                       # LLM 回复
    candidate_titles: List[str]         # 该轮命中的标题列表
    candidate_infos: List[dict]         # 该轮候选元信息（供追问比较/聚焦）
    focus_title: Optional[str]           # 该轮聚焦的故障标题
    focus_unit_id: Optional[int]         # 该轮聚焦的故障单元
    stage: str                          # "new" / "follow_up"


class ConversationMemory:
    """单会话对话状态管理。

    支持无上限连续追问：超过 max_turns 时压缩，保留新问题 + 最近若干轮。
    """

    def __init__(self, max_turns: int = None):
        self.max_turns = max_turns or config.MEMORY_MAX_TURNS
        self.turns: List[Turn] = []
        self.current_stage: str = "new"
        self.current_topic: str = ""
        self.current_focus_title: str = ""
        self.current_focus_unit_id: Optional[int] = None
        self.last_candidate_infos: List[dict] = []

    def is_first_turn(self) -> bool:
        """是否首轮查询。"""
        return len(self.turns) == 0

    def add_turn(
        self,
        query: str,
        rewritten_query: str = None,
        intent: str = None,
        response: str = "",
        candidate_titles: List[str] = None,
        candidate_infos: List[dict] = None,
        focus_title: str = None,
        focus_unit_id: int = None,
        stage: str = "new",
    ):
        """记录一轮对话。"""
        turn = Turn(
            query=query,
            rewritten_query=rewritten_query,
            intent=intent or "",
            response=response,
            candidate_titles=candidate_titles or [],
            candidate_infos=candidate_infos or [],
            focus_title=focus_title,
            focus_unit_id=focus_unit_id,
            stage=stage,
        )
        self.turns.append(turn)
        self.current_stage = "follow_up"
        if stage == "new":
            self.current_topic = rewritten_query or query
        elif rewritten_query:
            self.current_topic = rewritten_query
        if candidate_infos:
            self.last_candidate_infos = candidate_infos
        if focus_title:
            self.current_focus_title = focus_title
            self.current_focus_unit_id = focus_unit_id

        # 超过最大轮次，压缩（保留新问题 + 最近几轮）
        if len(self.turns) > self.max_turns:
            self._compress()

    def get_llm_context(self) -> str:
        """拼接给 LLM 的对话上下文：新问题 + 最近追问链。"""
        if not self.turns:
            return ""

        parts = []
        # 原始新问题（turns[0] 始终保留）
        first = self.turns[0]
        parts.append(f"【原始问题】{first.query}")
        if self.current_topic:
            parts.append(f"【当前主题】{self.current_topic}")
        if self.current_focus_title:
            parts.append(f"【当前聚焦故障】{self.current_focus_title}")
        if first.response and first != self.turns[-1]:
            parts.append(f"【回答】{first.response[:300]}")

        # 最近追问链（最多3轮，避免 token 膨胀）
        recent_follow_ups = self.turns[1:][-3:]
        for t in recent_follow_ups:
            q = t.rewritten_query or t.query
            parts.append(f"【用户追问】{q}")
            if t.response and t != self.turns[-1]:
                parts.append(f"【回答】{t.response[:200]}")

        return "\n\n".join(parts)

    def get_rewrite_context(self) -> str:
        """供追问改写使用的上下文：新问题 + 最近追问链。"""
        if not self.turns:
            return ""

        parts = []
        first = self.turns[0]
        parts.append(f"原始查询: {first.query}")
        if self.current_topic:
            parts.append(f"当前主题: {self.current_topic}")
        if self.current_focus_title:
            parts.append(f"当前聚焦故障: {self.current_focus_title}")
        if self.last_candidate_infos:
            titles = [item.get("title", "") for item in self.last_candidate_infos[:8]]
            parts.append("上一轮候选: " + "；".join(t for t in titles if t))

        # 最近追问链（最多3轮）
        recent_follow_ups = self.turns[1:][-3:]
        for t in recent_follow_ups:
            q = t.rewritten_query or t.query
            parts.append(f"用户追问: {q}")
            if t.response:
                parts.append(f"助手回答: {t.response[:200]}")

        return "\n".join(parts)

    def _compress(self):
        """压缩历史：保留新问题 + 最近 N-1 轮。"""
        first = self.turns[0]
        recent = self.turns[-(self.max_turns - 1):]
        self.turns = [first] + recent

    def reset(self):
        """重置会话（主题切换时调用）。"""
        self.turns = []
        self.current_stage = "new"
        self.current_topic = ""
        self.current_focus_title = ""
        self.current_focus_unit_id = None
        self.last_candidate_infos = []

    def get_focus_candidate(self) -> Optional[dict]:
        """返回当前聚焦故障对应的候选信息。"""
        if self.current_focus_unit_id is None:
            return None
        for item in self.last_candidate_infos:
            if item.get("unit_id") == self.current_focus_unit_id:
                return item
        return None

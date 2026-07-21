# -*- coding: utf-8 -*-
"""RAG 主流程编排：新问题/追问 → 三路检索 → 重排 → LLM回答。

统一流程：
  新问题: 意图分类 → 三路检索(25) → cross-encoder 重排(Top 6) → LLM 回答
  追问:   改写 → 主题切换检测 → 三路检索(25) → cross-encoder 重排(Top 6) → LLM 回答

追问上下文关联：turns[0]=最近新问题，turns[1:]=追问链，支持无上限连续追问。
"""
import re
import time
from typing import List, Optional

from . import config
from .memory import ConversationMemory
from .query_classifier import classify, classify_by_rules
from .query_rewriter import rewrite_query, detect_topic_switch
from .retriever import retrieve, RetrievalResult
from .reranker import rerank_with_metadata
from .llm_client import (
    chat,
    chat_stream,
    SYSTEM_DETAILED_ANSWER,
    SYSTEM_SEVERITY_COMPARE,
    SYSTEM_FOCUSED_RESOLUTION,
)
from .document_processor import ParentChunk


class RAGPipeline:
    """RAG 主流程编排器。"""

    def __init__(self):
        self.memory = ConversationMemory()
        self.last_debug = None  # 供前端展示的检索详情

    def answer(self, query: str) -> str:
        """处理用户查询，返回响应文本。"""
        query = query.strip()
        if not query:
            return "请输入您的问题。"
        self.last_debug = None  # 清空上一轮检索详情

        if self._is_chitchat(query):
            return self._answer_chitchat()

        if not self.memory.is_first_turn():
            return self._handle_follow_up(query)

        return self._handle_new_query(query)

    def answer_events(self, query: str):
        """处理用户查询，按阶段流式产出状态、证据和回答片段。"""
        query = query.strip()
        if not query:
            yield {"type": "done", "answer": "请输入您的问题。", "debug": None}
            return

        self.last_debug = None
        if self._is_chitchat(query):
            yield {"type": "status", "step": "done", "label": "完成"}
            yield {"type": "done", "answer": self._answer_chitchat(), "debug": None}
            return

        if self.memory.is_first_turn():
            yield from self._handle_new_query_events(query)
        else:
            yield from self._handle_follow_up_events(query)

    # ============ 新问题处理 ============

    def _handle_new_query(self, query: str) -> str:
        """新问题：意图分类 → 三路检索 → 重排 → LLM回答。"""
        intent = classify(query)
        results, entities = retrieve(query)

        if not results:
            self.memory.add_turn(query, intent=intent, response="未找到", stage="new")
            return "未找到相关故障信息，请尝试更具体的关键词（如故障代码、组件名称等）。"

        return self._rerank_and_answer(query, query, results, intent, entities, "new")

    def _handle_new_query_events(self, query: str):
        """新问题流式处理。"""
        yield {"type": "status", "step": "classify", "label": "识别问题意图"}
        intent = classify(query)

        yield {"type": "status", "step": "retrieve", "label": "三路召回：标题、关键词、语义"}
        started = time.perf_counter()
        results, entities = retrieve(query)
        print(f"[TIMING] retrieve stage=new results={len(results)} sec={time.perf_counter() - started:.2f}")

        if not results:
            answer = "未找到相关故障信息，请尝试更具体的关键词（如故障代码、组件名称等）。"
            self.memory.add_turn(query, intent=intent, response=answer, stage="new")
            yield {"type": "done", "answer": answer, "debug": None}
            return

        yield from self._rerank_and_answer_events(
            query, query, results, intent, entities, "new", llm_calls_estimate=1
        )

    # ============ 追问处理 ============

    def _handle_follow_up(self, follow_up: str) -> str:
        """追问：改写 → 主题切换检测 → 三路检索 → 重排 → LLM回答。"""
        if self._is_explicit_new_topic(follow_up):
            self.memory.reset()
            return self._handle_new_query(follow_up)

        if self._is_severity_question(follow_up) and self.memory.last_candidate_infos:
            return self._answer_severity_from_previous(follow_up)

        if self._is_resolution_question(follow_up):
            focus = self.memory.get_focus_candidate()
            if focus:
                return self._answer_focus_resolution(follow_up, focus)

        # 1. 追问改写
        rewrite_context = self.memory.get_rewrite_context()
        rewritten = rewrite_query(follow_up, rewrite_context)

        # 2. 主题切换检测
        original_query = self.memory.turns[0].query if self.memory.turns else ""
        is_switch = detect_topic_switch(original_query, rewritten, follow_up=follow_up)

        if is_switch:
            # 切换主题：重置记忆，走新问题流程
            self.memory.reset()
            return self._handle_new_query(rewritten)

        # 3. 三路检索（用改写后的查询重新检索）
        results, entities = retrieve(rewritten)

        if not results:
            return f"未找到与「{rewritten}」相关的故障信息。"

        intent = classify(rewritten)
        return self._rerank_and_answer(follow_up, rewritten, results, intent, entities, "follow_up")

    def _handle_follow_up_events(self, follow_up: str):
        """追问流式处理。"""
        yield {"type": "status", "step": "rewrite", "label": "识别追问上下文"}

        if self._is_explicit_new_topic(follow_up):
            self.memory.reset()
            yield {"type": "status", "step": "classify", "label": "检测到新主题，重新识别"}
            yield from self._handle_new_query_events(follow_up)
            return

        if self._is_severity_question(follow_up) and self.memory.last_candidate_infos:
            yield from self._answer_severity_from_previous_events(follow_up)
            return

        if self._is_resolution_question(follow_up):
            focus = self.memory.get_focus_candidate()
            if focus:
                yield from self._answer_focus_resolution_events(follow_up, focus)
                return

        fast_rewrite = self._fast_rewrite_followup(follow_up)
        used_llm_rewrite = False
        if fast_rewrite:
            rewritten = fast_rewrite
            yield {
                "type": "status",
                "step": "rewrite",
                "label": f"查询改写：{rewritten}",
            }
        else:
            used_llm_rewrite = True
            rewrite_context = self.memory.get_rewrite_context()
            rewritten = rewrite_query(follow_up, rewrite_context)
            yield {
                "type": "status",
                "step": "rewrite",
                "label": f"查询改写：{rewritten}",
            }

        original_query = self.memory.turns[0].query if self.memory.turns else ""
        is_switch = detect_topic_switch(original_query, rewritten, follow_up=follow_up)

        if is_switch:
            self.memory.reset()
            yield {"type": "status", "step": "classify", "label": "检测到新主题，重新识别"}
            yield from self._handle_new_query_events(rewritten)
            return

        yield {"type": "status", "step": "retrieve", "label": "三路召回：标题、关键词、语义"}
        started = time.perf_counter()
        results, entities = retrieve(rewritten)
        print(
            f"[TIMING] retrieve stage=follow_up results={len(results)} "
            f"sec={time.perf_counter() - started:.2f}"
        )
        if not results:
            answer = f"未找到与「{rewritten}」相关的故障信息。"
            yield {"type": "done", "answer": answer, "debug": None}
            return

        yield {"type": "status", "step": "classify", "label": "确认追问意图"}
        intent = classify(rewritten)
        yield from self._rerank_and_answer_events(
            follow_up,
            rewritten,
            results,
            intent,
            entities,
            "follow_up",
            llm_calls_estimate=2 if used_llm_rewrite else 1,
        )

    # ============ 统一：重排 + LLM回答 ============

    def _rerank_and_answer(
        self,
        original_query: str,
        rewritten_query: str,
        results: List[RetrievalResult],
        intent: str,
        entities: dict,
        stage: str,
    ) -> str:
        """统一流程：cross-encoder 重排 Top 6 → LLM 详细回答。"""
        candidates = results[:config.STAGE1_CANDIDATES]

        # 构建重排输入
        items = []
        for r in candidates:
            items.append({
                "unit_id": r.unit_id,
                "title": r.title,
                "summary": self._build_rerank_text(r),
                "parent": r.parent,
                "retrieval_score": r.score,
                "retrieval_source": r.source,
                "rerank_section_type": getattr(r, "section_type", "") or "",
            })

        # cross-encoder 重排
        reranked = rerank_with_metadata(
            query=rewritten_query,
            items=items,
            doc_key="summary",
            top_k=config.STAGE2_TOP_K,
        )

        if not reranked:
            return "重排失败，请重新提问。"

        # 存储结构化检索详情（供前端双栏展示）
        reranked_ids = {item["unit_id"] for item in reranked}
        self.last_debug = {
            "stage": stage,
            "intent": intent,
            "entities": entities,
            "original_query": original_query,
            "rewritten_query": rewritten_query if stage == "follow_up" else None,
            "context_topic": self.memory.current_topic,
            "used_previous_candidates": False,
            "current_focus_title": self.memory.current_focus_title,
            "fused_25": [
                {
                    "rank": i + 1,
                    "title": r.title,
                    "score": round(r.score, 6),
                    "source": r.source,
                    "in_top6": r.unit_id in reranked_ids,
                }
                for i, r in enumerate(candidates)
            ],
            "reranked_6": [
                {
                    "rank": i + 1,
                    "title": item["title"],
                    "rerank_score": round(item["rerank_score"], 4),
                    "retrieval_score": round(item["retrieval_score"], 6),
                    "source": item["retrieval_source"],
                    "section_type": item.get("rerank_section_type", ""),
                }
                for i, item in enumerate(reranked)
            ],
        }

        # 构建 LLM 上下文
        context_parts = []
        for item in reranked:
            p = item["parent"]
            context_parts.append(self._format_parent_for_llm(p))

        # 追问时附带对话历史
        if stage == "follow_up":
            llm_context = self.memory.get_llm_context()
            prompt = f"""对话上下文：
{llm_context}

用户追问：{original_query}（改写为：{rewritten_query}）

以下是重排后最相关的 {len(reranked)} 个故障单元完整信息：

{chr(10).join(context_parts)}

请根据以上信息详细回答用户问题："""
        else:
            prompt = f"""用户查询：{rewritten_query}

以下是检索重排后最相关的 {len(reranked)} 个故障单元完整信息：

{chr(10).join(context_parts)}

请根据以上信息详细回答用户问题："""

        try:
            answer = chat(prompt, system=SYSTEM_DETAILED_ANSWER, max_tokens=1200)
        except Exception as e:
            answer = "回答生成暂时失败，请稍后重试或检查大模型 API 配置。"

        candidate_infos = self._candidate_infos_from_reranked(reranked)
        focus_title, focus_unit_id = self._infer_focus_from_answer(answer, candidate_infos)

        # 更新记忆
        self.memory.add_turn(
            query=original_query,
            rewritten_query=rewritten_query if stage == "follow_up" else None,
            intent=intent,
            response=answer,
            candidate_titles=[item["title"] for item in reranked],
            candidate_infos=candidate_infos,
            focus_title=focus_title,
            focus_unit_id=focus_unit_id,
            stage=stage,
        )

        return answer

    def _rerank_and_answer_events(
        self,
        original_query: str,
        rewritten_query: str,
        results: List[RetrievalResult],
        intent: str,
        entities: dict,
        stage: str,
        llm_calls_estimate: int = 1,
    ):
        """统一流式流程：重排 → 暴露证据 → 流式生成答案。"""
        candidates = results[:config.STAGE1_CANDIDATES]

        items = []
        for r in candidates:
            items.append({
                "unit_id": r.unit_id,
                "title": r.title,
                "summary": self._build_rerank_text(r),
                "parent": r.parent,
                "retrieval_score": r.score,
                "retrieval_source": r.source,
                "rerank_section_type": getattr(r, "section_type", "") or "",
            })

        yield {"type": "status", "step": "rerank", "label": "重排候选故障单元"}
        reranked = rerank_with_metadata(
            query=rewritten_query,
            items=items,
            doc_key="summary",
            top_k=config.STAGE2_TOP_K,
        )

        if not reranked:
            answer = "重排失败，请重新提问。"
            yield {"type": "done", "answer": answer, "debug": None}
            return

        reranked_ids = {item["unit_id"] for item in reranked}
        self.last_debug = {
            "stage": stage,
            "intent": intent,
            "entities": entities,
            "original_query": original_query,
            "rewritten_query": rewritten_query if stage == "follow_up" else None,
            "context_topic": self.memory.current_topic,
            "used_previous_candidates": False,
            "current_focus_title": self.memory.current_focus_title,
            "llm_calls_estimate": llm_calls_estimate,
            "fused_25": [
                {
                    "rank": i + 1,
                    "title": r.title,
                    "score": round(r.score, 6),
                    "source": r.source,
                    "in_top6": r.unit_id in reranked_ids,
                }
                for i, r in enumerate(candidates)
            ],
            "reranked_6": [
                {
                    "rank": i + 1,
                    "title": item["title"],
                    "rerank_score": round(item["rerank_score"], 4),
                    "retrieval_score": round(item["retrieval_score"], 6),
                    "source": item["retrieval_source"],
                    "section_type": item.get("rerank_section_type", ""),
                }
                for i, item in enumerate(reranked)
            ],
        }
        yield {"type": "debug", "debug": self.last_debug}

        context_parts = []
        for item in reranked:
            p = item["parent"]
            context_parts.append(self._format_parent_for_llm(p))

        if stage == "follow_up":
            llm_context = self.memory.get_llm_context()
            prompt = f"""对话上下文：
{llm_context}

用户追问：{original_query}（改写为：{rewritten_query}）

以下是重排后最相关的 {len(reranked)} 个故障单元完整信息：

{chr(10).join(context_parts)}

请根据以上信息详细回答用户问题："""
        else:
            prompt = f"""用户查询：{rewritten_query}

以下是检索重排后最相关的 {len(reranked)} 个故障单元完整信息：

{chr(10).join(context_parts)}

请根据以上信息详细回答用户问题："""

        yield {"type": "status", "step": "generate", "label": "大模型生成答案"}
        answer_parts = []
        try:
            for delta in chat_stream(prompt, system=SYSTEM_DETAILED_ANSWER, max_tokens=1200):
                answer_parts.append(delta)
                yield {"type": "delta", "text": delta}
            answer = "".join(answer_parts).strip()
            if not answer:
                answer = "回答生成为空，请稍后重试。"
                yield {"type": "delta", "text": answer}
        except Exception:
            answer = "回答生成暂时失败，请稍后重试或检查大模型 API 配置。"
            yield {"type": "delta", "text": answer}

        candidate_infos = self._candidate_infos_from_reranked(reranked)
        focus_title, focus_unit_id = self._infer_focus_from_answer(answer, candidate_infos)
        if self.last_debug is not None:
            self.last_debug["current_focus_title"] = focus_title or self.memory.current_focus_title

        self.memory.add_turn(
            query=original_query,
            rewritten_query=rewritten_query if stage == "follow_up" else None,
            intent=intent,
            response=answer,
            candidate_titles=[item["title"] for item in reranked],
            candidate_infos=candidate_infos,
            focus_title=focus_title,
            focus_unit_id=focus_unit_id,
            stage=stage,
        )

        yield {"type": "debug", "debug": self.last_debug}
        yield {"type": "done", "answer": answer, "debug": self.last_debug}

    # ============ 评测专用：只跑到重排，不生成答案 ============

    def dry_run_query(self, query: str, allow_llm_rewrite: bool = False) -> dict:
        """评测专用 dry-run：分类/改写/召回/重排，不调用最终答案生成。"""
        query = (query or "").strip()
        started = time.perf_counter()
        self.last_debug = None
        if not query:
            return {
                "ok": False,
                "query": query,
                "error": "empty query",
                "elapsed_sec": 0.0,
                "answer_generated": False,
            }

        try:
            if self._is_chitchat(query):
                return {
                    "ok": True,
                    "query": query,
                    "stage": "chitchat",
                    "intent": "chitchat",
                    "rewritten_query": None,
                    "debug": None,
                    "elapsed_sec": round(time.perf_counter() - started, 3),
                    "answer_generated": False,
                }

            if self.memory.is_first_turn():
                intent = classify_by_rules(query) or "type2"
                results, entities = retrieve(query)
                if not results:
                    self.memory.add_turn(query, intent=intent, response="[dry-run: no results]", stage="new")
                    return {
                        "ok": False,
                        "query": query,
                        "stage": "new",
                        "intent": intent,
                        "rewritten_query": query,
                        "entities": entities,
                        "error": "no retrieval results",
                        "elapsed_sec": round(time.perf_counter() - started, 3),
                        "answer_generated": False,
                    }
                data = self._dry_rerank_and_record(query, query, results, intent, entities, "new")
                data.update({
                    "ok": True,
                    "rewrite_strategy": "new_query",
                    "elapsed_sec": round(time.perf_counter() - started, 3),
                    "answer_generated": False,
                })
                return data

            follow_up = query
            if self._is_explicit_new_topic(follow_up):
                self.memory.reset()
                intent = classify_by_rules(follow_up) or "type2"
                results, entities = retrieve(follow_up)
                if not results:
                    self.memory.add_turn(follow_up, intent=intent, response="[dry-run: no results]", stage="new")
                    return {
                        "ok": False,
                        "query": follow_up,
                        "stage": "new",
                        "intent": intent,
                        "rewritten_query": follow_up,
                        "entities": entities,
                        "topic_switched": True,
                        "error": "no retrieval results",
                        "elapsed_sec": round(time.perf_counter() - started, 3),
                        "answer_generated": False,
                    }
                data = self._dry_rerank_and_record(follow_up, follow_up, results, intent, entities, "new")
                data.update({
                    "ok": True,
                    "rewrite_strategy": "explicit_new_topic",
                    "topic_switched": True,
                    "elapsed_sec": round(time.perf_counter() - started, 3),
                    "answer_generated": False,
                })
                return data

            if self._is_severity_question(follow_up) and self.memory.last_candidate_infos:
                candidates = self.memory.last_candidate_infos[:config.STAGE2_TOP_K]
                focus_title = candidates[0].get("title", "") if candidates else ""
                focus_unit_id = candidates[0].get("unit_id") if candidates else None
                self.last_debug = self._debug_from_candidates(
                    stage="follow_up",
                    intent="severity_compare",
                    original_query=follow_up,
                    rewritten_query=None,
                    candidates=candidates,
                    used_previous_candidates=True,
                    focus_title=focus_title,
                    llm_calls_estimate=0,
                )
                self.memory.add_turn(
                    query=follow_up,
                    intent="severity_compare",
                    response="[dry-run: severity compare]",
                    candidate_titles=[item.get("title", "") for item in candidates],
                    candidate_infos=candidates,
                    focus_title=focus_title,
                    focus_unit_id=focus_unit_id,
                    stage="follow_up",
                )
                return {
                    "ok": True,
                    "query": follow_up,
                    "stage": "follow_up",
                    "intent": "severity_compare",
                    "rewritten_query": None,
                    "rewrite_strategy": "previous_candidates",
                    "used_previous_candidates": True,
                    "debug": self.last_debug,
                    "elapsed_sec": round(time.perf_counter() - started, 3),
                    "answer_generated": False,
                }

            if self._is_resolution_question(follow_up):
                focus = self.memory.get_focus_candidate()
                if focus:
                    candidates = [focus]
                    focus_title = focus.get("title", "")
                    focus_unit_id = focus.get("unit_id")
                    self.last_debug = self._debug_from_candidates(
                        stage="follow_up",
                        intent="focused_resolution",
                        original_query=follow_up,
                        rewritten_query=None,
                        candidates=candidates,
                        used_previous_candidates=True,
                        focus_title=focus_title,
                        llm_calls_estimate=0,
                    )
                    self.memory.add_turn(
                        query=follow_up,
                        intent="focused_resolution",
                        response="[dry-run: focused resolution]",
                        candidate_titles=[focus_title],
                        candidate_infos=candidates,
                        focus_title=focus_title,
                        focus_unit_id=focus_unit_id,
                        stage="follow_up",
                    )
                    return {
                        "ok": True,
                        "query": follow_up,
                        "stage": "follow_up",
                        "intent": "focused_resolution",
                        "rewritten_query": None,
                        "rewrite_strategy": "focus_candidate",
                        "used_previous_candidates": True,
                        "debug": self.last_debug,
                        "elapsed_sec": round(time.perf_counter() - started, 3),
                        "answer_generated": False,
                    }

            fast_rewrite = self._fast_rewrite_followup(follow_up)
            rewrite_strategy = "fast_rule"
            if fast_rewrite:
                rewritten = fast_rewrite
            elif allow_llm_rewrite:
                rewritten = rewrite_query(follow_up, self.memory.get_rewrite_context(), use_llm=True)
                rewrite_strategy = "llm_rewrite"
            else:
                rule_rewrite = rewrite_query(follow_up, self.memory.get_rewrite_context(), use_llm=False)
                subject = self._current_subject()
                if rule_rewrite and rule_rewrite != follow_up:
                    rewritten = rule_rewrite
                    rewrite_strategy = "rule_rewrite"
                elif subject:
                    rewritten = f"{subject} {follow_up}"
                    rewrite_strategy = "subject_prefix"
                else:
                    rewritten = follow_up
                    rewrite_strategy = "original_followup"

            original_query = self.memory.turns[0].query if self.memory.turns else ""
            is_switch = detect_topic_switch(original_query, rewritten, follow_up=follow_up)
            if is_switch:
                self.memory.reset()
                stage = "new"
            else:
                stage = "follow_up"

            intent = classify_by_rules(rewritten) or "type2"
            results, entities = retrieve(rewritten)
            if not results:
                self.memory.add_turn(
                    follow_up,
                    rewritten_query=rewritten if stage == "follow_up" else None,
                    intent=intent,
                    response="[dry-run: no results]",
                    stage=stage,
                )
                return {
                    "ok": False,
                    "query": follow_up,
                    "stage": stage,
                    "intent": intent,
                    "rewritten_query": rewritten,
                    "rewrite_strategy": rewrite_strategy,
                    "topic_switched": is_switch,
                    "entities": entities,
                    "error": "no retrieval results",
                    "elapsed_sec": round(time.perf_counter() - started, 3),
                    "answer_generated": False,
                }

            data = self._dry_rerank_and_record(follow_up, rewritten, results, intent, entities, stage)
            data.update({
                "ok": True,
                "rewrite_strategy": rewrite_strategy,
                "topic_switched": is_switch,
                "elapsed_sec": round(time.perf_counter() - started, 3),
                "answer_generated": False,
            })
            return data
        except Exception as e:
            return {
                "ok": False,
                "query": query,
                "error": str(e),
                "elapsed_sec": round(time.perf_counter() - started, 3),
                "answer_generated": False,
            }

    def _dry_rerank_and_record(
        self,
        original_query: str,
        rewritten_query: str,
        results: List[RetrievalResult],
        intent: str,
        entities: dict,
        stage: str,
    ) -> dict:
        candidates = results[:config.STAGE1_CANDIDATES]
        items = []
        for r in candidates:
            items.append({
                "unit_id": r.unit_id,
                "title": r.title,
                "summary": self._build_rerank_text(r),
                "parent": r.parent,
                "retrieval_score": r.score,
                "retrieval_source": r.source,
                "rerank_section_type": getattr(r, "section_type", "") or "",
            })

        reranked = rerank_with_metadata(
            query=rewritten_query,
            items=items,
            doc_key="summary",
            top_k=config.STAGE2_TOP_K,
        )
        if not reranked:
            self.last_debug = None
            self.memory.add_turn(
                original_query,
                rewritten_query=rewritten_query if stage == "follow_up" else None,
                intent=intent,
                response="[dry-run: rerank failed]",
                stage=stage,
            )
            return {
                "query": original_query,
                "stage": stage,
                "intent": intent,
                "rewritten_query": rewritten_query,
                "entities": entities,
                "debug": None,
                "error": "rerank failed",
            }

        reranked_ids = {item["unit_id"] for item in reranked}
        self.last_debug = {
            "stage": stage,
            "intent": intent,
            "entities": entities,
            "original_query": original_query,
            "rewritten_query": rewritten_query if stage == "follow_up" else None,
            "context_topic": self.memory.current_topic,
            "used_previous_candidates": False,
            "current_focus_title": self.memory.current_focus_title,
            "llm_calls_estimate": 0,
            "fused_25": [
                {
                    "rank": i + 1,
                    "unit_id": r.unit_id,
                    "title": r.title,
                    "score": round(r.score, 6),
                    "source": r.source,
                    "in_top6": r.unit_id in reranked_ids,
                }
                for i, r in enumerate(candidates)
            ],
            "reranked_6": [
                {
                    "rank": i + 1,
                    "unit_id": item["unit_id"],
                    "title": item["title"],
                    "rerank_score": round(item["rerank_score"], 4),
                    "retrieval_score": round(item["retrieval_score"], 6),
                    "source": item["retrieval_source"],
                    "section_type": item.get("rerank_section_type", ""),
                }
                for i, item in enumerate(reranked)
            ],
        }

        candidate_infos = self._candidate_infos_from_reranked(reranked)
        focus_title = candidate_infos[0]["title"] if candidate_infos else None
        focus_unit_id = candidate_infos[0]["unit_id"] if candidate_infos else None
        if focus_title:
            self.last_debug["current_focus_title"] = focus_title

        self.memory.add_turn(
            query=original_query,
            rewritten_query=rewritten_query if stage == "follow_up" else None,
            intent=intent,
            response="[dry-run]",
            candidate_titles=[item["title"] for item in reranked],
            candidate_infos=candidate_infos,
            focus_title=focus_title,
            focus_unit_id=focus_unit_id,
            stage=stage,
        )

        return {
            "query": original_query,
            "stage": stage,
            "intent": intent,
            "rewritten_query": rewritten_query if stage == "follow_up" else None,
            "entities": entities,
            "debug": self.last_debug,
            "used_previous_candidates": False,
        }

    # ============ 追问专用处理 ============

    @staticmethod
    def _is_severity_question(query: str) -> bool:
        return any(k in query for k in ["最严重", "哪个严重", "哪一个严重", "优先处理哪个", "风险最大"])

    @staticmethod
    def _is_resolution_question(query: str) -> bool:
        return any(k in query for k in ["怎么解决", "怎么处理", "如何解决", "如何处理", "解决呢", "处理呢", "怎么排查"])

    @staticmethod
    def _is_chitchat(query: str) -> bool:
        q = query.strip().lower()
        return q in {
            "你好", "您好", "hello", "hi", "嗨", "在吗", "在不在",
            "谢谢", "感谢", "好的", "ok", "嗯", "嗯嗯",
        }

    @staticmethod
    def _answer_chitchat() -> str:
        return "您好，我可以帮您查询工业设备故障含义、原因、影响和排查处理建议。请直接输入故障现象、故障单元或点击演示问题开始。"

    @staticmethod
    def _has_context_marker(query: str) -> bool:
        return any(
            marker in query
            for marker in [
                "它", "这个", "那个", "该", "此", "上述", "上面", "前面",
                "刚才", "第一个", "第二个", "第三个", "最后一个", "这种", "那种",
            ]
        )

    def _is_explicit_new_topic(self, query: str) -> bool:
        """判断追问文本是否其实是一个新的独立主题。"""
        q = query.strip()
        if not q or self._has_context_marker(q):
            return False

        # “怎么排查/怎么解决呢”这类短句依赖上文；“二冷水压力异常怎么排查”是新主题。
        if self._is_resolution_question(q):
            subject = re.sub(
                r"(怎么排查|怎么解决|怎么处理|如何排查|如何解决|如何处理|解决呢|处理呢)",
                "",
                q,
            ).strip(" ，,。？?")
            if len(subject) >= 4 and any(k in subject for k in ["异常", "故障", "污染", "压力", "温度", "油位", "流量"]):
                return True

        explicit_patterns = [
            r".{2,}(异常|TRG异常|偏差异常)(是什么|怎么|原因|后果|影响|排查|处理|解决)?",
            r".{2,}(是什么故障|是什么问题|会造成什么后果|会引起哪些故障|涉及哪些故障单元)",
        ]
        return any(re.search(p, q) for p in explicit_patterns)

    def _answer_severity_from_previous(self, follow_up: str) -> str:
        """基于上一轮候选比较严重性，不重新盲检索全库。"""
        candidates = self.memory.last_candidate_infos[:config.STAGE2_TOP_K]
        prompt_parts = [
            f"当前主题：{self.memory.current_topic or '上一轮问题'}",
            f"用户追问：{follow_up}",
            "上一轮候选故障：",
        ]
        for idx, item in enumerate(candidates, 1):
            parent = item.get("parent")
            if not parent:
                continue
            prompt_parts.append(
                f"\n[{idx}] {parent.title}\n"
                f"核心含义与影响：{parent.sections[0] if len(parent.sections) > 0 else ''}\n"
                f"总结：{parent.sections[3] if len(parent.sections) > 3 else ''}"
            )
        prompt = "\n".join(prompt_parts)

        try:
            answer = chat(prompt, system=SYSTEM_SEVERITY_COMPARE, max_tokens=900)
        except Exception:
            answer = "严重性比较暂时失败，请稍后重试或检查大模型 API 配置。"

        focus_title, focus_unit_id = self._infer_focus_from_answer(answer, candidates)
        if not focus_title and candidates:
            focus_title = candidates[0].get("title")
            focus_unit_id = candidates[0].get("unit_id")

        self.last_debug = self._debug_from_candidates(
            stage="follow_up",
            intent="severity_compare",
            original_query=follow_up,
            rewritten_query=None,
            candidates=candidates,
            used_previous_candidates=True,
            focus_title=focus_title,
        )
        self.memory.add_turn(
            query=follow_up,
            rewritten_query=None,
            intent="severity_compare",
            response=answer,
            candidate_titles=[c.get("title", "") for c in candidates],
            candidate_infos=candidates,
            focus_title=focus_title,
            focus_unit_id=focus_unit_id,
            stage="follow_up",
        )
        return answer

    def _answer_focus_resolution(self, follow_up: str, focus: dict) -> str:
        """围绕当前聚焦故障回答解决方案。"""
        parent = focus.get("parent")
        if not parent:
            return "当前没有明确的聚焦故障，请先选择或追问一个具体故障。"

        prompt = f"""当前聚焦故障：{parent.title}
用户追问：{follow_up}

故障单元完整信息：
{self._format_parent_for_llm(parent)}

请回答该故障应如何排查和解决。"""
        try:
            answer = chat(prompt, system=SYSTEM_FOCUSED_RESOLUTION, max_tokens=1000)
        except Exception:
            answer = "解决方案生成暂时失败，请稍后重试或检查大模型 API 配置。"

        candidates = [focus]
        self.last_debug = self._debug_from_candidates(
            stage="follow_up",
            intent="focused_resolution",
            original_query=follow_up,
            rewritten_query=parent.title,
            candidates=candidates,
            used_previous_candidates=True,
            focus_title=parent.title,
        )
        self.memory.add_turn(
            query=follow_up,
            rewritten_query=parent.title,
            intent="focused_resolution",
            response=answer,
            candidate_titles=[parent.title],
            candidate_infos=self.memory.last_candidate_infos,
            focus_title=parent.title,
            focus_unit_id=parent.unit_id,
            stage="follow_up",
        )
        return answer

    def _answer_severity_from_previous_events(self, follow_up: str):
        """基于上一轮候选流式比较严重性。"""
        candidates = self.memory.last_candidate_infos[:config.STAGE2_TOP_K]
        yield {"type": "status", "step": "context", "label": "使用上一轮候选结果"}

        self.last_debug = self._debug_from_candidates(
            stage="follow_up",
            intent="severity_compare",
            original_query=follow_up,
            rewritten_query=None,
            candidates=candidates,
            used_previous_candidates=True,
            focus_title=self.memory.current_focus_title,
            llm_calls_estimate=1,
        )
        yield {"type": "debug", "debug": self.last_debug}

        prompt_parts = [
            f"当前主题：{self.memory.current_topic or '上一轮问题'}",
            f"用户追问：{follow_up}",
            "上一轮候选故障：",
        ]
        for idx, item in enumerate(candidates, 1):
            parent = item.get("parent")
            if not parent:
                continue
            prompt_parts.append(
                f"\n[{idx}] {parent.title}\n"
                f"核心含义与影响：{parent.sections[0] if len(parent.sections) > 0 else ''}\n"
                f"总结：{parent.sections[3] if len(parent.sections) > 3 else ''}"
            )
        prompt = "\n".join(prompt_parts)

        yield {"type": "status", "step": "generate", "label": "比较严重性"}
        answer_parts = []
        try:
            for delta in chat_stream(prompt, system=SYSTEM_SEVERITY_COMPARE, max_tokens=900):
                answer_parts.append(delta)
                yield {"type": "delta", "text": delta}
            answer = "".join(answer_parts).strip()
            if not answer:
                answer = "严重性比较结果为空，请稍后重试。"
                yield {"type": "delta", "text": answer}
        except Exception:
            answer = "严重性比较暂时失败，请稍后重试或检查大模型 API 配置。"
            yield {"type": "delta", "text": answer}

        focus_title, focus_unit_id = self._infer_focus_from_answer(answer, candidates)
        if not focus_title and candidates:
            focus_title = candidates[0].get("title")
            focus_unit_id = candidates[0].get("unit_id")

        if self.last_debug is not None:
            self.last_debug["current_focus_title"] = focus_title or self.memory.current_focus_title

        self.memory.add_turn(
            query=follow_up,
            rewritten_query=None,
            intent="severity_compare",
            response=answer,
            candidate_titles=[c.get("title", "") for c in candidates],
            candidate_infos=candidates,
            focus_title=focus_title,
            focus_unit_id=focus_unit_id,
            stage="follow_up",
        )
        yield {"type": "debug", "debug": self.last_debug}
        yield {"type": "done", "answer": answer, "debug": self.last_debug}

    def _answer_focus_resolution_events(self, follow_up: str, focus: dict):
        """围绕当前聚焦故障流式回答解决方案。"""
        parent = focus.get("parent")
        if not parent:
            answer = "当前没有明确的聚焦故障，请先选择或追问一个具体故障。"
            yield {"type": "done", "answer": answer, "debug": None}
            return

        yield {"type": "status", "step": "context", "label": "沿用当前聚焦故障"}
        self.last_debug = self._debug_from_candidates(
            stage="follow_up",
            intent="focused_resolution",
            original_query=follow_up,
            rewritten_query=parent.title,
            candidates=[focus],
            used_previous_candidates=True,
            focus_title=parent.title,
            llm_calls_estimate=1,
        )
        yield {"type": "debug", "debug": self.last_debug}

        prompt = f"""当前聚焦故障：{parent.title}
用户追问：{follow_up}

故障单元完整信息：
{self._format_parent_for_llm(parent)}

请回答该故障应如何排查和解决。"""

        yield {"type": "status", "step": "generate", "label": "生成解决建议"}
        answer_parts = []
        try:
            for delta in chat_stream(prompt, system=SYSTEM_FOCUSED_RESOLUTION, max_tokens=1000):
                answer_parts.append(delta)
                yield {"type": "delta", "text": delta}
            answer = "".join(answer_parts).strip()
            if not answer:
                answer = "解决方案生成为空，请稍后重试。"
                yield {"type": "delta", "text": answer}
        except Exception:
            answer = "解决方案生成暂时失败，请稍后重试或检查大模型 API 配置。"
            yield {"type": "delta", "text": answer}

        self.memory.add_turn(
            query=follow_up,
            rewritten_query=parent.title,
            intent="focused_resolution",
            response=answer,
            candidate_titles=[parent.title],
            candidate_infos=self.memory.last_candidate_infos,
            focus_title=parent.title,
            focus_unit_id=parent.unit_id,
            stage="follow_up",
        )
        yield {"type": "debug", "debug": self.last_debug}
        yield {"type": "done", "answer": answer, "debug": self.last_debug}

    def _candidate_infos_from_reranked(self, reranked: List[dict]) -> List[dict]:
        infos = []
        for item in reranked:
            parent = item["parent"]
            infos.append({
                "unit_id": item["unit_id"],
                "title": item["title"],
                "parent": parent,
                "rerank_score": float(item.get("rerank_score", 0.0)),
                "retrieval_score": float(item.get("retrieval_score", 0.0)),
                "source": item.get("retrieval_source", ""),
            })
        return infos

    @staticmethod
    def _build_rerank_text(result: RetrievalResult) -> str:
        """构造 reranker 输入：标题 + C路命中章节 + 核心含义 + 总结。"""
        parent = result.parent
        if not parent:
            return result.summary or result.title

        title = parent.title
        sections = parent.sections or []
        meaning = sections[0] if len(sections) > 0 else ""
        summary = sections[3] if len(sections) > 3 else ""
        hit_section = getattr(result, "section_text", "") or ""
        hit_type = getattr(result, "section_type", "") or ""

        parts = [title]
        if hit_section:
            parts.append(f"{hit_type}\n{hit_section}" if hit_type else hit_section)
        if meaning and meaning != hit_section:
            parts.append(meaning)
        if summary and summary != hit_section and summary not in parts:
            parts.append(summary)

        text = "\n".join(p for p in parts if p)
        return text or getattr(parent, "rerank_text", "") or parent.full_text[:300]

    @staticmethod
    def _infer_focus_from_answer(answer: str, candidates: List[dict]) -> tuple[Optional[str], Optional[int]]:
        if not answer:
            return None, None
        for item in candidates:
            title = item.get("title", "")
            if title and title in answer:
                return title, item.get("unit_id")
        m = re.search(r"最严重故障[:：]\s*(.+)", answer)
        if m:
            candidate_text = m.group(1).strip()
            for item in candidates:
                title = item.get("title", "")
                if title and (title in candidate_text or candidate_text in title):
                    return title, item.get("unit_id")
        return None, None

    def _debug_from_candidates(
        self,
        stage: str,
        intent: str,
        original_query: str,
        rewritten_query: str,
        candidates: List[dict],
        used_previous_candidates: bool,
        focus_title: str = "",
        llm_calls_estimate: int = 1,
    ) -> dict:
        reranked = []
        for idx, item in enumerate(candidates, 1):
            reranked.append({
                "rank": idx,
                "unit_id": item.get("unit_id"),
                "title": item.get("title", ""),
                "rerank_score": round(float(item.get("rerank_score", 0.0)), 4),
                "retrieval_score": round(float(item.get("retrieval_score", 0.0)), 6),
                "source": item.get("source", "context"),
            })
        return {
            "stage": stage,
            "intent": intent,
            "entities": {},
            "original_query": original_query,
            "rewritten_query": rewritten_query,
            "context_topic": self.memory.current_topic,
            "used_previous_candidates": used_previous_candidates,
            "current_focus_title": focus_title or self.memory.current_focus_title,
            "llm_calls_estimate": llm_calls_estimate,
            "fused_25": [
                {
                    "rank": r["rank"],
                    "unit_id": r.get("unit_id"),
                    "title": r["title"],
                    "score": r["retrieval_score"],
                    "source": r["source"],
                    "in_top6": True,
                }
                for r in reranked
            ],
            "reranked_6": reranked,
        }

    def _fast_rewrite_followup(self, follow_up: str) -> Optional[str]:
        """常见追问用规则改写，减少一次查询改写 LLM 调用。"""
        q = follow_up.strip()
        subject = self._current_subject()
        if not subject:
            return None

        pronouns = ["它", "这个", "该", "此", "上述", "上面", "刚才这个", "刚才的"]
        has_pronoun = any(p in q for p in pronouns)

        if "会引起哪些故障" in q or "引起哪些故障" in q:
            return f"{subject}会引起哪些故障"
        if "涉及哪些故障单元" in q or "哪些故障单元" in q:
            return f"{subject}涉及哪些故障单元"
        if "最常见" in q and ("表现" in q or "现象" in q):
            return f"{subject}最常见的表现是什么"
        if has_pronoun:
            rewritten = q
            for p in pronouns:
                rewritten = rewritten.replace(p, subject)
            return rewritten
        if len(q) <= 12 and any(k in q for k in ["原因", "表现", "影响", "后果"]):
            return f"{subject}{q}"
        return None

    def _current_subject(self) -> str:
        """从当前主题中提取更适合追问改写的对象。"""
        if self.memory.current_focus_title:
            return self.memory.current_focus_title
        topic = self.memory.current_topic
        if not topic and self.memory.turns:
            topic = self.memory.turns[0].rewritten_query or self.memory.turns[0].query
        if not topic:
            return ""

        subject = re.sub(
            r"(是什么故障|是什么问题|会造成什么后果|会引起哪些故障|涉及哪些故障单元|"
            r"怎么处理|怎么解决|怎么排查|如何处理|如何解决|有哪些故障|有什么后果).*$",
            "",
            topic,
        ).strip(" ，,。？?")
        return subject or topic.strip()

    def suggest_followups(self) -> List[str]:
        """基于上一轮意图和上下文生成 3-4 个推荐追问。"""
        if not self.memory.turns:
            return []

        turn = self.memory.turns[-1]
        q = turn.query or ""
        intent = turn.intent or ""

        if intent == "severity_compare":
            return ["怎么解决呢", "优先排查什么", "涉及哪些故障单元", "还有哪些次高风险"]
        if intent == "focused_resolution":
            return ["预防措施是什么", "还会关联哪些故障", "需要检查哪些信号", "最容易漏查什么"]
        if "后果" in q or "风险" in q or intent == "type6":
            return ["最严重的是哪个", "怎么解决呢", "涉及哪些故障单元", "优先排查什么"]
        if "是什么故障" in q or "是什么问题" in q or intent in ("type1", "type4"):
            return ["它会引起哪些故障", "最常见的表现是什么", "怎么排查", "怎么解决"]
        if intent in ("type3", "type7"):
            return ["最严重的是哪个", "怎么解决呢", "涉及哪些故障单元", "优先排查什么"]

        return ["它会引起哪些故障", "怎么排查", "怎么解决", "涉及哪些故障单元"]

    # ============ 工具方法 ============

    @staticmethod
    def _format_parent_for_llm(parent: ParentChunk) -> str:
        """格式化父块为 LLM 上下文文本。"""
        parts = [f"━━━ {parent.title} ━━━"]
        if parent.intro:
            parts.append(parent.intro)
        for i, header in enumerate(config.SECTION_HEADERS):
            if i < len(parent.sections) and parent.sections[i]:
                parts.append(f"{header}\n{parent.sections[i]}")
        return "\n".join(parts)

    def reset(self):
        """重置会话。"""
        self.memory.reset()

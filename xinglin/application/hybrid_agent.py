"""HybridAgent：默认问答入口（薄壳）。

真正的控制流已经搬到 [`graph_flow.py`](graph_flow.py) 里的 LangGraph `StateGraph`：

    classify → route → (kg | rag | hybrid | direct) → generate → guard → retry / END

本类只负责：装配依赖、构建/持有编译后的图、对外暴露 `chat_main()`。
保留 `_gather` / `_route` / `_next_mode` 三个转发方法，方便调试与既有测试。
"""

import logging

from xinglin.application.graph_flow import MAX_RETRY, HybridFlow
from xinglin.application.nl2cypher_agent import NL2CypherAgent
from xinglin.application.rag_agent import RAGAgent
from xinglin.application.runtime import (
    get_fact_guardrail,
    get_generation_service,
    get_intent_service,
    guarded,
)
from xinglin.config import GUARDRAIL_ENABLED
from xinglin.domain.entities import Answer, Fact
from xinglin.domain.values import Mode

logger = logging.getLogger(__name__)


class HybridAgent:
    """默认问答 Agent：双路召回 + 自动选路 + 换路重试（由 LangGraph 图编排）。"""

    def __init__(self, intent=None, nl2cypher_agent=None, rag_agent=None,
                 generation=None, enable_guardrail: bool = True, guardrail=None):
        self._intent = intent or get_intent_service()
        self._nl2 = nl2cypher_agent or NL2CypherAgent()
        self._rag = rag_agent or RAGAgent()
        self._generation = generation or get_generation_service()
        # 事实护栏（文档 §9）：独立的一次 LLM 核查；`enable_guardrail` 可整体关闭
        self._enable_guardrail = enable_guardrail and GUARDRAIL_ENABLED
        self._guardrail = guardrail or (get_fact_guardrail()
                                        if self._enable_guardrail else None)

        self._flow = HybridFlow(
            intent=self._intent,
            kg=self._nl2,
            rag=self._rag,
            generation=self._generation,
            guardrail=self._guardrail,
            enable_guardrail=self._enable_guardrail,
        )
        # 编译一次，进程内复用；图是无状态的，每次 invoke 传入新的 state
        self._graph = self._flow.build()

    # -- 主入口 -------------------------------------------------------------
    @guarded                        # 12.7：非法查询在这里就被拦住，不进检索
    def chat_main(self, question: str) -> Answer:
        state = self._graph.invoke({
            "question": question,
            "tried": [],
            "attempts": 0,
        })
        return state["answer"]

    # -- 兼容/调试接口 -------------------------------------------------------
    @property
    def graph(self):
        """编译后的 LangGraph 图（可用于画图或调试）。"""
        return self._graph

    def _gather(self, question: str, intent, mode: Mode) -> tuple[list[Fact], list[dict]]:
        return self._flow.gather(question, intent, mode)

    @staticmethod
    def _route(intent, question: str = "") -> Mode:
        return HybridFlow.route_of(intent, question)

    @staticmethod
    def _next_mode(tried: set[Mode]) -> Mode | None:
        return HybridFlow.next_mode(tried)


__all__ = ["HybridAgent", "MAX_RETRY"]

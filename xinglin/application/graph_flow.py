"""Hybrid 主链路的 LangGraph 编排（自定义 StateGraph）。

这是默认问答模式（`hybrid`）的**控制流**：把原来写死在 `HybridAgent.chat_main`
里的「选路 → 召回 → 生成 → 护栏 → 换路重试」改造成一张显式的状态图：

    START
      │
    classify           意图分类（LLM 通道 + 规则通道）
      │
    route              自动选路（direct / kg / rag / hybrid）
      │
      ├─ kg     ──▶ 图谱召回 ─┐
      ├─ rag    ──▶ 文献召回 ─┤
      ├─ hybrid ──▶ 两路召回 ─┼──▶ generate ──▶ guard
      └─ direct ─────────────┘                     │
                                                   ├─ 依据不足且还有没走过的通路
                                                   ▼
                                                 retry ──▶ 回到对应召回节点
                                                   │
                                                   └─▶ END

设计要点：

- **图只负责控制流**：业务能力仍然在 `domain/services`、`domain/guardrail` 里，
  节点只是把它们按顺序/条件串起来；因此领域层依旧可以离线单测；
- **状态显式化**：`HybridState` 用 `TypedDict` 声明（question / intent / mode /
  facts / docs / answer / tried / attempts），每步只更新自己负责的字段；
- **重试是条件边**：`needs_retry`（可靠性 low）且还有未走过的通路时走 `retry` 边，
  最多 `MAX_RETRY` 次，与原实现语义一致；
- 对外仍由 `HybridAgent.chat_main()` 暴露，接口不变。
"""

from __future__ import annotations

import logging
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from xinglin.application.runtime import finalize_answer, needs_retry
from xinglin.domain.entities import Answer, Fact, Intent
from xinglin.domain.guardrail import build_context, guard_answer
from xinglin.domain.rules import is_followup, is_small_talk
from xinglin.domain.values import Mode

logger = logging.getLogger(__name__)

# 依据不足时最多换路重试次数
MAX_RETRY = 2

# 换路顺序：优先双路（覆盖面最大），再单路兜底
RETRY_ORDER = (Mode.HYBRID, Mode.RAG, Mode.KG)


class HybridState(TypedDict, total=False):
    """图的共享状态：一次问答从问题到最终答案的全部中间结果。"""

    question: str
    history: list[dict]       # 短期记忆（旧→新），用于追问/指代消解
    intent: Intent
    mode: Mode
    facts: list[Fact]
    docs: list[dict]
    answer: Answer
    tried: list[str]          # 已经走过的通路（Mode.value），防止原地打转
    attempts: int             # 已重试次数


class HybridFlow:
    """把 `HybridAgent` 的依赖包装成一张可编译的 LangGraph 状态图。"""

    def __init__(self, *, intent, kg, rag, generation,
                 guardrail=None, enable_guardrail: bool = True,
                 max_retry: int = MAX_RETRY):
        self._intent = intent
        self._kg = kg                    # NL2CypherAgent：collect_facts()
        self._rag = rag                  # RAGAgent：collect_docs()
        self._generation = generation    # GenerationService
        self._guardrail = guardrail
        self._enable_guardrail = enable_guardrail
        self._max_retry = max_retry

    # ------------------------------------------------------------------
    # 构建图
    # ------------------------------------------------------------------
    def build(self):
        graph = StateGraph(HybridState)

        graph.add_node("classify", self.classify)
        graph.add_node("route", self.route)
        graph.add_node("collect_kg", self.collect_kg)
        graph.add_node("collect_rag", self.collect_rag)
        graph.add_node("collect_both", self.collect_both)
        graph.add_node("generate", self.generate)
        graph.add_node("guard", self.guard)
        graph.add_node("retry", self.retry)

        graph.add_edge(START, "classify")
        graph.add_edge("classify", "route")

        graph.add_conditional_edges("route", self._mode_key, {
            "kg": "collect_kg",
            "rag": "collect_rag",
            "hybrid": "collect_both",
            "direct": "generate",
        })

        graph.add_edge("collect_kg", "generate")
        graph.add_edge("collect_rag", "generate")
        graph.add_edge("collect_both", "generate")
        graph.add_edge("generate", "guard")

        graph.add_conditional_edges("guard", self._after_guard, {
            "retry": "retry",
            "end": END,
        })

        # 重试后直接进入新通路的召回节点（不重新分类/选路，避免回到原路）
        graph.add_conditional_edges("retry", self._mode_key, {
            "kg": "collect_kg",
            "rag": "collect_rag",
            "hybrid": "collect_both",
            "direct": "generate",
        })

        return graph.compile()

    # ------------------------------------------------------------------
    # 节点实现
    # ------------------------------------------------------------------
    def classify(self, state: HybridState) -> dict[str, Any]:
        history = state.get("history")
        if history:
            intent = self._intent.classify(state["question"], history)
        else:
            # 无历史时不传第二个参数：兼容只实现 classify(question) 的替身/旧实现
            intent = self._intent.classify(state["question"])
        return {"intent": intent}

    def route(self, state: HybridState) -> dict[str, Any]:
        mode = self.route_of(state["intent"], state["question"])
        tried = list(state.get("tried") or [])
        tried.append(mode.value)
        return {"mode": mode, "tried": tried}

    def collect_kg(self, state: HybridState) -> dict[str, Any]:
        facts, _ = self.gather(state["question"], state.get("intent"), Mode.KG)
        return {"facts": facts}

    def collect_rag(self, state: HybridState) -> dict[str, Any]:
        _, docs = self.gather(state["question"], state.get("intent"), Mode.RAG)
        return {"docs": docs}

    def collect_both(self, state: HybridState) -> dict[str, Any]:
        facts, docs = self.gather(state["question"], state.get("intent"), Mode.HYBRID)
        return {"facts": facts, "docs": docs}

    def generate(self, state: HybridState) -> dict[str, Any]:
        question = state["question"]
        mode = state["mode"]
        facts = state.get("facts") or []
        docs = state.get("docs") or []

        # 追问（"那它怎么治"）时把上一轮问题带给生成模型：
        # 意图/检索已经借历史解析出实体，但生成只看当前问题会不知道"它"指什么。
        history = state.get("history") or []
        if history and is_followup(question):
            previous = history[-1].get("question") if history else None
            if previous:
                question = f"{question}（上一轮问的是：{previous}）"

        answer = finalize_answer(
            question,
            self._generation.generate(question, mode, facts, docs),
            facts, docs,
        )
        return {"answer": answer}

    def guard(self, state: HybridState) -> dict[str, Any]:
        answer: Answer = state["answer"]
        if not self._enable_guardrail:
            return {"answer": answer}
        context = build_context(state.get("facts") or [], state.get("docs") or [])
        guarded = guard_answer(answer.answer, context, self._guardrail)
        if guarded == answer.answer:
            return {"answer": answer}
        return {"answer": answer.model_copy(update={"answer": guarded})}

    def retry(self, state: HybridState) -> dict[str, Any]:
        """换一条没走过的通路，并清空上一轮证据（避免两路证据混在一起）。"""
        tried = list(state.get("tried") or [])
        next_mode = self.next_mode({Mode(v) for v in tried})
        tried.append(next_mode.value)
        logger.info("依据不足，换通路重试：%s → %s", state.get("mode"), next_mode)
        return {
            "mode": next_mode,
            "tried": tried,
            "attempts": state.get("attempts", 0) + 1,
            "facts": [],
            "docs": [],
            "answer": None,
        }

    # ------------------------------------------------------------------
    # 条件边
    # ------------------------------------------------------------------
    @staticmethod
    def _mode_key(state: HybridState) -> str:
        return state["mode"].value

    def _after_guard(self, state: HybridState) -> str:
        if state.get("attempts", 0) >= self._max_retry:
            return "end"
        answer = state.get("answer")
        if answer is None or not needs_retry(answer):
            return "end"
        tried = {Mode(v) for v in state.get("tried") or []}
        if self.next_mode(tried) is None:
            return "end"
        return "retry"

    # ------------------------------------------------------------------
    # 纯逻辑（同时供 HybridAgent 的兼容方法复用）
    # ------------------------------------------------------------------
    @staticmethod
    def route_of(intent: Intent, question: str = "") -> Mode:
        """自动选路（FR-024，对应需求 4.3 策略表）。

        开放程度优先于"命中了哪一类"：开放式问题即使沾了"药物治疗"的边，
        也应该去查文献，而不是被模板问题抢走。
        """
        if intent.open_ended:
            if not intent.entity and is_small_talk(question):
                return Mode.DIRECT
            return Mode.HYBRID if intent.entity else Mode.RAG
        if intent.qa_type is not None or intent.entity:
            return Mode.KG
        return Mode.DIRECT

    @staticmethod
    def next_mode(tried: set[Mode]) -> Mode | None:
        for candidate in RETRY_ORDER:
            if candidate not in tried:
                return candidate
        return None

    def gather(self, question: str, intent: Intent | None,
               mode: Mode) -> tuple[list[Fact], list[dict]]:
        """按通路取证据（图谱 / 文献 / 双路）。"""
        facts: list[Fact] = []
        docs: list[dict] = []
        if mode in (Mode.KG, Mode.HYBRID):
            facts, _ = self._graph_recall(question, intent)
        if mode in (Mode.RAG, Mode.HYBRID):
            docs = self._rag.collect_docs(question)
        return facts, docs

    def _graph_recall(self, question: str, intent: Intent | None) -> tuple[list[Fact], bool]:
        try:
            facts = self._kg.collect_facts(question, intent)
            return facts, bool(facts)
        except Exception as exc:          # noqa: BLE001 —— 图谱不可用时只降级，不阻塞
            logger.warning("[图谱召回失败] %s", exc)
            return [], False


__all__ = ["HybridState", "HybridFlow", "MAX_RETRY", "RETRY_ORDER"]

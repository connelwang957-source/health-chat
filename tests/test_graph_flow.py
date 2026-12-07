"""Hybrid 主链路的 LangGraph 拓扑契约（离线，不连任何服务）。

`HybridAgent.chat_main` 的行为已有 `test_agents.py` 覆盖；这里只固化“图长什么样”：
节点、条件边、状态字段、换路顺序——防止后续改动把编排悄悄改回手写流水线。
"""

from xinglin.application.graph_flow import MAX_RETRY, RETRY_ORDER, HybridFlow, HybridState
from xinglin.domain.values import Mode


class _NullIntent:
    def classify(self, question: str):
        raise AssertionError("拓扑测试不应触发节点执行")


class _NullKG:
    def collect_facts(self, question, intent=None):
        raise AssertionError("拓扑测试不应触发节点执行")


class _NullRAG:
    def collect_docs(self, question):
        raise AssertionError("拓扑测试不应触发节点执行")


class _NullGeneration:
    def generate(self, *args, **kwargs):
        raise AssertionError("拓扑测试不应触发节点执行")


def _compiled():
    flow = HybridFlow(intent=_NullIntent(), kg=_NullKG(), rag=_NullRAG(),
                      generation=_NullGeneration(), enable_guardrail=False)
    return flow.build()


def test_graph_has_expected_nodes():
    nodes = set(_compiled().get_graph().nodes)
    assert {"classify", "route", "collect_kg", "collect_rag", "collect_both",
            "generate", "guard", "retry"} <= nodes
    assert {"__start__", "__end__"} <= nodes


def test_route_and_retry_use_conditional_edges():
    graph = _compiled().get_graph()
    edges = {(e.source, e.target, e.conditional) for e in graph.edges}

    # 选路：route → 四种通路（条件边）
    for target in ("collect_kg", "collect_rag", "collect_both", "generate"):
        assert ("route", target, True) in edges

    # 重试：retry → 回到对应召回节点（条件边）
    for target in ("collect_kg", "collect_rag", "collect_both"):
        assert ("retry", target, True) in edges

    # 护栏之后：要么结束，要么换路
    assert ("guard", "__end__", True) in edges
    assert ("guard", "retry", True) in edges


def test_state_contract_is_explicit():
    assert set(HybridState.__annotations__) >= {
        "question", "intent", "mode", "facts", "docs", "answer", "tried", "attempts",
    }


def test_retry_order_skips_tried_modes():
    assert HybridFlow.next_mode(set()) is Mode.HYBRID
    assert HybridFlow.next_mode({Mode.HYBRID}) is Mode.RAG
    assert HybridFlow.next_mode({Mode.HYBRID, Mode.RAG}) is Mode.KG
    assert HybridFlow.next_mode(set(RETRY_ORDER)) is None


def test_max_retry_is_two():
    assert MAX_RETRY == 2

"""短期会话记忆：会话隔离、滑动窗口、TTL、追问识别、指代消解、Agent 集成。

全部离线：LLM / 图谱 / 文献 / 生成 都用替身注入，不连任何外部服务。
"""

import time

from xinglin.application.hybrid_agent import HybridAgent
from xinglin.application.memory import SessionMemory
from xinglin.domain.entities import Answer, Fact, Intent
from xinglin.domain.rules import is_followup
from xinglin.domain.services.intent_service import IntentService
from xinglin.domain.values import QAType
from tests.conftest import FakeLLM, FakeRecognizer


# ---------------------------------------------------------------------------
# SessionMemory 基础行为
# ---------------------------------------------------------------------------
def test_session_isolation():
    memory = SessionMemory()
    memory.append("a", "感冒有什么症状", "流鼻涕、鼻塞", entity="感冒", entity_type="疾病")
    assert len(memory.get("a")) == 1
    assert memory.get("b") == []


def test_sliding_window_keeps_latest_turns():
    memory = SessionMemory(max_turns=2)
    for i in range(4):
        memory.append("s", f"问题{i}", f"回答{i}")
    turns = memory.get("s")
    assert [t["question"] for t in turns] == ["问题2", "问题3"]


def test_no_session_id_is_noop():
    memory = SessionMemory()
    memory.append(None, "问题", "回答")
    assert memory.get(None) == []
    memory.clear(None)          # 不应抛异常


def test_clear_session():
    memory = SessionMemory()
    memory.append("s", "问题", "回答")
    memory.clear("s")
    assert memory.get("s") == []


def test_ttl_expiry():
    memory = SessionMemory(ttl_seconds=1)
    memory.append("s", "问题", "回答")
    memory._updated["s"] = time.time() - 5      # 模拟 5 秒前活跃
    assert memory.get("s") == []


def test_max_sessions_evicts_oldest():
    memory = SessionMemory(max_sessions=2)
    memory.append("s1", "q", "a")
    memory.append("s2", "q", "a")
    memory.append("s3", "q", "a")
    assert len(memory) == 2
    assert memory.get("s1") == []               # 最旧的被 LRU 淘汰


# ---------------------------------------------------------------------------
# 追问识别 / 指代消解
# ---------------------------------------------------------------------------
def test_followup_detection():
    assert is_followup("那它有什么症状") is True
    assert is_followup("这个药怎么吃") is True
    assert is_followup("你好") is False
    assert is_followup("谢谢") is False


def test_rule_channel_inherits_entity_on_followup():
    service = IntentService(recognizer=FakeRecognizer({"感冒": "Disease"}))
    history = [{"question": "感冒有什么症状", "answer": "流鼻涕",
                "entity": "感冒", "entity_type": "疾病"}]

    inherited = service.classify("那它怎么治疗", history)
    assert inherited.entity == "感冒"
    assert inherited.qa_type is QAType.DISEASE_TREAT_METHOD

    fresh = service.classify("那它怎么治疗")          # 没有历史 → 不继承
    assert fresh.entity is None


def test_llm_channel_receives_history():
    llm = FakeLLM(reply='{"entity": "感冒", "entity_type": "疾病", '
                         '"qa_type_code": 1, "open_ended": false}')
    service = IntentService(llm=llm)
    history = [{"question": "感冒有什么症状", "answer": "流鼻涕",
                "entity": "感冒", "entity_type": "疾病"}]
    service.classify("那它呢", history)
    system, user = llm.calls[0]
    assert "历史对话" in user and "感冒有什么症状" in user


# ---------------------------------------------------------------------------
# Agent 集成：读历史 → 解析后写回
# ---------------------------------------------------------------------------
class _StubIntent:
    def __init__(self):
        self.histories: list[list] = []

    def classify(self, question, history=None):
        self.histories.append(list(history or []))
        return Intent(entity="感冒", entity_type="疾病",
                      qa_type=QAType.DISEASE_SYMPTOM)


class _StubKG:
    def collect_facts(self, question, intent=None):
        return [Fact(entity="感冒", relation="has_symptom", value="咳嗽")]


class _StubRAG:
    def collect_docs(self, question):
        return []


class _StubGeneration:
    def generate(self, question, mode, kg_facts, docs):
        return Answer(mode=mode, answer="答案")


class _StubGuardrail:
    def check(self, answer, context):
        return {"grounded": True, "unsupported": [], "reason": "", "raw": ""}


def _agent(memory: SessionMemory):
    intent = _StubIntent()
    agent = HybridAgent(intent=intent, nl2cypher_agent=_StubKG(),
                        rag_agent=_StubRAG(), generation=_StubGeneration(),
                        guardrail=_StubGuardrail(), memory=memory)
    return agent, intent


def test_agent_reads_and_updates_session_memory():
    memory = SessionMemory()
    agent, intent = _agent(memory)

    agent.chat_main("感冒有什么症状？", session_id="s1")
    agent.chat_main("那它怎么治疗？", session_id="s1")

    assert intent.histories[0] == []                 # 第一轮没有历史
    assert intent.histories[1][0]["question"] == "感冒有什么症状？"
    turns = memory.get("s1")
    assert len(turns) == 2 and turns[-1]["entity"] == "感冒"


def test_agent_without_session_id_is_stateless():
    memory = SessionMemory()
    agent, intent = _agent(memory)

    agent.chat_main("感冒有什么症状？")
    agent.chat_main("那它怎么治疗？")

    assert len(intent.histories[1]) == 0             # 不传 session → 无记忆
    assert len(memory) == 0


def test_web_request_accepts_session_id():
    from xinglin.interfaces.web import AskRequest

    req = AskRequest(question="感冒有什么症状？", session_id="abc-123")
    assert req.session_id == "abc-123"

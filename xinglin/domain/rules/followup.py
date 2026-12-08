"""追问识别与历史摘要（纯函数，供意图分类与短期记忆共用）。

放在 domain/rules 里，是因为它描述的是"什么样的提问算追问"这一业务判断，
不依赖任何 I/O；application 层的 `memory.py` 直接复用同一份口径，避免两套规则漂移。
"""

from __future__ import annotations

# 追问/指代信号：出现这些词且当前问题没识别出实体时，沿用上一轮的实体
FOLLOWUP_MARKERS = (
    "它", "他", "她", "这个", "那个", "这种", "那种", "该药", "该病", "此病",
    "还有", "再", "又", "那", "那么", "为什么", "怎么", "如何", "能不能", "可以吗",
)

# 寒暄不应触发"继承上一轮实体"
SMALL_TALK = ("你好", "您好", "hi", "hello", "谢谢", "再见", "在吗", "早上好", "晚上好")

SUMMARY_MAX_CHARS = 120


def is_followup(question: str) -> bool:
    """是否像"追问"（短句 / 含指代词），且不是寒暄。"""
    q = (question or "").strip().lower()
    if not q or any(w in q for w in SMALL_TALK):
        return False
    if len(q) <= 10:
        return True
    return any(marker in q for marker in FOLLOWUP_MARKERS)


def last_entity(history: list[dict] | None) -> tuple[str | None, str | None]:
    """从历史里找最近一轮解析出的实体（用于指代消解）。"""
    for turn in reversed(history or []):
        entity = turn.get("entity")
        if entity:
            return entity, turn.get("entity_type")
    return None, None


def history_text(history: list[dict] | None, limit: int = 3,
                 max_answer_chars: int = SUMMARY_MAX_CHARS) -> str:
    """把最近几轮历史拼成给 LLM 的简短上下文。"""
    lines: list[str] = []
    for turn in (history or [])[-limit:]:
        q = (turn.get("question") or "").strip()
        a = (turn.get("answer") or "").strip().replace("\n", " ")
        if len(a) > max_answer_chars:
            a = a[:max_answer_chars] + "…"
        if q:
            lines.append(f"用户：{q}")
        if a:
            lines.append(f"助手：{a}")
    return "\n".join(lines)


__all__ = ["FOLLOWUP_MARKERS", "SMALL_TALK", "is_followup", "last_entity", "history_text"]

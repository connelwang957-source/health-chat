"""短期会话记忆（application 层，进程内）。

只做一件事：按 `session_id` 记住最近几轮「问题 + 答案 + 解析出的实体」，
供**追问/指代**（"那它有什么症状？""这个药怎么吃？"）复用上下文。

边界（刻意保持简单）：

- **进程内**：服务重启即清空，不落库、不跨实例共享——这是"短期记忆"，
  不是长期记忆；如需跨进程可替换为 Redis 实现（接口不变）；
- **有上限**：每个会话最多 `max_turns` 轮，最多 `max_sessions` 个会话（LRU）；
- **有 TTL**：默认 30 分钟不活跃即过期；
- 线程安全（Web 服务多线程调用）。

不依赖任何外部服务，因此可以离线单测。
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field

from xinglin.domain.rules import history_text as _history_text
from xinglin.domain.rules import is_followup as _is_followup
from xinglin.domain.rules import last_entity as _last_entity

# 追问识别的口径在 domain/rules/followup.py（与意图分类共用同一份）
SUMMARY_MAX_CHARS = 120


@dataclass
class Turn:
    """一轮问答（只保留做指代消解需要的最小字段）。"""

    question: str
    answer: str
    entity: str | None = None
    entity_type: str | None = None
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {"question": self.question, "answer": self.answer,
                "entity": self.entity, "entity_type": self.entity_type}


class SessionMemory:
    """按 session_id 保存最近 N 轮的短期记忆。"""

    def __init__(self, max_turns: int = 5, ttl_seconds: int = 1800,
                 max_sessions: int = 500):
        self._max_turns = max(1, max_turns)
        self._ttl = max(0, ttl_seconds)
        self._max_sessions = max(1, max_sessions)
        self._sessions: OrderedDict[str, deque[Turn]] = OrderedDict()
        self._updated: dict[str, float] = {}
        self._lock = threading.Lock()

    # -- 读写 ---------------------------------------------------------------
    def get(self, session_id: str | None) -> list[dict]:
        """返回该会话最近几轮（旧 → 新）；不存在/过期返回空列表。"""
        if not session_id:
            return []
        with self._lock:
            if self._expired(session_id):
                self._drop(session_id)
                return []
            if session_id not in self._sessions:
                return []
            self._sessions.move_to_end(session_id)
            return [t.to_dict() for t in self._sessions[session_id]]

    def append(self, session_id: str | None, question: str, answer: str,
               entity: str | None = None, entity_type: str | None = None) -> None:
        """追加一轮；超过 max_turns 时丢弃最旧的（滑动窗口）。"""
        if not session_id:
            return
        with self._lock:
            if self._expired(session_id):
                self._drop(session_id)
            turns = self._sessions.get(session_id)
            if turns is None:
                turns = deque(maxlen=self._max_turns)
                self._sessions[session_id] = turns
            turns.append(Turn(question=question, answer=answer,
                              entity=entity, entity_type=entity_type))
            self._updated[session_id] = time.time()
            self._sessions.move_to_end(session_id)
            self._evict_sessions()

    def clear(self, session_id: str | None) -> None:
        if not session_id:
            return
        with self._lock:
            self._drop(session_id)

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)

    # -- 供意图分类使用（口径统一收敛在 domain/rules/followup.py） ----------
    @staticmethod
    def is_followup(question: str) -> bool:
        return _is_followup(question)

    @staticmethod
    def last_entity(history: list[dict] | None) -> tuple[str | None, str | None]:
        return _last_entity(history)

    @staticmethod
    def history_text(history: list[dict] | None, limit: int = 3) -> str:
        return _history_text(history, limit=limit, max_answer_chars=SUMMARY_MAX_CHARS)

    # -- 内部 ---------------------------------------------------------------
    def _expired(self, session_id: str) -> bool:
        if self._ttl <= 0:
            return True
        last = self._updated.get(session_id)
        return bool(last) and (time.time() - last > self._ttl)

    def _drop(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
        self._updated.pop(session_id, None)

    def _evict_sessions(self) -> None:
        while len(self._sessions) > self._max_sessions:
            oldest, _ = self._sessions.popitem(last=False)
            self._updated.pop(oldest, None)


# 进程级默认实例（Web / CLI 共用；测试可自行 new 一个）
session_memory = SessionMemory()

__all__ = ["SessionMemory", "Turn", "session_memory", "FOLLOWUP_MARKERS"]

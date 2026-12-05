from typing import Any
from typing_extensions import NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.runtime import Runtime

from src.middleware.hybrid_memory_middleware.store import HybridMemoryStore


class HybridMemoryState(AgentState):
    """Extended state: records memories recalled for this session plus lifecycle de-dup flags."""

    retrieved_memories: NotRequired[list[dict[str, Any]]]
    memory_injected: NotRequired[bool]
    memory_saved: NotRequired[bool]


class HybridMemoryMiddleware(AgentMiddleware[HybridMemoryState]):
    """
    Cross-session dual-track workflow memory middleware:
    - before_agent: extract the user task intent, retrieve similar successful trajectories and
      pitfalls from Qdrant + SQLite, and inject them into context.
    - after_agent: once the task succeeds, distill the tool-call chain and self-heal lessons and
      persist them into the dual-track store.
    """

    state_schema = HybridMemoryState

    def __init__(
        self,
        store: HybridMemoryStore | None = None,
        top_k: int = 2,
        min_score: float = 0.35,
        distiller_model: BaseChatModel | None = None,
    ) -> None:
        super().__init__()
        self.store = store or HybridMemoryStore()
        self.top_k = top_k
        self.min_score = min_score
        self.distiller_model = distiller_model

    @staticmethod
    def _extract_initial_task(messages: list[AnyMessage]) -> str:
        """Return the first real user instruction in the session (skipping compaction summary messages)."""
        for msg in messages:
            if isinstance(msg, HumanMessage):
                text = msg.content if isinstance(msg.content, str) else str(msg.content)
                if not text.startswith("[Tier-2") and not text.startswith("[HybridMemory"):
                    return text.strip()
        return ""

    @staticmethod
    def _is_task_successful(state: dict[str, Any], messages: list[AnyMessage]) -> bool:
        """
        Strict admission check: only persist memory when the task did not trip the circuit breaker,
        left no consecutive failures, and ended with a normal final reply. This prevents
        memory poisoning with failed trajectories.
        """
        if state.get("consecutive_failures", 0) > 0:
            return False
        if not messages:
            return False

        last_msg = messages[-1]
        if not isinstance(last_msg, AIMessage) or last_msg.tool_calls:
            return False

        final_text = last_msg.content if isinstance(last_msg.content, str) else str(last_msg.content)
        abort_markers = ("Task tripped circuit breaker protection", "Task reached the maximum tool-call budget")
        if any(marker in final_text for marker in abort_markers):
            return False

        return len(final_text.strip()) > 0

    def _distill_trajectory(
        self, task_intent: str, messages: list[AnyMessage]
    ) -> tuple[list[str], list[str], str]:
        """Extract from the trajectory: 1) the successful tool chain; 2) recovered failures; 3) a lesson summary."""
        tool_chain: list[str] = []
        pitfalls: list[str] = []

        for msg in messages:
            if isinstance(msg, AIMessage) and msg.tool_calls:
                for tc in msg.tool_calls:
                    tool_chain.append(tc["name"])
            elif isinstance(msg, ToolMessage):
                content = msg.content if isinstance(msg.content, str) else str(msg.content)
                is_err = getattr(msg, "status", None) == "error" or content.startswith(
                    ("[LoopGuard", "[SelfHeal")
                )
                if is_err:
                    first_line = content.splitlines()[0][:140]
                    pitfalls.append(f"tool `{msg.name or 'unknown'}` raised: {first_line}")

        # Collapse consecutive repeats of a tool name while keeping phase order
        # (e.g. ["read_file", "read_file", "write_file"] -> ["read_file(x2)", "write_file"])
        compact_chain: list[str] = []
        for name in tool_chain:
            if compact_chain and compact_chain[-1].startswith(f"{name}("):
                count = int(compact_chain[-1].split("(x")[1][:-1]) + 1
                compact_chain[-1] = f"{name}(x{count})"
            elif compact_chain and compact_chain[-1] == name:
                compact_chain[-1] = f"{name}(x2)"
            else:
                compact_chain.append(name)

        final_text = (
            messages[-1].content
            if isinstance(messages[-1].content, str)
            else str(messages[-1].content)
        )

        if self.distiller_model is not None:
            prompt = (
                f"Summarize the key approach and caveats for completing the following task in one "
                f"sentence (max 100 words):\n"
                f"Task: {task_intent}\nTool chain: {' -> '.join(compact_chain)}\n"
                f"Recorded failures: {pitfalls or 'none'}\nFinal result excerpt: {final_text[:300]}"
            )
            resp = self.distiller_model.invoke([HumanMessage(content=prompt)])
            summary = resp.content if isinstance(resp.content, str) else str(resp.content)
        else:
            chain_str = " -> ".join(compact_chain) if compact_chain else "direct reasoning, no tools"
            summary = f"Recommended path: {chain_str}. Key result: {final_text[:120].replace(chr(10), ' ')}"

        return compact_chain, list(dict.fromkeys(pitfalls))[:3], summary.strip()

    def before_agent(
        self, state: HybridMemoryState, runtime: Runtime
    ) -> dict[str, Any] | None:
        if state.get("memory_injected"):
            return None

        messages = list(state.get("messages", []))
        task_intent = self._extract_initial_task(messages)
        if not task_intent:
            return {"memory_injected": True}

        hits = self.store.search_workflows(
            query=task_intent, top_k=self.top_k, min_score=self.min_score
        )
        if not hits:
            return {"memory_injected": True, "retrieved_memories": []}

        memory_blocks: list[str] = []
        serialized_hits: list[dict[str, Any]] = []
        for idx, (rec, score) in enumerate(hits, start=1):
            chain_text = " -> ".join(rec.tool_chain) if rec.tool_chain else "no tool calls"
            pitfall_text = (
                "; ".join(rec.pitfalls) if rec.pitfalls else "no recorded failures"
            )
            memory_blocks.append(
                f"Experience {idx} (similarity {score:.2f} | reused from {rec.success_count} successful runs):\n"
                f"- similar past task: {rec.task_intent}\n"
                f"- successful tool chain: {chain_text}\n"
                f"- pitfalls: {pitfall_text}\n"
                f"- strategy summary: {rec.summary}"
            )
            serialized_hits.append({**rec.to_dict(), "score": score})

        # Insert as a standalone HumanMessage before the first real task, compatible with the
        # message-role constraints of OpenAI / Anthropic / Qwen
        memory_msg = HumanMessage(
            content=(
                "[HybridMemory cross-session workflow recall]\n"
                "Below are similar execution trajectories retrieved from past successful tasks. Use them to plan "
                "steps and avoid known tool errors (if they conflict with the current task, the current "
                "instruction wins):\n\n"
                + "\n\n".join(memory_blocks)
            )
        )

        # Insert after the leading SystemMessage block
        insert_idx = 0
        for i, m in enumerate(messages):
            if isinstance(m, SystemMessage):
                insert_idx = i + 1
            else:
                break

        updated_messages = messages[:insert_idx] + [memory_msg] + messages[insert_idx:]
        return {
            "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *updated_messages],
            "retrieved_memories": serialized_hits,
            "memory_injected": True,
        }

    def after_agent(
        self, state: HybridMemoryState, runtime: Runtime
    ) -> dict[str, Any] | None:
        if state.get("memory_saved"):
            return None

        messages = list(state.get("messages", []))
        if not self._is_task_successful(state, messages):
            return {"memory_saved": True}

        task_intent = self._extract_initial_task(messages)
        if not task_intent:
            return {"memory_saved": True}

        tool_chain, pitfalls, summary = self._distill_trajectory(task_intent, messages)
        self.store.upsert_workflow(
            task_intent=task_intent,
            tool_chain=tool_chain,
            pitfalls=pitfalls,
            summary=summary,
        )
        return {"memory_saved": True}

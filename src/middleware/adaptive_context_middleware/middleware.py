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


class AdaptiveContextState(AgentState):
    """Extended state: persists archived raw tool outputs and token savings (read by the eval suite)."""

    archived_tool_outputs: NotRequired[dict[str, str]]
    compression_stats: NotRequired[dict[str, int]]


class AdaptiveContextMiddleware(AgentMiddleware[AdaptiveContextState]):
    """
    Tiered context compression middleware:
    - Tier 1 (Tool Output Pruning): once soft_limit_tokens is exceeded, truncate early verbose tool
      outputs and archive the originals.
    - Tier 2 (Rolling History Compaction): once hard_limit_tokens is exceeded, fold the middle turns
      into a structured summary.
    """

    state_schema = AdaptiveContextState

    def __init__(
        self,
        soft_limit_tokens: int = 6000,
        hard_limit_tokens: int = 10000,
        keep_recent_messages: int = 6,
        max_tool_output_chars: int = 400,
        tool_preview_chars: int = 160,
        summarizer_model: BaseChatModel | None = None,
    ) -> None:
        super().__init__()
        self.soft_limit_tokens = soft_limit_tokens
        self.hard_limit_tokens = hard_limit_tokens
        self.keep_recent_messages = keep_recent_messages
        self.max_tool_output_chars = max_tool_output_chars
        self.tool_preview_chars = tool_preview_chars
        self.summarizer_model = summarizer_model

    @staticmethod
    def _estimate_tokens(messages: list[AnyMessage]) -> int:
        """Dependency-free fast token estimate for mixed Chinese/English text (~3 chars = 1 token)."""
        total_chars = 0
        for msg in messages:
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            total_chars += len(content)
            if isinstance(msg, AIMessage) and msg.tool_calls:
                total_chars += len(str(msg.tool_calls))
        return total_chars // 3

    @staticmethod
    def _align_split_index(messages: list[AnyMessage], idx: int) -> int:
        """
        Safe boundary alignment: ensures a split point never separates an AIMessage(tool_calls)
        from its matching ToolMessage, which would trigger a 400 tool_call_id mismatch from
        the model API.
        """
        while idx > 0 and isinstance(messages[idx], ToolMessage):
            idx -= 1
        return idx

    def _compress_tier1_tool_outputs(
        self,
        messages: list[AnyMessage],
        archived: dict[str, str],
    ) -> tuple[list[AnyMessage], bool]:
        """Tier 1: archive oversized ToolMessages outside the protected window and replace them with a summary pointer."""
        cutoff = self._align_split_index(
            messages, max(0, len(messages) - self.keep_recent_messages)
        )
        changed = False
        new_messages: list[AnyMessage] = []

        for i, msg in enumerate(messages):
            if (
                i < cutoff
                and isinstance(msg, ToolMessage)
                and isinstance(msg.content, str)
                and len(msg.content) > self.max_tool_output_chars
                and not msg.content.startswith("[Tier-1 archived")
            ):
                archive_key = msg.tool_call_id or f"tool_msg_{i}"
                archived[archive_key] = msg.content
                preview = msg.content[: self.tool_preview_chars].replace("\n", " ")
                compressed_content = (
                    f"[Tier-1 archived historical tool output | archive_id={archive_key} | "
                    f"original_length={len(msg.content)} chars]\n"
                    f"key_snippet: {preview}..."
                )
                new_messages.append(
                    ToolMessage(
                        content=compressed_content,
                        tool_call_id=msg.tool_call_id,
                        name=msg.name,
                        status=getattr(msg, "status", "success"),
                    )
                )
                changed = True
            else:
                new_messages.append(msg)

        return new_messages, changed

    def _summarize_middle_messages(self, middle: list[AnyMessage]) -> str:
        """Build a summary of the middle trajectory (uses a lightweight summarizer model if configured, else rule-based extraction)."""
        if self.summarizer_model is not None:
            transcript_lines = []
            for m in middle:
                role = m.__class__.__name__.replace("Message", "")
                text = m.content if isinstance(m.content, str) else str(m.content)
                transcript_lines.append(f"[{role}]: {text[:500]}")
            prompt = (
                "Compress the following agent execution transcript into a structured summary of at most "
                "250 words. It must preserve: 1) completed subtasks and key data conclusions; "
                "2) tool calls that failed and why.\n\n"
                + "\n".join(transcript_lines)
            )
            resp = self.summarizer_model.invoke([HumanMessage(content=prompt)])
            return resp.content if isinstance(resp.content, str) else str(resp.content)

        # Deterministic fallback summary (no extra LLM latency or cost)
        bullets: list[str] = []
        for m in middle:
            text = (m.content if isinstance(m.content, str) else str(m.content)).strip()
            if isinstance(m, AIMessage) and m.tool_calls:
                tools = ", ".join(tc["name"] for tc in m.tool_calls)
                bullets.append(f"- called tools: {tools}")
            elif isinstance(m, ToolMessage):
                first_line = text.splitlines()[0][:120] if text else "empty result"
                bullets.append(f"  -> tool result ({m.name or 'tool'}): {first_line}")
            elif isinstance(m, HumanMessage) and text:
                bullets.append(f"- user follow-up instruction: {text[:120]}")

        compact_body = "\n".join(bullets[-12:]) if bullets else "Early information gathering completed."
        return compact_body

    def _compress_tier2_history(
        self, messages: list[AnyMessage]
    ) -> tuple[list[AnyMessage], bool]:
        """Tier 2: keep the system prompt + initial user goal + recent window, fold the middle turns."""
        if len(messages) <= self.keep_recent_messages + 2:
            return messages, False

        # 1. Anchor the protected head (SystemMessage + first HumanMessage to prevent goal drift)
        head_end = 0
        found_first_human = False
        for i, msg in enumerate(messages):
            if isinstance(msg, SystemMessage):
                head_end = i + 1
            elif isinstance(msg, HumanMessage) and not found_first_human:
                head_end = i + 1
                found_first_human = True
                break
            else:
                break

        # 2. Anchor the protected tail (with ToolMessage boundary alignment)
        tail_start = self._align_split_index(
            messages, max(head_end, len(messages) - self.keep_recent_messages)
        )

        middle = messages[head_end:tail_start]
        if len(middle) < 2:
            return messages, False

        summary_text = self._summarize_middle_messages(middle)
        # Carry the summary in a HumanMessage: some models forbid a SystemMessage mid-conversation
        summary_msg = HumanMessage(
            content=(
                f"[Tier-2 compacted trajectory summary ({len(middle)} early messages folded)]\n"
                f"{summary_text}"
            )
        )
        compacted = messages[:head_end] + [summary_msg] + messages[tail_start:]
        return compacted, True

    def before_model(
        self, state: AdaptiveContextState, runtime: Runtime
    ) -> dict[str, Any] | None:
        messages = list(state.get("messages", []))
        before_tokens = self._estimate_tokens(messages)

        if before_tokens < self.soft_limit_tokens:
            return None

        archived = dict(state.get("archived_tool_outputs", {}))
        stats = dict(
            state.get(
                "compression_stats",
                {"tier1_count": 0, "tier2_count": 0, "total_tokens_saved": 0},
            )
        )

        # Trigger Tier 1
        updated_messages, t1_changed = self._compress_tier1_tool_outputs(
            messages, archived
        )
        if t1_changed:
            stats["tier1_count"] += 1

        # Check whether Tier 2 hard threshold is still exceeded after Tier 1
        after_t1_tokens = self._estimate_tokens(updated_messages)
        t2_changed = False
        if after_t1_tokens >= self.hard_limit_tokens:
            updated_messages, t2_changed = self._compress_tier2_history(updated_messages)
            if t2_changed:
                stats["tier2_count"] += 1

        if not (t1_changed or t2_changed):
            return None

        after_tokens = self._estimate_tokens(updated_messages)
        stats["total_tokens_saved"] += max(0, before_tokens - after_tokens)

        # Atomically replace the message list in the LangGraph state via REMOVE_ALL_MESSAGES
        return {
            "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *updated_messages],
            "archived_tool_outputs": archived,
            "compression_stats": stats,
        }

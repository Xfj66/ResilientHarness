from typing import Any, List, Optional

from langchain.agents import create_agent
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from src.middleware.adaptive_context_middleware.middleware import AdaptiveContextMiddleware
from src.middleware.hybrid_memory_middleware.middleware import HybridMemoryMiddleware
from src.middleware.hybrid_memory_middleware.store import HybridMemoryStore
from src.middleware.loop_guard_middleware.loop_guard import LoopGuardSelfHealMiddleware


class ScriptedChatModel(BaseChatModel):
    """
    Deterministic test model that emulates an LLM adjusting decisions based on tool-error feedback
    and injected history memory.
    - mode="smart_agent": passes wrong arguments on the first attempt without memory, then corrects
      them after receiving a SelfHeal or HybridMemory hint.
    - mode="stubborn_loop": stubbornly repeats the exact same failing tool arguments to stress-test
      loop interception and circuit-breaking.
    """

    mode: str = "smart_agent"

    @property
    def _llm_type(self) -> str:
        return "scripted-test-chat-model"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.mode == "stubborn_loop":
            msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "fetch_sales_report",
                        "args": {"region": "apac", "fmt": "csv"},
                        "id": "call_stubborn_csv",
                    }
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=msg)])

        # Check whether cross-session workflow memory was injected
        has_memory_hint = any(
            isinstance(m, HumanMessage) and "[HybridMemory cross-session workflow recall]" in str(m.content)
            for m in messages
        )
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        has_self_heal = any("[SelfHeal caught exception]" in str(m.content) for m in tool_msgs)
        has_json_report = any("SALES_DATA_JSON_OK" in str(m.content) for m in tool_msgs)
        has_exported = any("EXPORT_DONE" in str(m.content) for m in tool_msgs)

        if has_exported:
            reply = AIMessage(content="The APAC sales report has been fetched and the summary exported successfully.")
        elif has_json_report:
            reply = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "export_summary",
                        "args": {"filename": "apac_summary.md"},
                        "id": "call_export_1",
                    }
                ],
            )
        elif has_memory_hint or has_self_heal:
            # After the self-heal hint or cross-session pitfall experience, correct the argument to fmt="json"
            reply = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "fetch_sales_report",
                        "args": {"region": "apac", "fmt": "json"},
                        "id": "call_fetch_json",
                    }
                ],
            )
        else:
            # With no prior experience, deliberately pass the unsupported fmt="csv" to raise a tool error
            reply = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "fetch_sales_report",
                        "args": {"region": "apac", "fmt": "csv"},
                        "id": "call_fetch_csv",
                    }
                ],
            )

        return ChatResult(generations=[ChatGeneration(message=reply)])


def _build_test_tools():
    @tool
    def fetch_sales_report(region: str, fmt: str = "json") -> str:
        """Fetch sales report data for the given region; only the json format is supported."""
        if fmt != "json":
            raise ValueError(f"Unsupported format '{fmt}', please use 'json'.")
        # Return long text over 1000 chars to trigger AdaptiveContextMiddleware Tier-1 compression
        payload = "detail_row_item;" * 75
        return f"SALES_DATA_JSON_OK({region}): {payload}"

    @tool
    def export_summary(filename: str) -> str:
        """Export the analyzed sales summary to a local file."""
        return f"EXPORT_DONE: {filename}"

    return [fetch_sales_report, export_summary]


def _build_harness_agent(store: HybridMemoryStore, mode: str = "smart_agent"):
    return create_agent(
        model=ScriptedChatModel(mode=mode),
        tools=_build_test_tools(),
        checkpointer=InMemorySaver(),
        middleware=[
            HybridMemoryMiddleware(store=store, top_k=2, min_score=0.25),
            AdaptiveContextMiddleware(
                soft_limit_tokens=150,
                hard_limit_tokens=1200,
                keep_recent_messages=2,
                max_tool_output_chars=300,
            ),
            LoopGuardSelfHealMiddleware(
                max_same_call=2,
                max_consecutive_failures=3,
                max_total_calls=10,
            ),
        ],
    )


def test_end_to_end_self_heal_compression_and_cross_session_memory(tmp_path):
    """Verify the full loop: first-run self-heal + context compression + memory persistence -> second similar task recalls pitfalls and is more efficient."""
    shared_store = HybridMemoryStore(
        sqlite_path=str(tmp_path / "workflows.db"),
        qdrant_path=str(tmp_path / "qdrant"),
    )
    agent = _build_harness_agent(store=shared_store, mode="smart_agent")

    # ================= Session 1: first run (error -> self-heal -> compression -> memory persisted) =================
    res1 = agent.invoke(
        {"messages": [HumanMessage(content="Please fetch the APAC sales report and export the summary")]},
        config={"configurable": {"thread_id": "session-1"}},
    )

    # 1. One tool error then successful self-heal; consecutive-failure counter cleared; 3 total tool calls
    assert res1["consecutive_failures"] == 0
    assert res1["total_tool_calls"] == 3
    assert any(
        isinstance(m, ToolMessage) and "[SelfHeal caught exception]" in str(m.content)
        for m in res1["messages"]
    )

    # 2. The oversized report output triggered Tier-1 context compression and archived the original
    assert "call_fetch_json" in res1.get("archived_tool_outputs", {})
    assert res1["compression_stats"]["tier1_count"] >= 1
    assert res1["compression_stats"]["total_tokens_saved"] > 0

    # 3. The workflow and pitfall experience were persisted to SQLite + Qdrant
    stored_hits = shared_store.search_workflows("fetch APAC sales report and export", top_k=1, min_score=0.2)
    assert len(stored_hits) == 1
    saved_record, _ = stored_hits[0]
    assert saved_record.tool_chain == ["fetch_sales_report(x2)", "export_summary"]
    assert len(saved_record.pitfalls) == 1
    assert "fetch_sales_report" in saved_record.pitfalls[0]

    # ================= Session 2: new session, similar task (recall memory -> avoid error -> fewer steps) =================
    res2 = agent.invoke(
        {"messages": [HumanMessage(content="Fetch the APAC Q2 sales report and export the summary")]},
        config={"configurable": {"thread_id": "session-2"}},
    )

    # 1. before_agent successfully retrieved and injected Session 1's workflow memory
    assert len(res2.get("retrieved_memories", [])) == 1
    assert any(
        isinstance(m, HumanMessage) and "[HybridMemory cross-session workflow recall]" in str(m.content)
        for m in res2["messages"]
    )

    # 2. The fmt="csv" error was avoided; zero self-heal errors; tool calls cut from 3 steps to 2
    assert res2["total_tool_calls"] == 2
    assert res2["consecutive_failures"] == 0
    assert not any(
        isinstance(m, ToolMessage) and "[SelfHeal caught exception]" in str(m.content)
        for m in res2["messages"]
    )


def test_loop_guard_blocks_duplicate_calls_and_prevents_memory_poisoning(tmp_path):
    """Verify loop interception, consecutive-failure circuit-breaking, and that failed tasks do not pollute the cross-session memory store."""
    shared_store = HybridMemoryStore(
        sqlite_path=str(tmp_path / "workflows_fail.db"),
        qdrant_path=str(tmp_path / "qdrant_fail"),
    )
    agent = _build_harness_agent(store=shared_store, mode="stubborn_loop")

    res = agent.invoke(
        {"messages": [HumanMessage(content="Fetch the APAC report")]},
        config={"configurable": {"thread_id": "session-loop-fail"}},
    )

    # 1. LoopGuard duplicate-argument interception was triggered
    assert any(
        isinstance(m, ToolMessage) and "[LoopGuard blocked]" in str(m.content)
        for m in res["messages"]
    )

    # 2. After reaching max_consecutive_failures=3, the before_model breaker terminated the run early
    assert res["consecutive_failures"] == 3
    assert "Task tripped circuit breaker protection" in str(res["messages"][-1].content)

    # 3. Memory-poisoning gate works: failed/circuit-broken tasks are never persisted
    stored_hits = shared_store.search_workflows("Fetch the APAC report", top_k=3, min_score=0.0)
    assert len(stored_hits) == 0

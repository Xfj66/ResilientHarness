import hashlib
import json
from typing import Any, Callable
from typing_extensions import NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain.agents.middleware.types import ToolCallRequest
from langchain.messages import AIMessage, ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Command


class LoopGuardState(AgentState):
    """Extended LangGraph AgentState so fault-tolerance metrics persist with the checkpointer."""

    # Recent tool-call fingerprints: [{"hash": str, "tool": str, "ok": bool}, ...]
    tool_call_history: NotRequired[list[dict[str, Any]]]
    # Consecutive tool failures (reset to zero after any successful call)
    consecutive_failures: NotRequired[int]
    # Total tool-call steps so far in the current task (for the budget breaker)
    total_tool_calls: NotRequired[int]


class LoopGuardSelfHealMiddleware(AgentMiddleware[LoopGuardState]):
    """
    Circuit-breaker and self-heal middleware:
    1. Loop interception: detect repeated calls with identical (tool_name, args) and force a
       reflection instruction into the loop.
    2. Failure self-heal: catch tool exceptions and return a structured error attribution hint
       instead of a raw stack trace.
    3. Budget closure: on reaching the maximum consecutive failures or maximum steps, terminate
       gracefully via jump_to="end".
    """

    state_schema = LoopGuardState

    def __init__(
        self,
        max_same_call: int = 2,
        max_consecutive_failures: int = 3,
        max_total_calls: int = 15,
        history_window: int = 6,
    ) -> None:
        super().__init__()
        self.max_same_call = max_same_call
        self.max_consecutive_failures = max_consecutive_failures
        self.max_total_calls = max_total_calls
        self.history_window = history_window

    @staticmethod
    def _fingerprint(tool_name: str, args: dict[str, Any]) -> str:
        """Hash the tool name and normalized args so differing key order cannot bypass detection."""
        canonical = json.dumps(
            {"tool": tool_name, "args": args},
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        state = request.state
        tool_call = request.tool_call
        tool_name = tool_call["name"]
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call["id"]

        history: list[dict[str, Any]] = list(state.get("tool_call_history", []))
        consecutive_failures: int = state.get("consecutive_failures", 0)
        total_calls: int = state.get("total_tool_calls", 0)

        call_hash = self._fingerprint(tool_name, tool_args)
        recent_same_count = sum(
            1 for item in history[-self.history_window :] if item["hash"] == call_hash
        )

        # 1. Loop interception: identical tool + args repeated past the threshold, short-circuit
        #    without executing the real tool
        if recent_same_count >= self.max_same_call:
            new_failures = consecutive_failures + 1
            reflection_msg = ToolMessage(
                tool_call_id=tool_call_id,
                name=tool_name,
                status="error",
                content=(
                    f"[LoopGuard blocked] You have already called `{tool_name}` with exactly the same "
                    f"arguments {recent_same_count} times recently. Do not repeat the same operation!\n"
                    f"Reflect now: 1) check whether an argument is missing or malformed; 2) switch to another "
                    f"tool or split the subtask; 3) if required information is missing, ask the user directly."
                ),
            )
            return Command(
                update={
                    "messages": [reflection_msg],
                    "consecutive_failures": new_failures,
                    "total_tool_calls": total_calls + 1,
                }
            )

        # 2. Execute the real tool and catch exceptions for self-heal
        try:
            result = handler(request)
        except Exception as exc:
            new_failures = consecutive_failures + 1
            history.append({"hash": call_hash, "tool": tool_name, "ok": False})
            heal_msg = ToolMessage(
                tool_call_id=tool_call_id,
                name=tool_name,
                status="error",
                content=(
                    f"[SelfHeal caught exception] Tool `{tool_name}` failed "
                    f"({type(exc).__name__}: {exc}).\n"
                    f"Consecutive failures so far: {new_failures}/{self.max_consecutive_failures}.\n"
                    f"Fix the arguments based on the error and retry, or switch to an alternative. "
                    f"Do not abandon the task outright."
                ),
            )
            return Command(
                update={
                    "messages": [heal_msg],
                    "tool_call_history": history[-self.history_window :],
                    "consecutive_failures": new_failures,
                    "total_tool_calls": total_calls + 1,
                }
            )

        # 3. Handle a ToolMessage where the tool itself caught the error and returned status="error"
        is_tool_error = isinstance(result, ToolMessage) and getattr(result, "status", None) == "error"
        history.append({"hash": call_hash, "tool": tool_name, "ok": not is_tool_error})

        if isinstance(result, ToolMessage):
            return Command(
                update={
                    "messages": [result],
                    "tool_call_history": history[-self.history_window :],
                    "consecutive_failures": (consecutive_failures + 1) if is_tool_error else 0,
                    "total_tool_calls": total_calls + 1,
                }
            )

        # If the downstream tool already returned a Command, pass it through
        return result

    @hook_config(can_jump_to=["end"])
    def before_model(
        self, state: LoopGuardState, runtime: Runtime
    ) -> dict[str, Any] | None:
        """Check breaker conditions before each model step to avoid burning tokens indefinitely."""
        consecutive_failures = state.get("consecutive_failures", 0)
        total_calls = state.get("total_tool_calls", 0)

        if consecutive_failures >= self.max_consecutive_failures:
            return {
                "messages": [
                    AIMessage(
                        content=(
                            f"Task tripped circuit breaker protection: {consecutive_failures} consecutive "
                            "tool failures. Check the input arguments, tool permissions, or external "
                            "service status before retrying."
                        )
                    )
                ],
                "jump_to": "end",
            }

        if total_calls >= self.max_total_calls:
            return {
                "messages": [
                    AIMessage(
                        content=(
                            f"Task reached the maximum tool-call budget ({self.max_total_calls} steps) "
                            "and was terminated automatically to prevent an infinite loop."
                        )
                    )
                ],
                "jump_to": "end",
            }

        return None

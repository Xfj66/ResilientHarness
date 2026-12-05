from langchain.agents import create_agent

from src.context.context import Context
from src.middleware.api_middleware.middleware import ApiMiddleware
from src.middleware.ask_question_middleware.middleware import AskQuestionMiddleware
from src.middleware.dymanic_model.middleware import DynamicModelMiddleware
from src.middleware.dymanic_prompt.middleware import DynamicPromptMiddleware
from src.middleware.filesystem_middleware.middleware import FilesystemMiddleware
from src.middleware.skills_middleware.middleware import SkillsMiddleware
from src.middleware.subagent_middleware.middleware import SubagentMiddleware
from src.middleware.think_middleware.middleware import ThinkMiddleware
from src.middleware.todo_middleware.middleware import TodoListMiddleware
from src.middleware.adaptive_context_middleware.middleware import AdaptiveContextMiddleware
from src.middleware.hybrid_memory_middleware.middleware import HybridMemoryMiddleware
from src.middleware.hybrid_memory_middleware.store import HybridMemoryStore
from src.middleware.loop_guard_middleware.loop_guard import LoopGuardSelfHealMiddleware

# Initialize the cross-session shared store: multiple threads/sessions reuse the same persistent memory
memory_store = HybridMemoryStore(
    sqlite_path="data/memory/workflows.db",
    qdrant_path="data/memory/qdrant",
)

agent = create_agent(
    # Initial model; DynamicModelMiddleware overrides it per run from context.model.
    model="anthropic:claude-opus-4-7",
    tools=[],
    context_schema=Context,
    middleware=[
        # Order matters for the system prompt: DynamicPromptMiddleware SETS it,
        # TodoListMiddleware APPENDS to it — so prompt must come first.
        DynamicPromptMiddleware(),
        TodoListMiddleware(),
        ThinkMiddleware(),
        FilesystemMiddleware(),
        ApiMiddleware(),
        SkillsMiddleware(),
        SubagentMiddleware(),
        AskQuestionMiddleware(),
        DynamicModelMiddleware(),
        HybridMemoryMiddleware(
           store=memory_store,
           top_k=2,
           min_score=0.35,
        ),
        AdaptiveContextMiddleware(
            soft_limit_tokens=6000,
            hard_limit_tokens=10000,
            keep_recent_messages=6,
            max_tool_output_chars=400,
        ),
        LoopGuardSelfHealMiddleware(
            max_same_call=2,
            max_consecutive_failures=3,
            max_total_calls=15,
        ),
    ],
)

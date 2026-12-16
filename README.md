# TPM Agent

An expert Technical Program Manager agent built with LangChain v1, to put the
[lca-lc-foundations](https://github.com/langchain-ai/lca-lc-foundations) course into practice.

## Setup

```bash
cp .env.example .env        # add OPENAI_API_KEY (+ LANGSMITH_API_KEY for traces)
uv sync
uv run pytest               # tool tests (no API key needed)
uv run python chat.py       # talk to the agent
```

## Roadmap

| Step | What | Course concepts | Status |
|---|---|---|---|
| 1 | Core agent: persona prompt + `create_program_charter` + `review_project_plan` tools | `create_agent`, `@tool`, structured output, prompting (M1, M2.3) | ⏳ |
| 2 | Memory + program state (risks, milestones) | checkpointer, `AgentState`, `ToolRuntime`, `Command` (M1.3, M2.2) | |
| 3 | Middleware: mode-based dynamic prompt, HITL on "send", message trimming | `@dynamic_prompt`, `HumanInTheLoopMiddleware`, `@wrap_model_call` (M3) | |
| 4 | UI: `langgraph dev` + Studio, then `agent-chat-ui`, deployed | `langgraph.json`, deployment (M3) | |
| 5 | Public MCP server wrapping the agent (auth + rate limit) | FastMCP, streamable HTTP (M2.1) | |

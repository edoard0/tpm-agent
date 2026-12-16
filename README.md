# TPM Agent

An expert Technical Program Manager agent built with LangChain v1, to put the
[lca-lc-foundations](https://github.com/langchain-ai/lca-lc-foundations) course into practice.
It turns business cases into program charters and reviews project plans for risks.
It's served as a web chat **and** as an MCP server that other AI agents can call.

**Status (2026-12-16): paused.** The agent is complete and was deployed on Render.
Open ideas are listed under [Next steps](#next-steps).

## What it does

| Tool | Input | Output |
|---|---|---|
| `create_program_charter` | Business case: pasted text, a Google Doc link, or a file in `data/` | Structured charter: objectives, success metrics, scope, milestones, stakeholders, risks, open questions. Gaps are marked `TBD`, never invented |
| `review_project_plan` | Plan CSV: pasted text, a Google Sheets link, or a file in `data/` | Overall Green/Yellow/Red, critical path, and findings: missing owners, overdue or blocked tasks, dependency conflicts, overloaded owners |

Google links must be shared as "Anyone with the link → Viewer".

## How it's built

```
Browser ──▶ /        chat page (static/index.html)
        ──▶ /chat    ┐
MCP client ─▶ /mcp   ┴─▶ run_agent() ──▶ LangChain agent ──▶ tools ──▶ OpenAI
                         (server.py)      (agent.py)
```

| File | Role |
|---|---|
| `agent.py` | System prompt, the two tools, `build_agent(checkpointer=None)` |
| `plan_checks.py` | Plan review in plain Python, no LLM: parsing, critical path, risk checks, RAG rules |
| `sources.py` | Reads text, Google Docs/Sheets, or `data/` files. Only reads inside `data/` and only fetches Google URLs, because the agent is public |
| `server.py` | FastAPI app: chat page, `/chat`, MCP endpoint (`ask_tpm` tool), access key and rate limit |
| `chat.py` | Terminal chat that shows each tool call |
| `langgraph.json` | Config for `langgraph dev` / LangGraph Studio |
| `render.yaml` | Render deployment config |

**Design choices**
- **Facts come from code, judgment from the model.** Plan checks are plain Python, so the same plan always gives the same findings. The charter is an LLM call inside the tool with structured output, so every charter has the same sections.
- **Tools return `{"error": ...}` instead of raising**, so the model can read the problem and fix its input.
- **Persistence belongs to whatever runs the agent.** `langgraph dev` brings its own and rejects a custom checkpointer. `chat.py` and `server.py` pass `InMemorySaver()`.

## Run locally

```bash
cp .env.example .env              # add OPENAI_API_KEY (+ LANGSMITH_API_KEY for tracing)
uv sync
uv run pytest                     # 14 tests, no API key needed (tools + server use fakes)

uv run python chat.py             # terminal chat
uv run uvicorn server:app --reload  # web chat at http://localhost:8000, MCP at /mcp
uv run langgraph dev              # LangGraph Studio
```

Try: *"Review the plan in sample_plan.csv"* or *"Create a charter from sample_business_case.md"*.

## Deploy (Render, free tier)

1. **New + → Blueprint** in Render, then pick this repo. `render.yaml` configures everything.
2. Set the environment variables:
   - `OPENAI_API_KEY`
   - `ACCESS_KEY`: callers must send it in an `X-Access-Key` header. Leave it empty for open access.
   - `RATE_LIMIT`: requests per IP per hour, 20 by default.
3. Set a monthly budget limit on the OpenAI project before sharing the URL.

The free tier sleeps when idle, so the first request takes about 30 seconds, and conversations are lost on restart (in-memory checkpointer).

LangSmith Deployment needs the Plus plan, which is why this project hosts itself.

## Connect an MCP client

```bash
claude mcp add --transport http tpm-agent https://YOUR-APP.onrender.com/mcp --header "X-Access-Key: YOUR_KEY"
```

`ask_tpm(question, thread_id=None)` returns `{reply, thread_id, tools_used}`. To ask a follow-up, pass back the `thread_id` from the previous call.

## Roadmap

| Step | What | Course concepts | Status |
|---|---|---|---|
| 1 | Core agent: TPM prompt + charter and plan-review tools | `create_agent`, `@tool`, structured output (M1, M2.3) | ✅ |
| 2 | Memory | checkpointer, `thread_id` (M1.3) | ✅ |
| 3 | Middleware: approval before outbound actions, mode-based prompts, message trimming | `HumanInTheLoopMiddleware`, `@dynamic_prompt` (M3) | ⬜ |
| 4 | Web UI, deployed | FastAPI + Render; `langgraph dev` + Studio locally | ✅ |
| 5 | MCP server others can call | FastMCP, streamable HTTP (M2.1) | ✅ |

## Next steps

- [ ] Add each task's owner to plan-review findings. Today the agent can misreport an owner as "unassigned".
- [ ] Agent as an MCP client (`langchain-mcp-adapters`), starting with web search (Tavily). Don't connect personal or work data (Jira, Notion) to the public deployment: every visitor could read it through the agent.
- [ ] Save charters to Google Docs and plan reviews to Google Sheets
- [ ] Postgres checkpointer so conversations survive restarts
- [ ] Step 3 middleware

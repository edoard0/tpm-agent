"""
TPM Agent web server: one app, three things on one URL.

    GET  /        → the chat page (static/index.html)
    POST /chat    → the chat page talks to the agent here
    POST /mcp     → MCP endpoint: any MCP client can call the `ask_tpm` tool

Run locally:   uv run uvicorn server:app --reload
Then open:     http://localhost:8000

Course refs:
  - module-1/1.3_memory.ipynb          (checkpointer + thread_id)
  - module-2/resources/2.1_mcp_server.py (FastMCP, @mcp.tool)

YOUR JOB: fill in the two `TODO(you)` sections: `run_agent` and `ask_tpm`.
Everything else is boilerplate (web plumbing + security).
"""

from dotenv import load_dotenv

load_dotenv()

import os
import secrets
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from langgraph.checkpoint.memory import InMemorySaver
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

from agent import build_agent

# ---------------------------------------------------------------------------
# The agent. WE own persistence now (no LangSmith platform), so we pass a
# checkpointer. InMemorySaver = RAM: conversations vanish on restart. Swap for
# a Postgres checkpointer later without touching anything else.
# ---------------------------------------------------------------------------
agent = build_agent(checkpointer=InMemorySaver())


# ---------------------------------------------------------------------------
# 1. THE CORE: one function both the chat page and MCP use.
# ---------------------------------------------------------------------------
async def run_agent(message: str, thread_id: str) -> dict:
    """Send one user message to the agent on a given thread.

    Returns {"reply": str, "tools_used": [tool names called THIS turn]}.
    """
    # 1. Run the agent loop (model → tools → model … → final answer).
    #    `await` = while this request waits on OpenAI, the server keeps
    #    serving other users instead of freezing.
    #    The checkpointer loads this thread's history first, so we only send
    #    the NEW message, exactly like chat.py.
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": message}]},
        config={"configurable": {"thread_id": thread_id}},
    )
    messages = result["messages"]  # the WHOLE thread: old turns + this one

    # 2. The agent's final answer is always the last message.
    reply = messages[-1].text

    # 3. Tools used THIS turn: walk backwards from the end and stop at the
    #    user's message, so earlier turns' tool calls aren't counted.
    tools_used = []
    for msg in reversed(messages):
        if msg.type == "human":
            break
        for call in getattr(msg, "tool_calls", None) or []:  # only AI messages have tool_calls
            tools_used.append(call["name"])
    tools_used.reverse()  # back to the order they were called

    return {"reply": reply, "tools_used": tools_used}


# ---------------------------------------------------------------------------
# 2. MCP SERVER (same pattern as the course's 2.1_mcp_server.py)
# ---------------------------------------------------------------------------
# stateless_http + json_response: each MCP request is independent and returns
# plain JSON. Simplest to host, and plays well with free-tier servers that
# restart. host="0.0.0.0": tells the MCP SDK we're serving the public internet
# (on "127.0.0.1" it rejects any request not addressed to localhost).
mcp = FastMCP("tpm-agent", stateless_http=True, json_response=True, host="0.0.0.0")


@mcp.tool()
async def ask_tpm(question: str, thread_id: str | None = None) -> dict:
    """Ask an expert Technical Program Manager agent. Use it to:
    - turn a business case into a structured program charter (objectives,
      success metrics, scope, milestones, stakeholders, risks, open questions);
    - review a project plan for risks (missing owners, overdue/blocked tasks,
      dependency conflicts, overloaded owners) with the critical path and an
      overall Green/Yellow/Red status;
    - get TPM advice on planning, RAID, status reporting and decisions.

    `question`: your request, including the FULL business case text, the plan
    as CSV text (columns: task, owner, start_date, end_date, duration_days,
    depends_on, status), or a link to a Google Doc/Sheet shared as "Anyone
    with the link". Don't summarise documents first; pass them verbatim.

    `thread_id`: omit to start a new conversation. To ask a follow-up, pass
    the thread_id returned by the previous call.

    Returns {"reply": the agent's answer in markdown, "thread_id": str,
    "tools_used": [str]}.
    """
    # No thread_id → new conversation. "mcp-" prefix keeps MCP threads easy
    # to tell apart from web-chat threads (both live in the same checkpointer).
    thread_id = thread_id or f"mcp-{uuid.uuid4()}"
    result = await run_agent(question, thread_id)
    # Return the thread_id: without it, the caller can't ask a follow-up.
    return {**result, "thread_id": thread_id}


# ---------------------------------------------------------------------------
# 3. SECURITY (boilerplate). Two env vars control it:
#   ACCESS_KEY      if set, every /chat and /mcp call must send header
#                   `X-Access-Key: <key>`. Unset = open to everyone.
#   RATE_LIMIT      max agent calls per IP per hour (default 20).
# Plus: set a monthly budget on your OpenAI project; it's your last line of
# defense if everything else fails.
# ---------------------------------------------------------------------------
ACCESS_KEY = os.getenv("ACCESS_KEY", "")
RATE_LIMIT = int(os.getenv("RATE_LIMIT", "20"))
WINDOW_SECONDS = 3600
_calls: dict[str, deque] = defaultdict(deque)
PROTECTED = ("/chat", "/mcp")


def _client_ip(request: Request) -> str:
    # Behind Render's proxy the real IP is the first X-Forwarded-For entry.
    fwd = request.headers.get("x-forwarded-for")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "?")


def _rate_limited(ip: str) -> bool:
    now, q = time.monotonic(), _calls[ip]
    while q and now - q[0] > WINDOW_SECONDS:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        return True
    q.append(now)
    return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with mcp.session_manager.run():  # MCP needs its manager running
        yield


app = FastAPI(title="TPM Agent", lifespan=lifespan)


@app.middleware("http")
async def guard(request: Request, call_next):
    if request.method == "POST" and request.url.path.startswith(PROTECTED):
        sent = request.headers.get("x-access-key", "")
        if ACCESS_KEY and not secrets.compare_digest(sent, ACCESS_KEY):
            return JSONResponse({"error": "Missing or wrong X-Access-Key header."}, status_code=401)
        if _rate_limited(_client_ip(request)):
            return JSONResponse({"error": f"Rate limit: {RATE_LIMIT} requests per hour."}, status_code=429)
    return await call_next(request)


# ---------------------------------------------------------------------------
# 4. CHAT ROUTES (boilerplate: thin wrappers around run_agent)
# ---------------------------------------------------------------------------
STATIC = Path(__file__).parent / "static"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=50_000)
    # The browser generates a random UUID per conversation, so threads can't
    # be guessed and users can't read each other's history.
    thread_id: str = Field(min_length=8, max_length=64)


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
async def health():
    return {"ok": True, "access_key_required": bool(ACCESS_KEY)}


@app.post("/chat")
async def chat(req: ChatRequest):
    try:
        return await run_agent(req.message, req.thread_id)
    except NotImplementedError:
        raise HTTPException(501, "run_agent() isn't written yet: see server.py TODO(you).")


# Mount MCP last: it serves /mcp; routes above take priority.
app.mount("/", mcp.streamable_http_app())

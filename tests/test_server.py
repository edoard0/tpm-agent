"""
Server tests with a FAKE agent: no OpenAI calls, no API key, free to run.

    uv run pytest

The run_agent tests fail until you write run_agent() in server.py.
"""

import asyncio

import pytest
from fastapi.testclient import TestClient
from langchain.messages import AIMessage, HumanMessage, ToolMessage

import server


class FakeAgent:
    """Stands in for the real agent. Returns a thread history with an OLD turn
    (that used a tool) and a NEW turn, so we can check tools_used only counts
    the new turn."""

    async def ainvoke(self, input, config):
        assert config["configurable"]["thread_id"] == "thread-123"
        return {
            "messages": [
                HumanMessage("old question"),
                AIMessage("", tool_calls=[{"name": "create_program_charter", "args": {}, "id": "1"}]),
                ToolMessage("{}", tool_call_id="1"),
                AIMessage("old answer"),
                HumanMessage(input["messages"][0]["content"]),
                AIMessage("", tool_calls=[{"name": "review_project_plan", "args": {}, "id": "2"}]),
                ToolMessage("{}", tool_call_id="2"),
                AIMessage("Plan is Red."),
            ]
        }


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(server, "agent", FakeAgent())
    monkeypatch.setattr(server, "ACCESS_KEY", "")
    server._calls.clear()
    # No `with`: skips the app's startup hook, so the MCP session manager
    # (which may only start once per process) isn't started for every test.
    return TestClient(server.app)


# --- your run_agent() ---------------------------------------------------------
def test_run_agent_returns_last_reply_and_only_this_turns_tools(monkeypatch):
    monkeypatch.setattr(server, "agent", FakeAgent())
    out = asyncio.run(server.run_agent("review my plan", "thread-123"))
    assert out == {"reply": "Plan is Red.", "tools_used": ["review_project_plan"]}


def test_chat_endpoint(client):
    res = client.post("/chat", json={"message": "review my plan", "thread_id": "thread-123"})
    assert res.status_code == 200
    assert res.json()["reply"] == "Plan is Red."


# --- boilerplate: security ------------------------------------------------------
def test_access_key_required_when_set(client, monkeypatch):
    monkeypatch.setattr(server, "ACCESS_KEY", "s3cret")
    body = {"message": "hi", "thread_id": "thread-123"}
    assert client.post("/chat", json=body).status_code == 401
    assert client.post("/chat", json=body, headers={"x-access-key": "wrong"}).status_code == 401


def test_rate_limit(client, monkeypatch):
    monkeypatch.setattr(server, "RATE_LIMIT", 2)
    body = {"message": "hi", "thread_id": "short"}  # too short → 422, but still counted
    codes = [client.post("/chat", json=body).status_code for _ in range(3)]
    assert codes[-1] == 429


def test_page_and_health(client):
    assert "TPM Agent" in client.get("/").text
    assert client.get("/health").json()["ok"] is True

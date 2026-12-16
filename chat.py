"""
Terminal REPL for the TPM agent (boilerplate — no need to edit).

    uv run python chat.py

It streams with stream_mode="updates", so you see each step of the agent
loop: model -> tool call -> tool result -> model -> final answer.

It sends ONLY the new message each turn, with a fixed thread_id. Memory
comes from the InMemorySaver checkpointer passed below: it stores the thread's
history in RAM (lost when you quit). `langgraph dev` doesn't use this file;
it brings its own persistence.
"""

from langgraph.checkpoint.memory import InMemorySaver

from agent import build_agent

agent = build_agent(checkpointer=InMemorySaver())

CONFIG = {"configurable": {"thread_id": "local-cli"}}


def main() -> None:
    print("TPM agent. Ctrl-C to quit.\n")
    while True:
        try:
            user = input("you> ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            return
        if not user:
            continue

        for update in agent.stream(
            {"messages": [{"role": "user", "content": user}]},
            config=CONFIG,
            stream_mode="updates",
        ):
            for node, payload in update.items():
                if not payload or "messages" not in payload:
                    continue
                msg = payload["messages"][-1]
                for call in getattr(msg, "tool_calls", None) or []:
                    print(f"  [tool call] {call['name']}({call['args']})")
                if msg.type == "tool":
                    print(f"  [tool result] {msg.content[:300]}")
                elif msg.type == "ai" and msg.content:
                    print(f"\nagent> {msg.text}\n")


if __name__ == "__main__":
    main()

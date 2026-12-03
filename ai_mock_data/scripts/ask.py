"""Ask one question from the command line and print the activity stream.

    python -m scripts.ask jane.viewer "How do I restart the payment gateway?" [--thread t1]
"""
from __future__ import annotations

import argparse
import asyncio
import uuid

from app.core.logging import configure_logging
from app.graph.runner import stream_turn
from app.security.users import login


async def main(username: str, question: str, thread_id: str) -> None:
    user = login(username)
    async for event in stream_turn(user, thread_id, question):
        if event.type == "answer":
            print("\n" + "=" * 70)
            print(event.data["answer"])
            print("-" * 70)
            print({k: v for k, v in event.data.items() if k != "answer"})
        else:
            print(f"[{event.type}] {event.data}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("username", choices=["jane.viewer", "john.analyst", "ada.admin"])
    parser.add_argument("question")
    parser.add_argument("--thread", default=None)
    a = parser.parse_args()
    configure_logging("WARNING")
    asyncio.run(main(a.username, a.question, a.thread or f"cli-{uuid.uuid4().hex[:8]}"))

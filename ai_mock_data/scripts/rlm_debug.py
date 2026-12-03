"""Run the RLM directly and print each round: generated code, review decision, findings.

    python -m scripts.rlm_debug john.analyst "What are the recurring causes ...?" [--dev 4]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from app.core.logging import configure_logging


async def main(username: str, question: str, save: str | None = None) -> None:
    from app.core.budget import Budget
    from app.core.config import get_settings
    from app.core.llm import get_llm
    from app.rlm import graph as rlm_graph
    from app.rlm.cache import FindingCache
    from app.rlm.runtime import RLMRuntime
    from app.security.users import login
    from app.tools.gateway import gateway

    s = get_settings()
    rt = RLMRuntime(login(username), gateway, get_llm(s), s, Budget.from_settings(s),
                    FindingCache(s.rlm_cache_dir, s.rlm_cache_enabled))
    logs: list[dict] = []
    original = rlm_graph.build_result

    def capture(rt_, labels, rounds_log):  # keep the rounds log for printing
        logs.extend(rounds_log)
        return original(rt_, labels, rounds_log)

    rlm_graph.build_result = capture
    result = await rlm_graph.run_rlm(question, rt)
    for entry in logs:
        print(f"\n===== round {entry['round']} =====\n{entry['code']}")
        print(f"--- error: {entry['error']}  limit: {entry['limit']}")
        print(f"--- review: {entry.get('review')}")
    print("\n===== findings (all, incl. unverified) =====")
    for f in sorted(rt.findings.values(), key=lambda f: f["doc_id"]):
        print(json.dumps({k: f.get(k) for k in ("doc_id", "flag", "description", "quote", "quote_verified",
                                                 "chunk_id", "depth")}, ensure_ascii=False))
    print("\n===== result =====")
    print(json.dumps({k: result[k] for k in ("status", "coverage", "label_counts", "unresolved", "notes",
                                             "budget", "rounds")}, indent=2))
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        Path(save).write_text(json.dumps({"user": username, "question": question, "result": result,
                                          "rounds_log": logs}, indent=2, default=str), encoding="utf-8")
        print(f"saved to {save}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("username")
    p.add_argument("question")
    p.add_argument("--dev", type=int, default=None)
    p.add_argument("--save", default=None, help="write the full result JSON here (for the eval test)")
    a = p.parse_args()
    if a.dev is not None:
        os.environ["RLM_DEV_DOCS"] = str(a.dev)
    configure_logging("WARNING")
    asyncio.run(main(a.username, a.question, a.save))

"""Offline: the AST allowlist and the restricted runner."""
import asyncio

import pytest

from app.core.budget import LimitReached
from app.rlm.checker import CodeRejected, check_code
from app.rlm.sandbox import run_checked


@pytest.mark.parametrize("code,reason", [
    ("import os", "imports"),
    ("from os import path", "imports"),
    ("x = open('secrets.txt')", "open"),
    ("x = eval('1+1')", "eval"),
    ("exec('print(1)')", "exec"),
    ("x = getattr(search, 'x')", "getattr"),
    ("x = search.__globals__", "__globals__"),
    ("x = ().__class__", "__class__"),
    ("x = [c for c in ().__class__.__mro__]", "__mro__"),
    ("while True:\n    pass", "while"),
    ("def f():\n    pass", "function"),
    ("f = lambda: 1", "lambda"),
    ("class A:\n    pass", "class"),
    ("try:\n    x = 1\nexcept Exception:\n    pass", "try"),
    ("docs = list_documents(role='admin')", "role"),
    ("docs = search('x', user='u-admin-01')", "user"),
    ("docs = list_documents(access_level='restricted')", "access_level"),
    ("args = {}\ndocs = list_documents(**args)", "unpacking"),
    ("x = undefined_name + 1", "unknown name"),
    ("x = 'a'.format(1)", ".format"),
    ("x = 10 ** 9", r"\*\* is not allowed"),
    ("x = 'a' * 10000000", "too large"),
    ("search = 1", "reassign"),
    ("", "empty"),
])
def test_rejects(code, reason):
    with pytest.raises(CodeRejected, match=reason):
        check_code(code)


def test_accepts_typical_plan():
    check_code(
        "docs = list_documents(departments=['payments'], document_types=['incident'], "
        "date_from='2025-12-01', date_to='2026-12-01')\n"
        "chunks = []\n"
        "for d in docs:\n"
        "    chunks.extend(search('outage cause', doc_id=d['doc_id'], top_k=2))\n"
        "found = ask_sub('flag = outage', chunks)\n"
        "counts = Counter(f['description'] for f in found if f['flag'])\n"
        "print(f'{len(docs)} candidates')\n"
        "final({'n': len(docs), 'top': counts.most_common(3)})\n")


async def run(code, helpers=None, **kw):
    opts = {"timeout_s": 2.0, "max_iterations": 100, "max_output_chars": 200, **kw}
    return await run_checked(check_code(code), helpers or {}, **opts)


async def test_helpers_are_awaited_and_final_recorded():
    async def search(query, doc_id=None, top_k=3):
        return [{"doc_id": doc_id or "X", "q": query}]
    result = await run("r = [search('a', doc_id=d) for d in ['A', 'B']]\nfinal(len(r))",
                       {"search": search})
    assert result.error is None and result.final == 2


async def test_iteration_cap():
    result = await run("n = 0\nfor i in range(1000):\n    n += 1")
    assert "loop iterations" in result.error


async def test_timeout():
    async def search(query, doc_id=None, top_k=3):
        await asyncio.sleep(5)
    result = await run("search('x')", {"search": search}, timeout_s=0.2)
    assert result.limit == "time"


async def test_output_cap():
    result = await run("for i in range(50):\n    print('x' * 20)")
    assert result.output_truncated and len(result.printed) <= 260


async def test_budget_limit_becomes_limit_not_crash():
    async def ask_sub(instruction, items):
        raise LimitReached("sub_calls", "25")
    result = await run("ask_sub('x', [])", {"ask_sub": ask_sub})
    assert result.limit == "sub_calls"


async def test_runtime_error_is_reported_not_raised():
    result = await run("x = {}\ny = x['missing']")
    assert result.error.startswith("KeyError")


async def test_variables_persist_between_rounds_like_a_notebook():
    env: dict = {}
    opts = {"timeout_s": 2.0, "max_iterations": 100, "max_output_chars": 200, "env": env}
    await run_checked(check_code("results = [1]\nseen = {d for d in ['a', 'b']}"), {}, **opts)
    with pytest.raises(CodeRejected):
        check_code("results.append(2)")  # unknown without the earlier round's names
    second = await run_checked(check_code("results.append(2)\nresults = results + [3]\n"
                                          "seen = seen | {'c'}\nfinal(len(results) + len(seen))",
                                          known_names=set(env)), {}, **opts)
    assert second.error is None and second.final == 6
    assert "d" not in env  # comprehension variables stay local


async def test_env_cannot_replace_helpers():
    async def search(query, doc_id=None, top_k=3):
        return ["real"]
    env = {"search": "hijacked"}
    result = await run_checked(check_code("final(search('x'))"), {"search": search},
                               timeout_s=2.0, max_iterations=10, max_output_chars=100, env=env)
    assert result.final == ["real"]


async def test_no_builtins_beyond_allowlist():
    # 'type' is forbidden by the checker; even if it slipped through, it is not in __builtins__.
    with pytest.raises(CodeRejected):
        check_code("t = type(1)")

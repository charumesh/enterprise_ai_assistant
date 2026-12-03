"""Run checked, rewritten planner code with restricted builtins.

HONEST LIMITS: this is a proof-of-concept restriction, NOT a hardened sandbox. The code runs
in-process. What protects us:
  - the AST allowlist (checker.py): no imports, no dunder access, no while/def/class/lambda,
    no getattr/eval/exec/open, no unknown names, no identity keywords;
  - empty __builtins__ plus a short list of pure functions;
  - helpers are the only way to reach data, and they go through the tool gateway with the
    user taken from the backend context (generated code never sees a user id or role);
  - caps: wall-clock timeout, loop iterations, helper calls, printed output.
Known gap: a CPU-bound expression that never yields (e.g. building a huge string with `*`)
cannot be interrupted by the asyncio timeout. Banning `while` and `**`, capping integer
constants and capping loop iterations makes this hard, not impossible. A production system
would run the code in a separate process or container with OS-level CPU and memory limits.
"""
from __future__ import annotations

import asyncio
import builtins
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

from app.core.budget import LimitReached
from app.rlm.checker import SAFE_BUILTINS, CheckedCode, transform


class IterationLimit(Exception):
    pass


@dataclass
class ExecResult:
    final: Any = None
    final_called: bool = False
    printed: str = ""
    error: str | None = None  # error message for the reviewer/planner (no stack traces)
    limit: str | None = None  # which budget limit stopped the run, if any
    output_truncated: bool = False
    iterations: int = 0
    _lines: list[str] = field(default_factory=list, repr=False)


def _make_guard(max_iterations: int, result: ExecResult) -> Callable[[Iterable[Any]], Iterator[Any]]:
    def _guard(iterable: Iterable[Any]) -> Iterator[Any]:
        for item in iterable:
            result.iterations += 1
            if result.iterations > max_iterations:
                raise IterationLimit(f"more than {max_iterations} loop iterations")
            yield item
    return _guard


def _make_print(max_chars: int, result: ExecResult) -> Callable[..., None]:
    def _print(*args: Any, **_: Any) -> None:
        if result.output_truncated:
            return
        line = " ".join(str(a) for a in args)
        used = sum(len(x) + 1 for x in result._lines)
        if used + len(line) > max_chars:
            result._lines.append(line[: max(0, max_chars - used)])
            result.output_truncated = True
        else:
            result._lines.append(line)
    return _print


def _make_final(result: ExecResult) -> Callable[[Any], None]:
    async def final(value: Any = None) -> None:  # async: the rewriter awaits every helper
        result.final, result.final_called = value, True
    return final


async def run_checked(
    checked: CheckedCode,
    helpers: dict[str, Callable[..., Any]],
    *,
    timeout_s: float,
    max_iterations: int,
    max_output_chars: int,
    env: dict[str, Any] | None = None,
) -> ExecResult:
    """Execute checked code. Never raises for problems in the generated code itself.

    `env` holds the variables of earlier rounds (notebook-style). It is read before and
    updated after the run; helpers and builtins can never be overwritten through it.
    """
    result = ExecResult()
    env = env if env is not None else {}
    safe = {name: getattr(builtins, name) for name in SAFE_BUILTINS if hasattr(builtins, name)}
    safe["print"] = _make_print(max_output_chars, result)
    reserved = {"__builtins__": safe, "Counter": Counter, "_guard": _make_guard(max_iterations, result),
                **helpers, "final": _make_final(result)}
    namespace: dict[str, Any] = {**{k: v for k, v in env.items() if k not in reserved}, **reserved}
    # The code object comes only from transform(check_code(...)): an AST that passed the
    # allowlist. This defines `_rlm_main`; nothing runs until it is awaited below.
    exec(transform(checked), namespace)  # noqa: S102 - see module docstring
    try:
        await asyncio.wait_for(namespace["_rlm_main"](), timeout=timeout_s)
    except LimitReached as exc:
        result.limit, result.error = exc.limit, str(exc)
    except TimeoutError:
        result.limit, result.error = "time", f"code ran longer than {timeout_s:.0f}s"
    except IterationLimit as exc:
        result.error = str(exc)
    except Exception as exc:  # noqa: BLE001 - errors in generated code go back to the reviewer
        result.error = f"{type(exc).__name__}: {str(exc)[:300]}"
    result.printed = "\n".join(result._lines)
    env.update({k: v for k, v in namespace.items() if k not in reserved and k != "_rlm_main"})
    return result

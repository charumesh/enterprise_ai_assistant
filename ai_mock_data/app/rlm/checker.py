"""Check and rewrite planner-generated Python before it runs.

1. `check_code` parses the code with `ast` and walks every node against an ALLOWLIST.
   Anything not listed is rejected with a short reason the planner can act on (one repair).
2. `transform` rewrites the checked tree:
   - every helper call `search(...)` becomes `await search(...)`, so the model writes plain
     synchronous code while it runs as a coroutine on the app's event loop (keeps tracing,
     the event stream and cancellation working);
   - every for-loop and comprehension iterates through `_guard(...)`, which caps iterations;
   - generator expressions become list comprehensions (no async generators);
   - the body is wrapped in `async def _rlm_main():`.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass

HELPERS = frozenset({"list_documents", "search", "ask_sub", "rlm_query", "final"})
SAFE_BUILTINS = frozenset({
    "len", "sorted", "min", "max", "sum", "range", "enumerate", "zip", "list", "dict", "set",
    "tuple", "str", "int", "float", "bool", "any", "all", "abs", "round", "print", "Counter",
})
ALLOWED_METHODS = frozenset({
    "append", "extend", "items", "keys", "values", "get", "lower", "upper", "strip", "split",
    "join", "startswith", "endswith", "most_common", "update", "add", "setdefault", "replace",
    "count", "index", "pop", "sort",
})
FORBIDDEN_NAMES = frozenset({
    "eval", "exec", "compile", "open", "getattr", "setattr", "delattr", "globals", "locals",
    "vars", "__import__", "input", "breakpoint", "help", "dir", "type", "object", "super",
    "memoryview", "bytearray", "classmethod", "staticmethod", "property",
})
IDENTITY_KEYWORD = re.compile(r"^(user|role|access|permission|clearance)", re.IGNORECASE)
MAX_CODE_CHARS = 6000
MAX_NODES = 3000
MAX_INT_CONSTANT = 100_000

_ALLOWED_NODES: tuple[type[ast.AST], ...] = (
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.For, ast.If, ast.Break, ast.Continue,
    ast.Pass, ast.Call, ast.Name, ast.Load, ast.Store, ast.Constant, ast.List, ast.Tuple, ast.Dict,
    ast.Set, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension,
    ast.BinOp, ast.BoolOp, ast.UnaryOp, ast.Compare, ast.IfExp, ast.Subscript, ast.Slice,
    ast.Attribute, ast.keyword, ast.JoinedStr, ast.FormattedValue,
    # operators
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.And, ast.Or, ast.Not,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot,
    ast.USub, ast.UAdd, ast.BitOr, ast.BitAnd,  # set union / intersection
)
# Friendlier messages for the most likely mistakes.
_NODE_REASONS: dict[type[ast.AST], str] = {
    ast.Import: "imports are not allowed", ast.ImportFrom: "imports are not allowed",
    ast.While: "while loops are not allowed; use a for loop over a list",
    ast.FunctionDef: "function definitions are not allowed", ast.AsyncFunctionDef: "functions are not allowed",
    ast.Lambda: "lambda is not allowed", ast.ClassDef: "class definitions are not allowed",
    ast.Try: "try/except is not allowed", ast.With: "with is not allowed",
    ast.Global: "global is not allowed", ast.Nonlocal: "nonlocal is not allowed",
    ast.Return: "return is not allowed; call final(result)", ast.Await: "do not write await",
    ast.Delete: "del is not allowed", ast.Starred: "* unpacking is not allowed",
}


class CodeRejected(ValueError):
    """Generated code failed the allowlist. The message is shown to the planner."""


@dataclass(frozen=True)
class CheckedCode:
    source: str
    tree: ast.Module


def _assigned_names(tree: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


def _check_node(node: ast.AST, assigned: set[str]) -> None:
    line = getattr(node, "lineno", "?")
    if not isinstance(node, _ALLOWED_NODES):
        reason = _NODE_REASONS.get(type(node), f"{type(node).__name__} is not allowed")
        raise CodeRejected(f"line {line}: {reason}")
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        raise CodeRejected(f"line {line}: ** is not allowed")
    if isinstance(node, ast.Name):
        if "__" in node.id or node.id in FORBIDDEN_NAMES:
            raise CodeRejected(f"line {line}: name '{node.id}' is not allowed")
        if isinstance(node.ctx, ast.Store) and (node.id in HELPERS or node.id in SAFE_BUILTINS):
            raise CodeRejected(f"line {line}: do not reassign '{node.id}'")
        if isinstance(node.ctx, ast.Load) and node.id not in HELPERS | SAFE_BUILTINS | assigned:
            raise CodeRejected(f"line {line}: unknown name '{node.id}'")
    if isinstance(node, ast.Attribute):
        if "__" in node.attr or node.attr not in ALLOWED_METHODS:
            raise CodeRejected(f"line {line}: attribute '.{node.attr}' is not allowed")
    if isinstance(node, ast.keyword):
        if node.arg is None:
            raise CodeRejected(f"line {line}: ** unpacking is not allowed")
        if "__" in node.arg or IDENTITY_KEYWORD.match(node.arg):
            raise CodeRejected(f"line {line}: argument '{node.arg}' is not allowed; access is automatic")
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        if abs(node.value) > MAX_INT_CONSTANT:
            raise CodeRejected(f"line {line}: number too large")
    if isinstance(node, ast.Constant) and isinstance(node.value, bytes):
        raise CodeRejected(f"line {line}: bytes literals are not allowed")


def check_code(source: str, known_names: frozenset[str] | set[str] = frozenset()) -> CheckedCode:
    """`known_names`: variables defined by earlier rounds of the same run (notebook-style state)."""
    if not source or not source.strip():
        raise CodeRejected("empty code")
    if len(source) > MAX_CODE_CHARS:
        raise CodeRejected(f"code is longer than {MAX_CODE_CHARS} characters")
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        raise CodeRejected(f"syntax error on line {exc.lineno}: {exc.msg}") from None
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_NODES:
        raise CodeRejected("code is too large")
    assigned = _assigned_names(tree) | {n for n in known_names if "__" not in n}
    for node in nodes:
        _check_node(node, assigned)
    return CheckedCode(source=source, tree=tree)


class _Rewriter(ast.NodeTransformer):
    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id in HELPERS:
            return ast.Await(value=node)
        return node

    def visit_For(self, node: ast.For) -> ast.AST:
        self.generic_visit(node)
        node.iter = ast.Call(func=ast.Name("_guard", ast.Load()), args=[node.iter], keywords=[])
        return node

    def visit_comprehension(self, node: ast.comprehension) -> ast.AST:
        self.generic_visit(node)
        node.iter = ast.Call(func=ast.Name("_guard", ast.Load()), args=[node.iter], keywords=[])
        return node

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> ast.AST:
        self.generic_visit(node)
        return ast.ListComp(elt=node.elt, generators=node.generators)


def _comprehension_targets(tree: ast.AST) -> set[str]:
    """Names bound only inside comprehensions (their own scope; must not be declared global)."""
    inner = {n.id for comp in ast.walk(tree) if isinstance(comp, ast.comprehension)
             for n in ast.walk(comp.target) if isinstance(n, ast.Name)}
    outer = {n.id for stmt in ast.walk(tree) if isinstance(stmt, (ast.Assign, ast.AugAssign, ast.For))
             for tgt in ([stmt.target] if not isinstance(stmt, ast.Assign) else stmt.targets)
             for n in ast.walk(tgt) if isinstance(n, ast.Name)}
    return inner - outer


def transform(checked: CheckedCode):
    """Return a code object that defines `async def _rlm_main()` from the checked tree."""
    import copy

    body = _Rewriter().visit(copy.deepcopy(checked.tree)).body or [ast.Pass()]
    # Our own wrapper (added after the check): top-level variables of the code are declared global
    # so they live in the run's namespace and survive into the next round, like a notebook.
    top_level = sorted({n.id for stmt in checked.tree.body for n in ast.walk(stmt)
                        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
                       - _comprehension_targets(checked.tree))
    if top_level:
        body = [ast.Global(names=top_level), *body]
    fn = ast.AsyncFunctionDef(name="_rlm_main", args=ast.arguments(posonlyargs=[], args=[],
                              kwonlyargs=[], kw_defaults=[], defaults=[]),
                              body=body, decorator_list=[], returns=None, type_params=[])
    module = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    return compile(module, "<rlm-generated>", "exec")

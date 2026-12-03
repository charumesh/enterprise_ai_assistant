"""RLM runtime: the helper functions generated code can call, and what they remember.

One RLMRuntime exists per RLM (sub-)run. It holds the backend user, gateway and LLM: generated
code never receives these, it only gets the bound helper functions from `helpers()`.
Recursive runs get a child runtime with depth+1, a narrower document scope and the SAME budget.
"""
from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from langsmith import traceable

from app.core.budget import Budget, LimitReached
from app.core.config import Settings
from app.core.events import agent_state, emit
from app.core.llm import LLMClient, LLMError
from app.rlm.cache import FindingCache, cache_key
from app.rlm.prompts import SUB_SCHEMA, SUB_SYSTEM
from app.security.access import User
from app.tools.gateway import ToolGateway


class HelperError(Exception):
    """A helper refused or failed. Raised inside generated code; shown to the reviewer."""


def _norm(text: str) -> str:
    text = text.replace("‑", "-").replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip().lower()


def quote_in_text(quote: str, text: str) -> bool:
    """Is the quote really in the chunk? Whitespace, case and curly quotes are ignored.

    A quote shortened with "..." passes only if every fragment is verbatim and in order.
    Stitching separate lines together without an ellipsis fails, as it should.
    """
    norm_text = _norm(text)
    parts = [_norm(p).strip(" .\"'") for p in re.split(r"\.\.\.|…", quote)]
    parts = [p for p in parts if p]
    if not parts or sum(len(p) for p in parts) < 15:  # a word or two is not evidence
        return False
    pos = 0
    for part in parts:
        found = norm_text.find(part, pos)
        if found < 0:
            return False
        pos = found + len(part)
    return True


@dataclass
class RLMRuntime:
    user: User
    gateway: ToolGateway
    llm: LLMClient
    settings: Settings
    budget: Budget
    cache: FindingCache
    depth: int = 0
    doc_scope: frozenset[str] | None = None  # recursive runs: only these documents
    question: str = ""  # set by run_rlm; the sub-agent judges `flag` against it
    # what this run has seen and found
    candidates: list[str] = field(default_factory=list)  # doc_ids from list_documents, in order
    excluded_by_dev_mode: list[str] = field(default_factory=list)
    chunks: dict[str, dict[str, Any]] = field(default_factory=dict)  # chunk_id -> chunk (gateway output)
    findings: dict[str, dict[str, Any]] = field(default_factory=dict)  # doc_id -> latest finding
    errors: list[str] = field(default_factory=list)
    env: dict[str, Any] = field(default_factory=dict)  # variables kept between rounds (notebook state)

    # ---------- helpers exposed to generated code ----------
    def helpers(self) -> dict[str, Callable[..., Awaitable[Any]]]:
        return {"list_documents": self.list_documents, "search": self.search,
                "ask_sub": self.ask_sub, "rlm_query": self.rlm_query}

    async def _gateway(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        self.budget.count_helper_call()
        result = await self.gateway.call(tool, args, self.user)
        if not result.ok:
            # Failure is never "nothing found": the generated code sees an error.
            raise HelperError(f"{tool} failed: {result.error}")
        return result.data or {}

    @traceable(run_type="tool", name="rlm.list_documents")
    async def list_documents(self, departments: list[str] | None = None,
                             document_types: list[str] | None = None,
                             date_from: str | None = None, date_to: str | None = None) -> list[dict]:
        args = {k: v for k, v in {"departments": departments, "document_types": document_types,
                                  "date_from": date_from, "date_to": date_to}.items() if v is not None}
        docs = (await self._gateway("list_documents", args)).get("items", [])
        if self.doc_scope is not None:
            docs = [d for d in docs if d["doc_id"] in self.doc_scope]
        limit = self.settings.rlm_dev_docs
        if limit and self.depth == 0 and len(docs) > limit:
            self.excluded_by_dev_mode = [d["doc_id"] for d in docs[limit:]]
            docs = docs[:limit]
        for d in docs:
            if d["doc_id"] not in self.candidates:
                self.candidates.append(d["doc_id"])
        return [{k: d[k] for k in ("doc_id", "title", "department", "document_type", "created_date")}
                for d in docs]

    @traceable(run_type="retriever", name="rlm.search")
    async def search(self, query: str, doc_id: str | None = None, top_k: int = 3) -> list[dict]:
        if self.doc_scope is not None and doc_id is not None and doc_id not in self.doc_scope:
            raise HelperError(f"{doc_id} is outside this sub-question's documents")
        args: dict[str, Any] = {"query": str(query)[:500], "top_k": max(1, min(int(top_k), 5)),
                                "snippet_chars": self.settings.rlm_chunk_chars}
        if doc_id is not None:
            args["doc_id"] = doc_id
        items = (await self._gateway("hybrid_search", args)).get("items", [])
        if self.doc_scope is not None:
            items = [i for i in items if i["doc_id"] in self.doc_scope]
        out = []
        for i in items:
            chunk = {"chunk_id": i["chunk_id"], "doc_id": i["doc_id"], "title": i["title"],
                     "section": i["section"], "text": i["snippet"]}
            self.chunks[i["chunk_id"]] = chunk
            out.append(chunk)
        return out

    @traceable(run_type="chain", name="rlm.ask_sub")
    async def ask_sub(self, instruction: str, items: list[dict]) -> list[dict]:
        """One sub-agent call over a small batch. Cached per document; quotes verified in code."""
        instruction = str(instruction).strip()[:1500]
        if not instruction:
            raise HelperError("ask_sub needs an instruction")
        by_doc = self._group_known_chunks(items)
        if len(by_doc) > self.settings.rlm_docs_per_sub:
            raise HelperError(f"ask_sub takes at most {self.settings.rlm_docs_per_sub} documents per call")
        model = self.settings.sub_llm_model
        prompt_key = f"{self.question}\n{instruction}"  # everything the sub-agent is told
        keys = {d: cache_key(model, prompt_key, d, [(c["chunk_id"], c["text"]) for c in cs])
                for d, cs in by_doc.items()}
        results = {d: hit for d in by_doc if (hit := self.cache.get(keys[d])) is not None}
        todo = {d: cs for d, cs in by_doc.items() if d not in results}
        emit("sub_agent_started", depth=self.depth, docs=sorted(by_doc), cached=len(results))
        agent_state("sub_agent", "working", f"Reading {', '.join(sorted(by_doc))}"
                    + (f" ({len(results)} cached)" if results else ""), self.depth)
        if todo:
            fresh = await self._call_sub(instruction, todo, model)
            for d, finding in fresh.items():
                self.cache.set(keys[d], finding)
            results.update(fresh)
        findings = [self._verify(d, results[d], by_doc[d]) for d in by_doc if d in results]
        emit("sub_agent_finished", depth=self.depth, docs=len(findings), cached=len(by_doc) - len(todo),
             unverified=sum(not f["quote_verified"] for f in findings))
        agent_state("sub_agent", "done", f"{len(findings)} findings, "
                    f"{sum(not f['quote_verified'] for f in findings)} unverified quotes", self.depth)
        return findings

    def _group_known_chunks(self, items: list[dict]) -> dict[str, list[dict]]:
        """Only chunks that came back from the gateway count; text is taken from our copy."""
        by_doc: dict[str, list[dict]] = {}
        for item in items if isinstance(items, list) else []:
            chunk = self.chunks.get(item.get("chunk_id")) if isinstance(item, dict) else None
            if chunk and chunk not in by_doc.get(chunk["doc_id"], []):
                by_doc.setdefault(chunk["doc_id"], []).append(chunk)
        if not by_doc:
            raise HelperError("ask_sub needs items returned by search()")
        return by_doc

    async def _call_sub(self, instruction: str, todo: dict[str, list[dict]], model: str) -> dict[str, dict]:
        self.budget.count_sub_call()
        docs = "\n".join(
            f'<doc doc_id="{d}">\n' + "\n".join(
                f'<chunk chunk_id="{c["chunk_id"]}" section="{c["section"]}">\n{c["text"]}\n</chunk>'
                for c in cs) + "\n</doc>" for d, cs in todo.items())
        messages = [{"role": "system", "content": SUB_SYSTEM},
                    {"role": "user", "content": f"User question: {self.question}\nTask: {instruction}\n\n{docs}"}]
        try:
            raw = await self.llm.complete_json(messages, SUB_SCHEMA, "rlm_sub", max_tokens=1500,
                                               model=model, budget=self.budget, reasoning_effort="low")
        except LLMError as exc:
            raise HelperError(f"sub-agent failed: {exc}") from exc
        out: dict[str, dict] = {}
        for f in raw.get("findings", []) if isinstance(raw, dict) else []:
            if isinstance(f, dict) and f.get("doc_id") in todo and f["doc_id"] not in out:
                out[f["doc_id"]] = {k: f.get(k) for k in ("doc_id", "chunk_id", "quote", "flag", "description")}
        return out

    def _verify(self, doc_id: str, finding: dict, given: list[dict]) -> dict:
        """Keep the finding only as evidence if its quote is really in the cited chunk."""
        chunk = next((c for c in given if c["chunk_id"] == finding.get("chunk_id")), None)
        if chunk is None:  # model cited a chunk it was not given: try the doc's other chunks
            chunk = next((c for c in given if quote_in_text(str(finding.get("quote", "")), c["text"])), None)
        verified = bool(chunk) and quote_in_text(str(finding.get("quote", "")), chunk["text"])
        result = {**finding, "doc_id": doc_id, "chunk_id": chunk["chunk_id"] if chunk else finding.get("chunk_id"),
                  "section": chunk["section"] if chunk else None, "title": given[0]["title"],
                  "quote_verified": verified, "depth": self.depth}
        prev = self.findings.get(doc_id)
        if prev is None or verified or not prev["quote_verified"]:
            self.findings[doc_id] = result  # a verified finding is never replaced by an unverified one
        return result

    async def rlm_query(self, sub_question: str, doc_ids: list[str]) -> dict:
        """Recursive sub-run on a few documents: depth+1, same or fewer documents, shared budget."""
        from app.rlm.graph import run_rlm  # local import: graph imports this module

        if self.depth + 1 > self.budget.max_depth:
            raise HelperError(f"maximum recursion depth {self.budget.max_depth} reached")
        visible = {d["doc_id"] for d in (await self._gateway("list_documents", {})).get("items", [])}
        scope = frozenset(str(d) for d in doc_ids if isinstance(d, str)) & visible
        if self.doc_scope is not None:
            scope &= self.doc_scope
        if not scope:
            raise HelperError("rlm_query needs doc_ids this user can see")
        child = RLMRuntime(user=self.user, gateway=self.gateway, llm=self.llm, settings=self.settings,
                           budget=self.budget, cache=self.cache, depth=self.depth + 1, doc_scope=scope)
        child.chunks = self.chunks  # chunks already fetched can be reused by the child
        result = await run_rlm(str(sub_question)[:500], child)
        for doc_id, f in child.findings.items():
            if f["quote_verified"] or doc_id not in self.findings:
                self.findings[doc_id] = f
        return {"status": result["status"], "unresolved": result["unresolved"],
                "findings": [{k: f[k] for k in ("doc_id", "flag", "description", "quote_verified")}
                             for f in child.findings.values()]}

    # ---------- summaries for the reviewer (no document text) ----------
    def unresolved(self) -> list[str]:
        return [d for d in self.candidates if not self.findings.get(d, {}).get("quote_verified")]

    def summary(self) -> dict[str, Any]:
        verified = [f for f in self.findings.values() if f["quote_verified"]]
        return {
            "candidates": len(self.candidates),
            "analysed_with_verified_quote": len(verified),
            "flag_true": sum(bool(f.get("flag")) for f in verified),
            "unverified_quotes": [d for d, f in self.findings.items() if not f["quote_verified"]],
            "unresolved_doc_ids": self.unresolved()[:30],
            "errors": self.errors[-5:],
            "variables_from_earlier_rounds": sorted(self.env)[:40],  # names only, never values
            "budget": self.budget.snapshot(),
        }


def compact(obj: Any, limit: int = 600) -> str:
    text = json.dumps(obj, default=str)
    return text if len(text) <= limit else text[:limit] + "...(truncated)"


__all__ = ["RLMRuntime", "HelperError", "LimitReached", "quote_in_text", "compact"]

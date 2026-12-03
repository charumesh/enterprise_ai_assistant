"""Compare saved RLM runs with the answer key. Reads EVAL_DIR (tests only) and the saved runs:

    python -m scripts.rlm_debug john.analyst "<question>" --save storage/research_runs/Analyst.json
    python -m scripts.rlm_debug ada.admin    "<question>" --save storage/research_runs/Administrator.json

Hard checks: candidate set, no forbidden documents, every quote verbatim in the indexed chunk.
Reported (not asserted): outage identification and cause counts, so misses stay visible.
"""
import json
from collections import Counter
from pathlib import Path

import pytest

from app.core.config import PROJECT_ROOT
from app.rlm.runtime import quote_in_text

pytestmark = pytest.mark.eval
RUNS = PROJECT_ROOT / "storage" / "research_runs"
# Test-side mapping from the answer key's labels to the app's generic taxonomy.
KEY_TO_LABEL = {"tls_certificate": "certificate_expiry", "db_connection_pool_exhaustion": "resource_exhaustion",
                "third_party_provider": "third_party_dependency", "config_deployment": "config_change",
                "undetermined": "undetermined"}


def saved(role: str) -> dict:
    path = RUNS / f"{role}.json"
    if not path.exists():
        pytest.skip(f"no saved run at {path}")
    return json.loads(path.read_text(encoding="utf-8"))["result"]


@pytest.mark.parametrize("role", ["Analyst", "Administrator"])
def test_rlm_run_against_answer_key(role, load_eval, corpus, docs_by_level):
    key = load_eval("answer_key.json")["results_by_role"][role]
    result = saved(role)
    chunk_text = {c.chunk_id: c.text for c in corpus[1]}
    per_doc = {d["doc_id"]: d for d in result["per_document"]}

    # hard checks
    assert set(result["candidate_ids"]) == set(key["candidate_ids"]), "candidate set differs"
    if role == "Analyst":
        assert not set(per_doc) & docs_by_level["restricted"]
    bad_quotes = [d for d in per_doc.values()
                  if not quote_in_text(d["evidence"]["quote"] or "", chunk_text.get(d["evidence"]["chunk_id"], ""))]
    assert not bad_quotes, f"quotes not found in the indexed chunk: {[d['doc_id'] for d in bad_quotes]}"
    assert result["coverage"].startswith(f"analysed {result['analysed']} of {len(key['candidate_ids'])}")

    # reported
    got_outages = {d for d, f in per_doc.items() if f["flag"]}
    want_outages = set(key["outage_ids"])
    want_counts = {KEY_TO_LABEL.get(k, k): v for k, v in key["cause_counts"].items()}
    got_counts = dict(Counter(per_doc[d]["cause_label"] for d in got_outages))
    wrong_label = {d: (per_doc[d]["cause_label"], KEY_TO_LABEL.get(c))
                   for c, ids in key["cause_ids"].items() for d in ids
                   if d in per_doc and per_doc[d]["cause_label"] != KEY_TO_LABEL.get(c)}
    print(f"\n[{role}] {result['coverage']} | status {result['status']}")
    print(f"  outages: found {len(got_outages)}, expected {len(want_outages)}, "
          f"missed {sorted(want_outages - got_outages)}, extra {sorted(got_outages - want_outages)}")
    print(f"  cause counts: got {got_counts}\n                expected {want_counts}")
    print(f"  wrong labels (doc: got, expected): {wrong_label}")
    print(f"  unresolved: {result['unresolved']} | budget {result['budget']}")

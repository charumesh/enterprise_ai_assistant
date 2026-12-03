# Retrieval design (step 2)

## Index
One Pinecone **document index** (API `2026-07`, SDK v10), AWS us-east-1 (Starter plan).
One searched field, `text`, declared with:
- `embed`: Pinecone-hosted `llama-text-embed-v2` (1024-d, cosine) for semantic search;
- `full_text_search`: Pinecone's native **BM25** (English, stemming) for keyword search.

Every other key on a record is metadata and is filterable without being declared:
`doc_id, title, section, chunk_index, department, document_type, access_level,
created_date` (ISO string for display) and `created_date_num` (int `YYYYMMDD`, because Pinecone
range operators `$gte/$lte` work on numbers only).

## Hybrid search
Pinecone ranks one scoring type per request, so `hybrid_search` runs a dense and a BM25 query
concurrently with the same filter and fuses them with **weighted Reciprocal Rank Fusion**:

    score = w_dense / (k + rank_dense) + w_bm25 / (k + rank_bm25)

Ranks, not raw scores, because cosine (0..1) and BM25 (unbounded) are on different scales.
`RRF_K`, `RRF_DENSE_WEIGHT`, `RRF_BM25_WEIGHT` and `SEARCH_CANDIDATE_K` are in `.env`.
Each hit carries `dense_rank` and `bm25_rank`, so you can see why it ranked where it did.
If one leg fails the result is `partial`; if both fail a `VectorStoreError` is raised
(never an empty list).

## Access control
`allowed_access_levels(user)` is derived from the role in the backend and always becomes an
`access_level $in [...]` clause. Caller filters are intersected with it, so they can only narrow.
Unknown role means an empty set: no Pinecone call is made. Results are re-checked after the
search (defence in depth). The SQLite catalog uses the same filter builder.

## Chunking and ingestion
Split on `##` headings; text before the first heading becomes "Overview". A section is attached
to the previous chunk when either is small (< 60 words) and the result stays within
`CHUNK_MAX_WORDS` (300); the chunk's section label lists all merged names ("Steps / Rollback").
Sections over 300 words are packed by paragraph with a 40-word overlap. Chunk text is prefixed
with `title | section` to give the embedding context. Ids are `<doc_id>#<group>-<part>`: stable
across runs. Result: 241 chunks, about 150 words on average.

Why merge: with one chunk per heading (609 chunks, avg 58 words), one-line sections such as
"Review: Owner: ..." matched queries almost only on the title prefix and pushed the runbook's
actual "Steps" section out of the top results. Found in the step 3 end-to-end test.

`python -m scripts.ingest` upserts every chunk, then deletes ids in the namespace that are not in
the new set, then syncs the catalog. Re-running produces no duplicates and no stale chunks.

## Namespace trade-off
One namespace (`zentara-docs`) holds the whole corpus, and access is enforced with a metadata
filter.
- **Chosen: one namespace + filter.** Simple, one query per leg, and cross-department search
  works. Risk: a filter bug could leak, which is why the filter is built in one place, tested,
  and results are re-checked.
- **Alternative: one namespace per access level.** This is physical isolation, and a viewer
  query never touches restricted data. But a query must then fan out to several namespaces and
  merge the results, and BM25 statistics are split across namespaces. Worth it for
  multi-tenant or regulated data; overkill for this POC.

## Catalog
SQLite (`storage/catalog.db`), one row per document. Counting and listing questions use the
catalog, because vector search is top-k and approximate.

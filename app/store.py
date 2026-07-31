"""Persist chunks and retrieve them for answering questions about SEC 10-K filings."""

import chromadb

from rank_bm25 import BM25Okapi
from functools import lru_cache

from app.config import CHROMA_PATH
from app.schemas import Chunk

from langfuse import observe

COLLECTION_NAME = "sec_10k"
RRF_K = 60

client = chromadb.PersistentClient(path=str(CHROMA_PATH))
collection = client.get_or_create_collection(COLLECTION_NAME)


def warm_up() -> None:
    """Build the BM25 index ahead of the first query."""
    _load_index()


def add_documents(chunks: list[Chunk]) -> None:
    """Embed chunks and store them, overwriting any with matching ids.

    Uses upsert rather than add so the function is safe to re-run: chunk ids
    are derived from ticker, item, and index, so re-ingesting a filing
    replaces its chunks instead of raising on duplicates.
    """
    if not chunks:
        return

    documents: list[str] = []
    ids: list[str] = []
    metadatas: list[dict] = []

    for chunk in chunks:
        documents.append(chunk.text)
        ids.append(chunk.id)
        metadatas.append(
            {
                "ticker": chunk.ticker,
                "item": chunk.item,
                "title": chunk.title,
                "chunk_index": chunk.chunk_index,
                "is_table": chunk.is_table,
            }
        )

    collection.upsert(documents=documents, ids=ids, metadatas=metadatas)
    
    
def _tokenize(text: str) -> list[str]:
    """Tokenize a string for BM25 indexing and searching.

    The BM25 implementation used here is simple and naive, so we must
    pre-tokenize the text to avoid it splitting on punctuation and
    whitespace in ways that don't match our expectations.
    """
    return text.lower().split()


@lru_cache(maxsize=1)
def _load_index() -> tuple[BM25Okapi, list[str]]:
    """Build the BM25 index from everything currently in Chroma.

    BM25 has no persistence — the index lives in memory and must be rebuilt
    each run. Chroma is the single source of truth, so the corpus is read back
    out of it rather than re-derived from the source filings.

    Cached because tokenizing and indexing the full corpus is far too slow to
    repeat per query.
    """
    data = collection.get()
    ids = data["ids"]
    texts = data["documents"]

    index = BM25Okapi([_tokenize(text) for text in texts])
    return index, ids


@observe()
def bm25_search(query: str, n: int = 20) -> list[str]:
    """Return the ids of the n highest-scoring chunks for a keyword query.

    Scores are returned by BM25 as an array parallel to the corpus, so index i
    in the scores refers to the chunk at index i in the id list.
    """
    index, ids = _load_index()
    scores = index.get_scores(_tokenize(query))

    ranked = sorted(zip(ids, scores), key=lambda pair: pair[1], reverse=True)
    return [chunk_id for chunk_id, _ in ranked[:n]]


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> list[str]:
    """Merge several ranked id lists into one, using rank position only.

    The retrievers score on incompatible scales — Chroma returns distances
    where lower is better, BM25 returns unbounded relevance where higher is
    better — so the scores cannot be combined directly. RRF discards them and
    scores each id as the sum of 1/(k + rank) across the lists it appears in,
    which rewards chunks that both retrievers ranked well over one that a
    single retriever ranked first.
    """
    scores: dict[str, float] = {}

    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)

    return sorted(scores, key=scores.get, reverse=True)

@observe()
def semantic_search(query: str, n: int = 20) -> list[str]:
    """Return the ids of the n nearest chunks by embedding similarity."""
    return collection.query(query_texts=[query], n_results=n)["ids"][0]

@observe()
def search(query: str, n: int = 5, pool: int = 20) -> list[dict]:
    """Retrieve the n most relevant chunks using hybrid search.

    Runs semantic and keyword retrieval independently, fuses the two rankings
    with RRF, then returns the top results with their text and metadata.

    Each retriever contributes a pool larger than n so fusion has room to
    reward agreement between them — with pool equal to n, a chunk found by
    only one retriever crowds out one found by both.
    """
    semantic_ids = semantic_search(query, n=pool)
    keyword_ids = bm25_search(query, n=pool)

    fused_ids = reciprocal_rank_fusion([semantic_ids, keyword_ids])[:n]
    if not fused_ids:
        return []

    records = collection.get(ids=fused_ids)

    # collection.get() does not preserve the requested order, so results are
    # keyed by id and re-emitted in fused ranking order.
    by_id = {
        chunk_id: {"id": chunk_id, "text": text, "metadata": metadata}
        for chunk_id, text, metadata in zip(
            records["ids"], records["documents"], records["metadatas"]
        )
    }
    return [by_id[chunk_id] for chunk_id in fused_ids]
    
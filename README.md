# SEC Filing Analyst

A retrieval-augmented question answering system over real SEC 10-K filings. Ask a question in plain English, get an answer grounded in the actual filing text with citations to the company and section it came from.

**Measured accuracy: 90% on a 20-question held-out evaluation set.**

<!-- TODO: live demo link once deployed -->
<!-- TODO: screenshot of a Langfuse trace showing the retrieval/generation breakdown -->

## What it does

```
"What were Apple's total net sales in fiscal 2025?"
→ "$416,161 million (AAPL, Item 8)"

"What is Tesla's revenue?"
→ "The excerpts provided do not contain information about Tesla..."
```

It answers from the filings it has indexed, and declines when it doesn't have the data rather than answering from the model's training knowledge.

## Pipeline

```
EDGAR API → HTML → sections → chunks → Chroma + BM25 → RRF fusion → LLM → cited answer
```

1. **Ingest** — resolve tickers to CIKs, fetch the most recent 10-K for each company from SEC EDGAR, cache locally.
2. **Extract** — parse inline XBRL HTML into 23 Item sections per filing, converting tables to a row-wise text form that preserves their structure.
3. **Chunk** — split prose to ~1,000 characters with overlap; keep tables whole; prepend the section header and, for tables, the preceding caption.
4. **Index** — embed into Chroma; build a BM25 keyword index over the same chunks.
5. **Retrieve** — run both retrievers, fuse the rankings with Reciprocal Rank Fusion.
6. **Answer** — pass the top chunks to an LLM constrained to answer only from what it was given, citing ticker and item.

## Evaluation

A 20-question held-out set spanning exact financial figures, risk-factor prose, governance, and questions that *should* be declined. Retrieval relevance is labelled automatically by substring containment — a chunk is relevant if it contains the expected figure — which avoids hand-annotating 1,300 chunks.

| Category | n | Answer accuracy | Retrieval hit rate |
|---|---|---|---|
| Financial | 10 | 90% | 90% |
| Risk factors | 5 | 80% | 60% |
| Governance | 1 | 100% | 100% |
| Should decline | 4 | 100% | — |
| **Overall** | **20** | **90%** | — |

## Engineering decisions worth calling out

### Evaluation found a real retrieval failure, and fixing it moved the number

The first evaluation run scored 70% on financial questions. Every failure was the same shape: a numeric lookup where the model said the excerpts didn't contain the figure.

The cause was a chunking decision. Tables became their own chunks for retrieval precision, but a table chunk contained only bare numbers and a section header:

```
AAPL - Item 7: Management's Discussion and Analysis
2025 | Change | 2024 | Change | 2023
Americas | 178,353 | 7 | 167,045 | 3 | 162,560
```

Nothing in that text matches a query like "Americas segment net sales in fiscal 2025" — the words "net sales" live in the caption, which was a separate chunk. The same gap meant the units ("dollars in millions") were also missing, so a retrieved table alone could be reported off by a factor of a million.

Prepending the preceding prose part to each table chunk took financial accuracy from **70% to 90%** and the hit rate from **70% to 90%**.

### Hybrid retrieval, justified by measurement rather than assumption

Semantic and keyword search fail in opposite directions, which is why fusing them helps:

| Query | Vector search | BM25 |
|---|---|---|
| `416,161` (an exact figure in the corpus) | no relevant results, distances flat at ~1.75 | correct table at rank 1 |
| paraphrased conceptual question | finds it | no shared tokens, finds nothing |

Embeddings can't represent exact identifiers — tokenization fragments them into subwords carrying no distinguishing signal. BM25 can't bridge vocabulary — if the word isn't present, the score is zero. Neither weakness overlaps.

The two retrievers score on incompatible scales (Chroma returns distances where lower is better, BM25 returns unbounded relevance where higher is better), so the rankings are merged with **Reciprocal Rank Fusion**, which discards the scores and uses rank position only.

### Real filings use inconsistent markup

10-Ks contain no semantic HTML — no `<h1>`, no `<p>`, no `<b>`. Just divs and spans with inline CSS. Section headings are identifiable only by bold styling plus text matching `Item N.`

A selector written against Apple's filing found 23 sections. Run against Microsoft's, it found **zero** — silently, with no error. Apple's filing agent emits `font-weight:700`; Microsoft's emits `font-weight:bold`. Both are valid CSS for the same thing.

Checking all five filings caught it before it reached the index. Handling both spellings brought every filing to 23 sections.

### Table linearization

Financial tables use layout cells heavily — separate cells for the currency symbol, the figure, the percent sign, plus spacers. Feeding one to `pandas.read_html` produced a 30-column frame with integer column names, duplicated values, and `nan` throughout, because a grid parser treats every layout cell as a real column.

Walking rows directly and dropping empty cells produced usable output:

```
2025 | Change | 2024 | Change | 2023
Americas | 178,353 | 7 | 167,045 | 3 | 162,560
Total net sales | 416,161 | 6 | 391,035 | 2 | 383,285
```

### Observability

Instrumented with Langfuse. Tracing showed the BM25 index was being built lazily on the first query, adding **0.27s** to whichever request arrived first; moving construction to startup removed it from the request path. It also showed that after warmup, retrieval takes ~0.01s while the LLM call takes 1-2s — so latency work belongs in prompt size and model choice, not retrieval.

## Known limitations

- **Risk-factor questions are weakest** at 80% answer accuracy and 60% retrieval hit rate. Prose questions depend on phrasing more than numeric lookups do; adding "related to geographic concentration" to a working query shifted retrieval away from the correct chunk.
- **Page footers are not filtered.** Apple's filing contains 58 instances of `Apple Inc. | 2025 Form 10-K | N`. A frequency-based filter was tested and rejected — the footers each carry a distinct page number so they aren't duplicates, and the genuinely frequent short strings turned out to be legitimate content like `(In millions)` and section headings. Filtering by shape would need per-filer patterns.
- **Decline detection in the evaluation is keyword-based** and therefore approximate. Before calibration it reported 50% when the true value was 100%, because the model wrote "do not include" where the marker list expected "not included."
- **Executive compensation is not answerable** from 10-Ks — it is incorporated by reference to the proxy statement. Those questions are correctly treated as decline cases.
- **Units can be missing.** The caption prepend usually carries them, but a table whose units are stated further away in the document may still be retrieved without them. The prompt instructs the model to flag unclear units rather than assume.

## Tech Stack

| Layer | Choice |
|---|---|
| Data source | SEC EDGAR API |
| HTML parsing | BeautifulSoup |
| Vector store & embeddings | Chroma (`all-MiniLM-L6-v2`) |
| Keyword retrieval | `rank-bm25` (BM25Okapi) |
| Chunking | `langchain-text-splitters` |
| Agent orchestration | OpenAI Agents SDK via LiteLLM |
| Model | Anthropic Claude Haiku 4.5 |
| Schemas | Pydantic |
| Observability | Langfuse |

## Running it locally

```bash
git clone <your-repo-url>
cd sec-filing-analyst

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# fill in EMAIL, ANTHROPIC_API_KEY, and the three LANGFUSE_ values
```

`EMAIL` is required — SEC EDGAR rejects requests without a User-Agent header identifying the caller.

Then ingest and query:

```python
from app.edgar import download_company_tickers, load_ticker_map, download_latest_10k
from app.extract import extract_sections
from app.chunking import chunk_sections
from app.store import add_documents, warm_up
from app.qa import answer

download_company_tickers()
tickers = load_ticker_map()

for ticker in ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL"]:
    path = download_latest_10k(ticker, tickers[ticker])
    sections = extract_sections(path.read_text(), ticker)
    add_documents(chunk_sections(sections))

warm_up()
print(answer("What were Apple's total net sales in fiscal 2025?"))
```

Run the evaluation:

```python
from app.evaluate import run_evaluation

results = run_evaluation()
print(f"{sum(r['correct'] for r in results) / len(results):.0%}")
```

## What I'd improve with more time

- **Reranking.** A cross-encoder over the fused candidates would likely fix the risk-question ordering problem — the correct chunk is often retrieved but ranked below noise.
- **Weighted fusion.** RRF currently treats both retrievers equally. On exact-figure queries, semantic search contributes pure noise that still receives full rank-weight, pushing correct results down. Weighting by retriever confidence, or dropping results above a distance threshold before fusing, should help.
- **A judge-based faithfulness score.** Answer correctness is currently substring matching, which misses correct answers phrased differently — one case reported "$215.9 billion" where the expected string was "215,938". An LLM judge would evaluate meaning rather than characters.
- **More filings.** Five companies is enough to have found two markup conventions; fifty would find more, and would make the BM25 index construction cost worth optimizing properly.
- **An API layer.** Currently importable Python only, with no HTTP interface.
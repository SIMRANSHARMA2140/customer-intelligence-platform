## Current Scale

- **1,000,000** Amazon Electronics reviews ingested
- **885,236** reviews retained after preprocessing and validation
- **885,236 × 384-dimensional** MiniLM embeddings generated
- Embedding throughput: **660.9 reviews/second**
- Embedding generation time: **22.3 minutes**
- **12 customer issue categories**
- **469,023** reviews analyzed for trends across 2018–2022
- FAISS index containing **885,236 vectors**
- FAISS index build time: **0.24 seconds**

## Current Capabilities

- Large-scale customer-review ingestion and preprocessing
- Transformer-based sentiment analysis using RoBERTa
- MiniLM semantic embeddings
- UMAP + HDBSCAN unsupervised topic discovery
- 12-category customer issue classification
- Monthly customer complaint trend detection
- FAISS semantic vector search
- Evidence-grounded RAG question answering
- Review-level source citations
- Evidence-backed product recommendation generation
- LangGraph intent and workflow orchestration
- Lightweight session-level conversational context
- Browser-based Customer Intelligence Assistant
- FastAPI service layer

## Retrieval Evaluation

Semantic retrieval was evaluated against a manually labeled benchmark of **20 queries and 200 query-document relevance judgments**.

- Corpus size: **885,236 reviews**
- Embedding model: `all-MiniLM-L6-v2`
- Embedding dimensions: **384**
- Vector index: FAISS `IndexFlatIP`
- Precision@5: **0.950**
- Precision@10: **0.910**
- MRR: **1.000**
- Mean search latency: **14.76 ms**
- P50 search latency: **13.77 ms**
- P95 search latency: **17.10 ms**

Recall@K is not reported because exhaustive corpus-level relevance judgments are not available.

## RAG Pipeline

The platform uses retrieval-augmented generation to answer customer-intelligence questions using evidence retrieved from the review corpus.

Pipeline:

`Question → MiniLM → FAISS → Top-K Reviews → Context → GPT-5.4-mini → Grounded Answer + Review Citations`

Generated answers are instructed to use only supplied customer-review evidence, avoid unsupported claims, distinguish recurring patterns from isolated reports, and cite supporting Review IDs.

### RAG Evaluation

RAG quality was evaluated across **10 customer-intelligence questions** using retrieved review evidence and LLM-assisted judging, followed by manual inspection of selected outputs.

- Average faithfulness: **0.927**
- Average answer relevance: **0.918**
- Average citation correctness: **0.950**
- Average generation latency: **1.52 seconds**

Known limitations include occasional overgeneralization from isolated reviews and reduced answer relevance for some broad price/value queries.

## AI Customer Intelligence Assistant

The platform includes a browser-based conversational assistant served through **FastAPI** and orchestrated with **LangGraph**.

LangGraph dynamically routes user requests between:

- **RAG** — customer-feedback and issue questions
- **Trend Analysis** — changes in complaint patterns over time
- **Recommendation Generation** — evidence-backed suggested actions
- **Combined Workflows** — customer evidence, trend signals, and recommendations

Topic-aware routing maps customer questions to issue categories such as Battery & Charging, Connectivity, Performance, Overheating, and Display Quality.

The assistant also maintains lightweight session-level topic context, enabling conversational follow-ups such as:

- `"Are those complaints increasing?"`
- `"What should we do about them?"`

without requiring the user to repeat the previously discussed issue.

## Recommendation Generator

The recommendation pipeline combines **quantitative complaint trends** with **semantically retrieved negative customer reviews** to produce evidence-backed product and customer-experience actions.

Pipeline:

`Customer Question → LangGraph → Issue Detection → Trend Data + FAISS Evidence → GPT-5.4-mini → Recommended Actions`

Recommendations:

- Separate measured trend statistics from qualitative customer evidence
- Identify recurring complaint patterns
- Avoid presenting unverified root causes as facts
- Suggest investigation, testing, prioritization, or customer-experience actions
- Cite supporting Review IDs

For example, a question such as:

`What should we do about battery complaints?`

is routed to the **Battery & Charging** issue, combines the corresponding complaint trend with retrieved battery-related customer evidence, and generates issue-specific recommended actions.

## Current Architecture

`Browser → FastAPI → LangGraph → {RAG | Trend Analysis | Recommendation Generator} → Customer Intelligence Response`

The same FAISS index, review metadata, and MiniLM model are loaded once at application startup and shared across the application workflows.

## Current Limitations

- Conversation memory currently preserves the most recently discussed issue category rather than complete conversation history.
- Recommendation quality depends on the relevance of retrieved review evidence.
- Product-level aggregation and ranking are not yet implemented.
- FAISS currently uses exact `IndexFlatIP` search; approximate nearest-neighbor indexing may become useful at substantially larger corpus sizes.
- The application currently runs locally and has not yet been deployed publicly.

## Model Context Protocol (MCP)

The platform exposes core customer-intelligence capabilities through an MCP
server, allowing compatible AI clients to discover and invoke the system
through standardized tools.

Available MCP tools:

- `search_customer_feedback` — semantic customer-review search using MiniLM and FAISS
- `analyze_customer_trends` — complaint trend analysis by customer issue
- `generate_product_recommendation` — evidence-backed recommended actions using trend data, retrieved reviews, and LLM reasoning

All three tools were validated through an MCP client with end-to-end tool
discovery and execution.

MCP serves as the platform's external interoperability layer, while LangGraph
orchestrates workflows internally within the browser-based Customer
Intelligence Assistant.

## Docker

The Customer Intelligence Assistant is containerized using Docker with a
separate production dependency set.

Large runtime artifacts are kept outside the container image:

- FAISS vector index
- Review metadata
- Trend analytics data

For local execution, these artifacts are mounted into the container as a
read-only volume while environment variables are injected separately.

```bash
docker build -t customer-intelligence-platform .

docker run --rm \
  --env-file .env \
  -p 8000:8000 \
  -v "$(pwd)/data/processed:/app/data/processed:ro" \
  customer-intelligence-platform
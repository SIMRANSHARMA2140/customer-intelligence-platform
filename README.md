# AI Customer Intelligence Platform

An end-to-end customer intelligence platform that transforms large-scale, unstructured customer reviews into searchable evidence, complaint trends, grounded answers, and actionable product recommendations.

The platform combines semantic retrieval, retrieval-augmented generation (RAG), trend analytics, LangGraph orchestration, recommendation generation, MCP interoperability, FastAPI, Docker, and automated CI.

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
- Evidence-backed recommendation generation
- LangGraph intent, topic, and workflow orchestration
- Lightweight session-level conversational context
- Browser-based Customer Intelligence Assistant
- FastAPI service layer
- MCP tool interface
- Docker containerization
- GitHub Actions continuous integration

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

Topic-aware routing maps customer questions to issue categories such as Battery & Charging, Connectivity, Performance, Overheating, Audio Quality, Display Quality, Compatibility, Setup & Installation, Durability & Build Quality, Delivery & Packaging, Price & Value, and Customer Service.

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

For example:

`What should we do about battery complaints?`

is routed to the **Battery & Charging** issue, combines the corresponding complaint trend with retrieved battery-related customer evidence, and generates issue-specific recommended actions.

## System Architecture

```text
                         Browser Interface
                                |
                             FastAPI
                                |
                            LangGraph
                    Intent + Topic Routing
                                |
              +-----------------+-----------------+
              |                 |                 |
              v                 v                 v
             RAG          Trend Analysis    Recommendation
              |                 |                 |
              v                 |           Trend Statistics
           MiniLM               |                 +
              |                 |          Retrieved Evidence
              v                 |                 |
            FAISS               |                 v
              |                 |            GPT Generation
              v                 |                 |
        885K Reviews            +-----------------+
              |                                   |
              +-----------------+-----------------+
                                |
                         Grounded Response
                                |
                         Review Citations


External AI interoperability:

                           MCP Server
                +-------------+-------------+
                |             |             |
                v             v             v
          Review Search   Trend Analysis   Recommendation
```

The FAISS index, review metadata, and MiniLM model are loaded once at application startup and shared across application workflows.

## Model Context Protocol (MCP)

The platform exposes core customer-intelligence capabilities through an MCP server, allowing compatible AI clients to discover and invoke the system through standardized tools.

Available MCP tools:

- `search_customer_feedback` — semantic customer-review search using MiniLM and FAISS
- `analyze_customer_trends` — complaint trend analysis by customer issue
- `generate_product_recommendation` — evidence-backed recommended actions using trend data, retrieved reviews, and LLM reasoning

All three tools were validated through an MCP client with end-to-end tool discovery and execution.

MCP serves as the platform's external interoperability layer, while LangGraph orchestrates workflows internally within the browser-based Customer Intelligence Assistant.

## Engineering

- **FastAPI** provides the application and API layer.
- **LangGraph** routes conversational requests between RAG, trend analysis, recommendation generation, and combined workflows.
- Lightweight session-level topic memory enables contextual follow-up questions.
- **MCP** exposes semantic review search, trend analysis, and recommendation generation as standardized tools for compatible external AI clients.
- **Docker** provides a reproducible production runtime.
- Large FAISS and metadata artifacts remain outside the Docker image and are mounted at runtime.
- **GitHub Actions** automatically validates Python source code and verifies that the production Docker image builds successfully on pushes and pull requests targeting `main`.

## Docker

The Customer Intelligence Assistant is containerized using Docker with a separate production dependency set.

Large runtime artifacts are kept outside the container image:

- FAISS vector index
- Review metadata
- Trend analytics data

For local execution, these artifacts are mounted into the container as a read-only volume while environment variables are injected separately.

Build the production image:

```bash
docker build -t customer-intelligence-platform .
```

Run the container:

```bash
docker run --rm \
  --env-file .env \
  -p 8000:8000 \
  -v "$(pwd)/data/processed:/app/data/processed:ro" \
  customer-intelligence-platform
```

The complete browser application, LangGraph workflows, FAISS retrieval, conversational context, and recommendation generation were validated end-to-end inside the Docker container.

## Continuous Integration

GitHub Actions provides automated continuous integration for the project.

For pushes and pull requests targeting `main`, the CI workflow:

1. Creates a clean Linux environment.
2. Configures Python 3.11.
3. Installs production dependencies.
4. Validates Python source compilation.
5. Builds the production Docker image.

The CI workflow does not require the OpenAI API key or large runtime review artifacts, preventing unnecessary API usage and keeping secrets outside the build process.

## Running the Application

### Local Development

Create and activate a Python virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file using `.env.example` as the template:

```text
OPENAI_API_KEY=your_openai_api_key_here
```

The application also requires generated runtime artifacts under `data/processed/`, including:

```text
data/processed/
├── reviews_faiss.index
├── review_metadata_1m.parquet
└── latest_topic_trends.parquet
```

Start the application:

```bash
python -m uvicorn src.api.app:app --reload
```

Then open:

```text
http://127.0.0.1:8000
```

### Production-Style Docker Execution

Build:

```bash
docker build -t customer-intelligence-platform .
```

Run:

```bash
docker run --rm \
  --env-file .env \
  -p 8000:8000 \
  -v "$(pwd)/data/processed:/app/data/processed:ro" \
  customer-intelligence-platform
```

Then open:

```text
http://127.0.0.1:8000
```

## Limitations and Future Work

- The current FAISS `IndexFlatIP` index provides exact inner-product search but requires approximately **1.3 GB** for 885,236 384-dimensional vectors. Quantized or approximate indexes could reduce deployment storage and memory requirements, subject to retrieval-quality evaluation.
- Conversation memory currently preserves the most recently discussed customer issue category rather than complete persistent conversation history.
- Product-level ranking and aggregation are not currently implemented; the platform primarily analyzes customer issues across the review corpus.
- Recommendation quality depends on the relevance and representativeness of retrieved customer-review evidence.
- The browser application has been validated locally and end-to-end inside a Docker container. Public cloud deployment is intentionally deferred because of the runtime resource requirements of the full 885K-review corpus.
- Future work includes persistent conversational memory, product-level analytics, compressed or approximate FAISS indexes, cloud deployment, and more advanced agentic workflows.
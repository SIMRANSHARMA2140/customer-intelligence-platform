## Current Scale

- 1,000,000 Amazon Electronics reviews ingested
- 885,236 reviews retained after preprocessing
- 384-dimensional MiniLM embeddings generated for 885,236 reviews
- Embedding throughput: 660.9 reviews/second
- Embedding generation time: 22.3 minutes
- 12 customer issue categories
- 469,023 reviews analyzed for trends across 2018–2022
- FAISS index containing 885,236 vectors
- FAISS index build time: 0.24 seconds

## Current Capabilities

- Large-scale review ingestion and preprocessing
- RoBERTa sentiment classification and evaluation
- MiniLM semantic embeddings
- Semantic search
- UMAP + HDBSCAN unsupervised topic discovery
- 12-category customer issue classification
- Monthly customer issue trend detection
- FAISS vector indexing
- FAISS-backed retrieval-augmented generation (RAG)
- Evidence-grounded customer intelligence Q&A
- Review-level evidence citations
- RAG quality evaluation

## Retrieval Evaluation

Semantic retrieval was evaluated against a manually labeled benchmark
of 20 queries and 200 query-document relevance judgments.

- Corpus size: 885,236 reviews
- Embedding model: `all-MiniLM-L6-v2`
- Embedding dimensions: 384
- Vector index: FAISS `IndexFlatIP`
- Precision@5: 0.950
- Precision@10: 0.910
- MRR: 1.000
- Mean search latency: 14.76 ms
- P50 search latency: 13.77 ms
- P95 search latency: 17.10 ms

Recall@K is not reported because exhaustive corpus-level relevance
judgments are not available.


## RAG Pipeline

The platform uses retrieval-augmented generation to answer customer
intelligence questions using evidence retrieved from the review corpus.

Pipeline:

`Question → MiniLM → FAISS → Top-K Reviews → Context → GPT-5.4-mini → Grounded Answer`

Generated answers cite supporting review IDs and are instructed to avoid
unsupported claims and distinguish recurring patterns from isolated reports.

### RAG Evaluation

RAG quality was evaluated across 10 customer-intelligence questions using
retrieved customer evidence and LLM-assisted judging.

- Average faithfulness: 0.927
- Average answer relevance: 0.918
- Average citation correctness: 0.950
- Average generation latency: 1.52 seconds

Known limitations include occasional overgeneralization from isolated reviews
and reduced answer relevance for some broad price/value queries.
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

## Retrieval Evaluation

Semantic retrieval was evaluated against a manually labeled benchmark
of 10 queries and 100 query-document relevance judgments.

- Corpus size: 885,236 reviews
- Embedding model: `all-MiniLM-L6-v2`
- Embedding dimensions: 384
- Vector index: FAISS `IndexFlatIP`
- Precision@5: 0.980
- Precision@10: 0.920
- MRR: 1.000
- Mean search latency: 14.76 ms
- P50 search latency: 13.77 ms
- P95 search latency: 17.10 ms

Recall@K was not reported because exhaustive corpus-level relevance
judgments were not available.
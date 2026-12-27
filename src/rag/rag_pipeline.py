import os

import faiss
import pandas as pd

from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer


INDEX_PATH = "data/processed/reviews_faiss.index"

METADATA_PATH = (
    "data/processed/review_metadata_1m.parquet"
)

EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

LLM_MODEL = "gpt-5.4-mini"

TOP_K = 5


load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError(
        "OPENAI_API_KEY not found."
    )

client = OpenAI(
    api_key=api_key
)

def load_retrieval_system():

    print("Loading FAISS index...")

    index = faiss.read_index(
        INDEX_PATH
    )

    print(
        f"Loaded {index.ntotal:,} vectors."
    )

    print("Loading metadata...")

    metadata = pd.read_parquet(
        METADATA_PATH
    )

    if index.ntotal != len(metadata):
        raise ValueError(
            "FAISS index and metadata "
            "counts do not match."
        )

    print("Loading embedding model...")

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    return (
        index,
        metadata,
        embedding_model,
    )

def retrieve_reviews(
    question,
    index,
    metadata,
    embedding_model,
    top_k=TOP_K,
):

    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype("float32")

    scores, indices = index.search(
        query_embedding,
        top_k,
    )

    results = (
        metadata
        .iloc[indices[0]]
        .copy()
    )

    results["similarity_score"] = (
        scores[0]
    )

    return results

def build_context(results):

    context_blocks = []

    for _, row in results.iterrows():

        block = (
            f"Review ID: {row['review_id']}\n"
            f"Rating: {row['rating']}\n"
            f"Title: {row['title']}\n"
            f"Review: {row['text']}"
        )

        context_blocks.append(block)

    return "\n\n---\n\n".join(
        context_blocks
    )

def generate_answer(
    question,
    context,
):

    instructions = """
You are a customer intelligence analyst.

Answer the user's question using ONLY the
customer reviews provided as evidence.

Rules:
1. Do not introduce facts that are not
   supported by the supplied reviews.
2. Call something a recurring pattern only if
   at least two supplied reviews independently
   support that claim.

3. If a claim is supported by only one review,
   describe it as an isolated report using
   wording such as "one reviewer reported" or
   "one review mentioned."
4. Cite supporting evidence using Review IDs.
5. If the supplied reviews do not provide
   enough evidence, explicitly say so.
6. Keep the answer concise and useful to a
   product or customer-experience team.
7. Every substantive claim must be traceable
   to one or more cited Review IDs.

8. Ignore retrieved reviews that are not
   relevant to the user's question.
"""

    prompt = f"""
QUESTION:

{question}


CUSTOMER REVIEW EVIDENCE:

{context}
"""

    response = client.responses.create(
        model=LLM_MODEL,
        instructions=instructions,
        input=prompt,
    )
    print("\nLLM USAGE")
    print("=" * 40)

    print(
    f"Input tokens: "
    f"{response.usage.input_tokens}"
    )

    print(
    f"Output tokens: "
    f"{response.usage.output_tokens}"
)

    print(
    f"Total tokens: "
    f"{response.usage.total_tokens}"
)

    return response.output_text

def ask(
    question,
    index,
    metadata,
    embedding_model,
    top_k=TOP_K,
):
    results = retrieve_reviews(
        question,
        index,
        metadata,
        embedding_model,
        top_k=top_k,
    )

    context = build_context(results)

    answer = generate_answer(
        question,
        context,
    )

    return answer, results

def main():

    index, metadata, embedding_model = (
        load_retrieval_system()
    )

    question = (
        "What problems are customers "
        "experiencing with devices "
        "overheating while charging?"
    )

    print(
        f"\nQuestion:\n{question}"
    )

    answer, evidence = ask(
        question,
        index,
        metadata,
        embedding_model,
    )

    print("\n" + "=" * 80)
    print("RAG ANSWER")
    print("=" * 80)

    print(answer)

    print("\n" + "=" * 80)
    print("RETRIEVED EVIDENCE")
    print("=" * 80)

    for _, row in evidence.iterrows():

        print(
            f"\n{row['review_id']} | "
            f"Similarity: "
            f"{row['similarity_score']:.3f}"
        )

        print(
            f"{row['text'][:300]}"
        )


if __name__ == "__main__":
    main()


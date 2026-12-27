import json
import time

import pandas as pd

from src.rag.rag_pipeline import (
    client,
    LLM_MODEL,
    load_retrieval_system,
    ask,
    build_context,
)


QUESTIONS_PATH = "evaluation/rag_questions.json"

OUTPUT_PATH = "evaluation/rag_evaluation_results.csv"

def load_questions():
    with open(
        QUESTIONS_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        questions = json.load(file)

    print(
        f"Loaded {len(questions)} "
        f"RAG evaluation questions."
    )

    return questions

def evaluate_answer(
    question,
    answer,
    evidence,
):
    context = build_context(evidence)

    instructions = """
You are evaluating a retrieval-augmented
generation system.

Evaluate the generated answer using ONLY
the supplied customer-review evidence.

Score these three dimensions from 0.0 to 1.0:

faithfulness:
Are the factual claims in the answer
supported by the supplied reviews?

answer_relevance:
Does the answer directly and usefully
answer the user's question?

citation_correctness:
Do the cited Review IDs actually support
the claims associated with them?

Be strict.

Return ONLY valid JSON in this exact format:

{
  "faithfulness": 0.0,
  "answer_relevance": 0.0,
  "citation_correctness": 0.0,
  "reason": "short explanation"
}
"""

    prompt = f"""
QUESTION:

{question}


GENERATED ANSWER:

{answer}


RETRIEVED EVIDENCE:

{context}
"""

    response = client.responses.create(
        model=LLM_MODEL,
        instructions=instructions,
        input=prompt,
    )

    result = json.loads(
        response.output_text
    )

    return result, response.usage

def run_evaluation(
    questions,
    index,
    metadata,
    embedding_model,
):
    rows = []

    for position, item in enumerate(
        questions,
        start=1,
    ):
        question_id = item["question_id"]
        question = item["question"]

        print(
            f"\n[{position}/{len(questions)}] "
            f"{question_id}"
        )

        print(question)

        start = time.perf_counter()

        answer, evidence = ask(
            question,
            index,
            metadata,
            embedding_model,
            top_k=5,
        )

        generation_latency = (
            time.perf_counter() - start
        )

        evaluation, judge_usage = (
            evaluate_answer(
                question,
                answer,
                evidence,
            )
        )

        evidence_ids = ",".join(
            evidence["review_id"]
            .astype(str)
            .tolist()
        )

        rows.append(
            {
                "question_id": question_id,
                "question": question,
                "answer": answer,
                "evidence_ids": evidence_ids,
                "faithfulness":
                    evaluation["faithfulness"],
                "answer_relevance":
                    evaluation["answer_relevance"],
                "citation_correctness":
                    evaluation[
                        "citation_correctness"
                    ],
                "judge_reason":
                    evaluation["reason"],
                "generation_latency_seconds":
                    generation_latency,
                "judge_input_tokens":
                    judge_usage.input_tokens,
                "judge_output_tokens":
                    judge_usage.output_tokens,
            }
        )

        print(
            "Faithfulness:",
            evaluation["faithfulness"],
        )

        print(
            "Answer relevance:",
            evaluation["answer_relevance"],
        )

        print(
            "Citation correctness:",
            evaluation[
                "citation_correctness"
            ],
        )

    return pd.DataFrame(rows)

def display_summary(results):

    print("\n" + "=" * 70)
    print("RAG EVALUATION SUMMARY")
    print("=" * 70)

    print(
        f"Questions evaluated: "
        f"{len(results)}"
    )

    print(
        f"Average faithfulness: "
        f"{results['faithfulness'].mean():.3f}"
    )

    print(
        f"Average answer relevance: "
        f"{results['answer_relevance'].mean():.3f}"
    )

    print(
        f"Average citation correctness: "
        f"{results['citation_correctness'].mean():.3f}"
    )

    print(
        f"Average generation latency: "
        f"{results['generation_latency_seconds'].mean():.2f} sec"
    )

    print(
        f"Total judge input tokens: "
        f"{results['judge_input_tokens'].sum():,}"
    )

    print(
        f"Total judge output tokens: "
        f"{results['judge_output_tokens'].sum():,}"
    )

def save_results(results):

    results.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print(
        f"\nSaved RAG evaluation to:"
        f"\n{OUTPUT_PATH}"
    )

def main():

    questions = load_questions()

    (
        index,
        metadata,
        embedding_model,
    ) = load_retrieval_system()

    results = run_evaluation(
        questions,
        index,
        metadata,
        embedding_model,
    )

    display_summary(
        results
    )

    save_results(
        results
    )


if __name__ == "__main__":
    main()

    
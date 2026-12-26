import numpy as np 
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

model = SentenceTransformer(MODEL_NAME)

sentences = [
    "The battery dies quickly.",
    "The charge only lasts two hours.",
    "The battery life is excellent.",
    "The package arrived three days late.",
    "Customer service was terrible.",
]

embeddings = model.encode(
    sentences,
    normalize_embeddings=True,
)

print("Embedding matrix shape:")
print(embeddings.shape)

print("\nFirst sentence:")
print(sentences[0])

print("\nFirst 10 dimensions of its embedding:")
print(embeddings[0][:10])
similarity = np.dot(
    embeddings[0],
    embeddings[1],
)

print("\nSimilarity:")
print(similarity)

similarity_matrix = np.dot(
    embeddings,
    embeddings.T,
)

print("\nSimilarity Matrix:\n")

print(np.round(similarity_matrix, 3))

print("\nPairwise similarities:\n")

for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        score = similarity_matrix[i][j]

        print(
            f"{score:.3f} | "
            f"{sentences[i]}  <->  {sentences[j]}"
        )

query = "Problems with poor battery life"

query_embedding = model.encode(
    query,
    normalize_embeddings=True,
)

scores = np.dot(
    embeddings,
    query_embedding,
)

ranking = np.argsort(scores)[::-1]

print("\nSemantic Search Results:\n")

for index in ranking:
    print(
        f"{scores[index]:.3f} | "
        f"{sentences[index]}"
    )
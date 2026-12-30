
import numpy as np

# Sample document vectors
documents = {
    "D1": np.array([3, 4]),
    "D2": np.array([4, 3]),
    "D3": np.array([1, 2]),
    "D4": np.array([-2, -1])
}

# User query vector
query = np.array([3, 4])

# 1. Calculate cosine similarity
def cosine_similarity(A, B):

    dot_product = np.dot(A, B)

    magnitude_A = np.linalg.norm(A)
    magnitude_B = np.linalg.norm(B)

    denominator = magnitude_A * magnitude_B

    if denominator == 0:
        return 0.0

    return dot_product / denominator

# 2. Calculate Euclidean distance
def euclidean_distance(A, B):

    return np.linalg.norm(A - B)

# 3. Rank documents
def rank_documents(query, documents, top_k=3):

    results = []

    for doc_name, doc_vector in documents.items():

        score = cosine_similarity(query, doc_vector)

        distance = euclidean_distance(query, doc_vector)

        results.append({
            "document": doc_name,
            "similarity": score,
            "distance": distance
        })

    # Sort by highest cosine similarity
    results.sort(
        key=lambda x: x["similarity"],
        reverse=True
    )

    return results[:top_k]

# 4. Display results
ranked_results = rank_documents(
    query,
    documents,
    top_k=3
)

print("Query vector:", query)
print("\nTop 3 Retrieved Documents:\n")

for rank, result in enumerate(ranked_results, 1):

    print(f"Rank: {rank}")
    print("Document:", result["document"])
    print("Cosine Similarity:",
          round(result["similarity"], 4))
    print("Euclidean Distance:",
          round(result["distance"], 4))
    print("-" * 30)
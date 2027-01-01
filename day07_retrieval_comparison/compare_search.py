
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

documents = [
    "Machine learning allows computers to learn from data.",
    "Deep learning uses neural networks with multiple layers.",
    "Natural language processing helps computers understand human language.",
    "Computer vision enables machines to interpret images.",
    "Reinforcement learning trains agents using rewards and penalties."
]

query = "How can computers learn patterns from information?"

# -------------------------------
# 1. TF-IDF SEARCH
# -------------------------------

vectorizer = TfidfVectorizer()

tfidf_matrix = vectorizer.fit_transform(documents)
query_tfidf = vectorizer.transform([query])

tfidf_scores = cosine_similarity(
    query_tfidf,
    tfidf_matrix
)[0]

tfidf_ranking = np.argsort(tfidf_scores)[::-1]

print("\n========== TF-IDF RESULTS ==========")

for index in tfidf_ranking:
    print(
        f"Score: {tfidf_scores[index]:.4f} | "
        f"{documents[index]}"
    )


# -------------------------------
# 2. SEMANTIC SEARCH
# -------------------------------

model = SentenceTransformer("all-MiniLM-L6-v2")

document_embeddings = model.encode(documents)
query_embedding = model.encode([query])

semantic_scores = cosine_similarity(
    query_embedding,
    document_embeddings
)[0]

semantic_ranking = np.argsort(semantic_scores)[::-1]

print("\n========== SEMANTIC SEARCH RESULTS ==========")

for index in semantic_ranking:
    print(
        f"Score: {semantic_scores[index]:.4f} | "
        f"{documents[index]}"
    )

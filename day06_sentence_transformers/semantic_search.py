
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load model
model = SentenceTransformer("all-MiniLM-L6-v2")

documents = [
    "Machine learning allows computers to learn from data.",
    "Deep learning uses neural networks with multiple layers.",
    "Natural language processing helps computers understand human language.",
    "Computer vision enables machines to interpret images.",
    "Reinforcement learning trains agents using rewards and penalties."
]

# Generate document embeddings
document_embeddings = model.encode(documents)

# User query
query = "How can computers learn patterns from information?"

# Generate query embedding
query_embedding = model.encode([query])

# Calculate similarity
scores = cosine_similarity(
    query_embedding,
    document_embeddings
)[0]

# Rank documents
ranked_results = sorted(
    enumerate(scores),
    key=lambda item: item[1],
    reverse=True
)

print("Search Query:", query)
print("\nSearch Results:")

for index, score in ranked_results:
    print("\nDocument:", documents[index])
    print("Similarity:", round(float(score), 4))
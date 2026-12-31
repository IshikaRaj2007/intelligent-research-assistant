
from sentence_transformers import SentenceTransformer

# Load a pretrained sentence embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "I love learning artificial intelligence.",
    "I enjoy studying AI.",
    "The weather is very cold today."
]

# Convert sentences into numerical vectors
embeddings = model.encode(sentences)

print("Number of sentences:", len(sentences))
print("Embedding shape:", embeddings.shape)

for sentence, embedding in zip(sentences, embeddings):
    print("\nSentence:", sentence)
    print("First 5 vector values:", embedding[:5])

from sklearn.metrics.pairwise import cosine_similarity

similarity_matrix = cosine_similarity(embeddings)

print("\nSimilarity Matrix:")
print(similarity_matrix)

print("\nSentence 1 vs Sentence 2:")
print(round(similarity_matrix[0][1], 4))

print("\nSentence 1 vs Sentence 3:")
print(round(similarity_matrix[0][2], 4))


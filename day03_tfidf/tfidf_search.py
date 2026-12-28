
import re
import math
import numpy as np

# 1. Research document collection
documents = [
    "Machine learning enables computers to learn from data.",
    "Deep learning uses neural networks for image recognition.",
    "Machine learning and deep learning are branches of artificial intelligence.",
    "Neural networks are widely used in computer vision."
]


# 2. Text preprocessing
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text.split()


tokenized_docs = [preprocess(doc) for doc in documents]


# 3. Create vocabulary
vocabulary = sorted(set(
    word
    for doc in tokenized_docs
    for word in doc
))

print("Vocabulary:", vocabulary)


# 4. Calculate document frequency
N = len(tokenized_docs)

df = {}

for word in vocabulary:
    df[word] = sum(
        1 for doc in tokenized_docs
        if word in doc
    )


# 5. Calculate IDF
idf = {}

for word in vocabulary:
    idf[word] = math.log(
        (N + 1) / (df[word] + 1)
    ) + 1


# 6. Calculate TF-IDF vectors
def create_tfidf_vector(tokens):
    total_words = len(tokens)
    vector = []

    for word in vocabulary:
        tf = tokens.count(word) / total_words
        score = tf * idf[word]
        vector.append(score)

    return np.array(vector)


document_vectors = np.array([
    create_tfidf_vector(doc)
    for doc in tokenized_docs
])


# 7. Search function
def search(query):
    query_tokens = preprocess(query)

    query_vector = create_tfidf_vector(query_tokens)

    results = []

    for i, doc_vector in enumerate(document_vectors):

        dot_product = np.dot(query_vector, doc_vector)

        denominator = (
            np.linalg.norm(query_vector)
            * np.linalg.norm(doc_vector)
        )

        if denominator == 0:
            similarity = 0
        else:
            similarity = dot_product / denominator

        results.append((i, similarity))

    results.sort(key=lambda x: x[1], reverse=True)

    print("\nSearch query:", query)
    print("\nRanked results:")

    for rank, (index, score) in enumerate(results, 1):
        print(f"{rank}. Document {index + 1}: {score:.4f}")
        print(documents[index])


# 8. Test the search engine
search("machine learning")


import numpy as np
import re

# Small training corpus
sentences = [
    "cat drinks milk",
    "dog drinks milk",
    "cat eats food",
    "dog eats food",
    "cat likes food",
    "dog likes food",
    "puppy drinks milk",
    "puppy eats food",
    "puppy likes food"
]

# 1. Tokenize sentences
tokenized = []

for sentence in sentences:
    sentence = sentence.lower()
    sentence = re.sub(r'[^a-z\s]', '', sentence)
    tokenized.append(sentence.split())

# 2. Create vocabulary
vocabulary = sorted(set(
    word for sentence in tokenized
    for word in sentence
))

print("Vocabulary:", vocabulary)

# 3. Initialize co-occurrence matrix
word_to_index = {
    word: i for i, word in enumerate(vocabulary)
}

co_matrix = np.zeros(
    (len(vocabulary), len(vocabulary)),
    dtype=int
)

# 4. Count neighboring words
window_size = 2

for sentence in tokenized:
    for i, word in enumerate(sentence):

        start = max(0, i - window_size)
        end = min(len(sentence), i + window_size + 1)

        for j in range(start, end):
            if i != j:
                context_word = sentence[j]

                row = word_to_index[word]
                col = word_to_index[context_word]

                co_matrix[row, col] += 1

# 5. Display co-occurrence matrix
print("\nCo-occurrence Matrix:")
print("Vocabulary order:", vocabulary)
print(co_matrix)

# 6. Display word representations
print("\nWord Representations:")

for word, index in word_to_index.items():
    print(word, ":", co_matrix[index])

# 7. Compare two word representations
def cosine_similarity(a, b):

    denominator = (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

    if denominator == 0:
        return 0.0

    return np.dot(a, b) / denominator


word1 = "cat"
word2 = "dog"

similarity = cosine_similarity(
    co_matrix[word_to_index[word1]],
    co_matrix[word_to_index[word2]]
)

print(f"\nSimilarity between {word1} and {word2}:")
print(round(similarity, 4))

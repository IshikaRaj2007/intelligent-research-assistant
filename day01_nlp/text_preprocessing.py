
import re

# Sample research documents
documents = [
    "Machine Learning enables computers to learn from data.",
    "Deep Learning uses neural networks.",
    "Natural Language Processing helps computers understand text.",
    "Convolutional Neural Networks are useful in image processing."
    "Artificial Intelligence is transforming healthcare.",
    "Computer Vision enables machines to interpret images."
]

def preprocess_text(text):
    # Convert text to lowercase
    text = text.lower()

    # Remove punctuation and special characters
    text = re.sub(r'[^a-z0-9\s]', '', text)

    # Split text into individual words
    tokens = text.split()

    return tokens


# Process every document
for i, document in enumerate(documents):
    processed = preprocess_text(document)

    print(f"Document {i + 1}:")
    print(processed)
    print()

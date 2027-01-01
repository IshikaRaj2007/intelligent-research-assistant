
# Day 8: Understanding RAG Architecture

def rag_pipeline():
    print("RAG PIPELINE")

    steps = [
        "1. Load research documents",
        "2. Extract text from documents",
        "3. Split text into chunks",
        "4. Generate chunk embeddings",
        "5. Store embeddings in vector database",
        "6. Convert user query into embedding",
        "7. Retrieve relevant document chunks",
        "8. Build prompt using retrieved context",
        "9. Generate answer using LLM"
    ]

    for step in steps:
        print(step)

if __name__ == "__main__":
    rag_pipeline()

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from day09_pdf_extraction.pdf_loader import extract_pdf_text

PDF_PATH = "day09_pdf_extraction/documents/sample.pdf"

def split_text(text, chunk_size=500, chunk_overlap=100):

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    chunks = []

    step = chunk_size - chunk_overlap

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += step

    return chunks

def create_document_chunks(pages):

    all_chunks = []

    for page in pages:

        page_text = page["text"]

        chunks = split_text(page_text)

        for chunk_index, chunk_text in enumerate(chunks):

            chunk_data = {
                "chunk_id": len(all_chunks) + 1,
                "text": chunk_text,
                "metadata": {
                    "source": "sample.pdf",
                    "page": page["page_number"],
                    "chunk_on_page": chunk_index + 1
                }
            }

            all_chunks.append(chunk_data)

    return all_chunks

if __name__ == "__main__":

    pages = extract_pdf_text(PDF_PATH)

    document_chunks = create_document_chunks(pages)

    print("\nCHUNKING COMPLETED")
    print("Total chunks:", len(document_chunks))

    for chunk in document_chunks[:5]:

        print("\n-------------------------")
        print("Chunk ID:", chunk["chunk_id"])
        print("Metadata:", chunk["metadata"])
        print("Text:", chunk["text"][:200])

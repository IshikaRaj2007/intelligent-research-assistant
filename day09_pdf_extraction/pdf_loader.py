
from pypdf import PdfReader

# Path of the PDF file
PDF_PATH = "day09_pdf_extraction/documents/sample.pdf"


def extract_pdf_text(pdf_path):

    reader = PdfReader(pdf_path)

    print("Total pages:", len(reader.pages))

    extracted_pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text()

        if text:
            text = text.strip()
        else:
            text = ""

        page_data = {
            "page_number": page_number,
            "text": text
        }

        extracted_pages.append(page_data)

        print(f"Extracted page {page_number}")

    return extracted_pages


if __name__ == "__main__":

    pages = extract_pdf_text(PDF_PATH)

    print("\nPDF EXTRACTION COMPLETED")

    for page in pages:
        print(f"\n--- Page {page['page_number']} ---")
        print(page["text"][:500])
        print(
    f"Page {page['page_number']} "
    f"has {len(page['text'])} characters"
)

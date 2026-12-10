from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader

def load_pdf(pdf_path : str):
     """
    Load a PDF and return its pages as LangChain Document objects.
    """
     
        
     path = Path(pdf_path)

     if not path.is_absolute():
             # Go from loaders/ to the project root
             path = Path(__file__).resolve().parent.parent / path

     if not path.is_file():
          raise FileNotFoundError(f"PDF file not found: {path}")

     print("DEBUG - Full path:", path)
     print("DEBUG - File name:", path.name)
     print("DEBUG - Extension:", repr(path.suffix))
     if path.suffix.lower() != ".pdf":
          raise ValueError("Please provide a PDF file.")
     loader =PyPDFLoader(str(path))
     documents = loader.load()

     if not documents:
          raise ValueError("The PDF contains no pages to process.")

     # Remove pages that contain no readable text.
     documents =[document for document in documents
                    if document.page_content.strip()]

     if not documents:
          raise ValueError("# Remove pages that contain no readable text.")

     return documents

if __name__ == "__main__":
    PDF_PATH = "sample.pdf"

    try:
        pages = load_pdf(PDF_PATH)

        print(f"Total pages loaded: {len(pages)}")

        for index, page in enumerate(pages, start=1):
            print(f"\n--- Page {index} ---")
            print("Metadata:", page.metadata)
            print("Content preview:")
            print(page.page_content[:300])

    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}")
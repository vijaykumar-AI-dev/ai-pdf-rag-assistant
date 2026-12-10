import argparse
import shutil

from dotenv import load_dotenv
from pathlib import Path
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from loaders.pdf_loader import load_pdf
from text_splitter import split_document

load_dotenv()


#croma database configuaration
DB_PATH = Path("chroma_db")
COLLECTION_NAME = "pdf_rag_collection"


def create_vectore_store(rebuild=False):
    #check weather is database already exist or not

    if DB_PATH.exists():


        if not rebuild:
            print("Database Already Exist")
            print("Use rebuild=True to create it again.")
            return
        # Delete the old database when rebuilding
        shutil.rmtree(DB_PATH)
        print("Older database deleted.")

    #load pdf documents
    documents=load_pdf("sample.pdf")
    print("PDF pages loaded:", len(documents))

    #split the documents into chunks
    chunks = split_document(documents)
    print("Total chunks created: ", len(chunks))

    #create embedding model 

    embedding_model=OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    # Step 5: Store chunks and embeddings in ChromaDB

    vector_store = Chroma.from_documents(
        documents = chunks,
        embedding = embedding_model,
        collection_name = COLLECTION_NAME,
        persist_directory = str(DB_PATH),
    )

    # Step 6: Display the result
    total_vectors = vector_store._collection.count()

    print("\nVector database created successfully!")
    print("Total vectors stored:", total_vectors)
    print("Database location:", DB_PATH.resolve())


if __name__ == "__main__":
    print("Program started")
    create_vectore_store()
        







from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

load_dotenv()

# ChromaDB configuration
DB_PATH = "./chroma_db"
COLLECTION_NAME = "pdf_rag_collection"

def query_vector_store():

    print("connecting Chroma DB")

    #Step1: Creating the Embedding Model
    embedding_model=OpenAIEmbeddings(

        model="text-embedding-3-small"
    )

    #step 2: load the existing vectore database 

    vector_store =Chroma(

        collection_name=COLLECTION_NAME,
        persist_directory=DB_PATH,
        embedding_function=embedding_model,

    )
    print("Connected to ChromaDB!")

    print("Stored vectors:", vector_store._collection.count())

    # Step 3: Get the user's question
    query = input("\nEnter your question: ")

     # Step 4: Search for the top 3 matching chunks
    results = vector_store.similarity_search_with_score(
        query,
        k=3,
    )

    # Step 5: Display the results
    print("\nTop matching chunks:\n")

    print(results)

    for rank,(document,distence) in enumerate(results,start=1):

        print(f"Rank {rank}")
        print(f" Distance {distence:.4f}")
        print(f" Metadata {document.metadata}")
        print(f" Text {document.page_content}")
        print("==" * 60)

if __name__ == "__main__":
    query_vector_store()
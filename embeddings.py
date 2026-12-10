import math
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from loaders.pdf_loader import load_pdf
from text_splitter import split_document



# Step 1: Load environment variables from .env
load_dotenv()

# Step 2: Define a cosine similarity function
def cosine_similarity(vector_a,vector_b):
    dot_product = sum(a * b for a,b in zip(vector_a,vector_b))
    magnitude_a = math.sqrt(sum(a * a for a in vector_a))
    magnitude_b = math.sqrt(sum(b * b for b in vector_b))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product /(magnitude_a * magnitude_b)

# Step 3 : Create Embedding Model

emabedding_model=OpenAIEmbeddings(

    model="text-embedding-3-small"

)


#Step 4: Load PDF and convert into chunks

def create_embedings():
    documents = load_pdf("sample.pdf")
    chunks = split_document(documents)

    print("TotalChunks: ",len(chunks))
    # Step 5: Convert every chunk into an embedding vector
    chunk_texts = [chunk.page_content for chunk in chunks]
    document_vectors = emabedding_model.embed_documents(chunk_texts)
    print("Total document vectors:", len(document_vectors))
    print("Dimensions in first vector:", len(document_vectors[0]))
    # Step 6: Get a question from the user
    query = input("\nEnter your question: ")

    # Step 6: Get a question from the user
    vector_query = emabedding_model.embed_query(query)

    # Step 8: Compare the question with every chunk
    results = []

    for chunk,document_vectors in zip(chunks, document_vectors):

        score = cosine_similarity(vector_query, document_vectors)

        results.append({
            "score": score,
            "text" : chunk.page_content,
            "metadata": chunk.metadata,
        })

    # Step 9: Sort by similarity, highest score first
    results.sort(key=lambda item: item["score"], reverse=True)

    # Step 10: Display the top 3 matching chunks
    print("\nTop matching chunks:")

    for rank, result in enumerate(results[:3], start=1):
        print(f"\nRank: {rank}")
        print(f"Cosine similarity: {result['score']:.4f}")
        print(f"Metadata: {result['metadata']}")
        print(f"Text: {result['text']}")

if __name__ == "__main__":
    create_embedings()




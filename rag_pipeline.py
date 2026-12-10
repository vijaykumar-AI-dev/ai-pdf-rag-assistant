from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings,ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pathlib import Path

load_dotenv()

DB_PATH = Path("chroma_db")
COLLECTION_NAME = "pdf_rag_collection"

def create_rag_pipeline():
    #load embedding model
    embedding_model=OpenAIEmbeddings(

        model ="text-embedding-3-small"
    )

    #connect to the existing ChromaDB

    vectore_store =Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(DB_PATH),
        embedding_function=embedding_model,

    )

    # Step :3 Create the retriver

    retriever = vectore_store.as_retriever(search_kwargs={"k": 3})

    # Step 4: Configure the language model
    llm=ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0

    )

    # step 5: Create the prompt

    prompt = ChatPromptTemplate.from_template("""
        You are a helpful assistant answering questions
        from the provided PDF context.

        Rules:
        - Answer using the supplied context.
        - Do not invent information.
        - If the answer is not in the context, say:
        "The provided PDF does not contain enough
        information to answer this question."

        Context:
        {context}

        Question:
        {question}

        Answer:
        """
    )
    return retriever,llm,prompt

def ask_question(question):
    retriever, llm, prompt = create_rag_pipeline()

    #Retrive relavent document chunks
    
    vector_store = retriever.vectorstore
    results = vector_store.similarity_search_with_score(

        question,
        k=3


    )
     # Step 2: Display retrieved chunks for debugging
    print("\n" + "=" * 60)
    print("RETRIEVED DOCUMENT CHUNKS WITH DISTANCE SCORES")
    print("=" * 60)

    documents = []

    for rank,(document,distance) in enumerate(results,start=1):

        page_number = document.metadata.get(
            "page_label", document.metadata.get("page","unknown")
        )

        print(f"\nRank: {rank}")
        print(f"Distance score: {distance:.6f}")
        print(f"\nSource: {document.metadata.get('source','unknown')}")
        print(f"\nPage: {page_number}")
        print("===" * 40)
        print(document.page_content)

        documents.append(document)

    # Combine the chunks into one context string    
    context = "\n\n".join(document.page_content for document in documents)
    #prepare prompt
    messages = prompt.invoke({"context":context,"question":question})
    response = llm.invoke(messages)

    return response.content

if __name__ =="__main__":

    print("AI PDF RAG Assistant")
    print("-" * 40)

    question = input("Enter your question: ")

    answer = ask_question(question)

    print("\nAnswer:")
    print(answer)
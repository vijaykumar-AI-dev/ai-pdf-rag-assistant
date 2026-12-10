from langchain_text_splitters import RecursiveCharacterTextSplitter
from loaders.pdf_loader import load_pdf


def split_document(documents):

    splitter=RecursiveCharacterTextSplitter( 
        chunk_size = 1000,
        chunk_overlap =200,
        length_function = len,
        add_start_index = True)

    chunks=splitter.split_documents(documents)

    chunks=[chunk 
            for chunk in chunks
            
            if chunk.page_content.strip()

            ]

    return chunks



if __name__ == "__main__":

    PDF_PATH = "sample.pdf"
    documents=load_pdf(PDF_PATH)

    #print("Toatal pages Loaded",len(documents))

    chunks = split_document(documents)

    #print("Chunks Ctreated",len(chunks))

     # Step 6: Display each chunk

    for index,chunk in enumerate(chunks,start=1):

        #print(f"========chunk====={index}")
        #print("MetaData: ",chunk.metadata)
        #print("Character: ", len(chunk.page_content))
        print("Content: ", chunk.page_content)






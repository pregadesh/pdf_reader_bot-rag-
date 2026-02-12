import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings 
from langchain_community.vectorstores import Chroma
from config import data_dir,chunk_size,chunk_overlap,vic_dir

def data_loader():
    doc = []
    for file in os.listdir(data_dir):
        if file.endswith(".pdf"):
            file_path = os.path.join(data_dir,file)
            print(f"Loading File : {file_path}")

            loader = PyPDFLoader(file_path)
            docs = loader.load()
            doc.extend(docs)
    return doc

def chunking(doc):
    splitter = RecursiveCharacterTextSplitter(chunk_size = chunk_size,chunk_overlap = chunk_overlap)
    chunks = splitter.split_documents(doc)
    return chunks

def vectorstore_creation(chunks):
    embeddings = OllamaEmbeddings(model='nomic-embed-text')
    
    vectorstore  = Chroma.from_documents(
        documents= chunks,
        embedding= embeddings,
        persist_directory= vic_dir
    )
    vectorstore.persist()
    print("Vector store created")

if __name__ == "__main__":
    print("Starting....")
    docs = data_loader()
    print("load detail : \n")
    print(f"Total pages loaded : {len(docs)}\n")
    '''
    if docs:
        print("page count detail : \n")
        print(docs[0].page_content[:500])
    '''
    chunks = chunking(docs)
    print(f"Total chunk : {len(chunks)}")
    print('embeed store: /n')
    vectorstore_creation(chunks)
    print("embedd done ")
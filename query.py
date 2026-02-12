from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from config import vic_dir, top_k


def load_vectorstore():
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    return Chroma(
        persist_directory=vic_dir,
        embedding_function=embeddings
    )


def questioner(question):
    vectordb = load_vectorstore()

    results = vectordb.similarity_search_with_score(
        question,
        k=top_k
    )

    if not results:
        return "Not available in the provided documents."

    

    context = "\n\n".join([doc.page_content for doc, _ in results])

    llm = OllamaLLM(model="llama3")

    prompt = f"""
You are a question answering assistant.
Answer ONLY using the context below.
If the answer is not present, say: "Not found in document."

Context:
{context}

Question:
{question}

Answer:
"""

    return llm.invoke(prompt)


if __name__ == "__main__":
    while True:
        q = input("\nQuestion: ")
        if q.lower() == "exit":
            break
        print("\nAnswer:\n", questioner(q))

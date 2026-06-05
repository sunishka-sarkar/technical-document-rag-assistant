import pickle

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from src.hybrid_retriever import BM25Retriever

load_dotenv()


def load_vector_store():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.load_local(
        "vectorstore",
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vectorstore


def load_chunks():

    with open(
        "vectorstore/chunks.pkl",
        "rb"
    ) as f:

        chunks = pickle.load(f)

    return chunks


def get_llm():

    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0
    )


def retrieve_documents(question, k=5):

    vectorstore = load_vector_store()

    chunks = load_chunks()

    bm25 = BM25Retriever(chunks)

    semantic_docs = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": 20,
            "lambda_mult": 0.7
        }
    ).invoke(question)

    keyword_docs = bm25.retrieve(
        question,
        k=k
    )

    combined_docs = []

    seen = set()

    for doc in semantic_docs + keyword_docs:

        content = doc.page_content

        if content not in seen:

            combined_docs.append(doc)

            seen.add(content)

    return combined_docs[:k]

print("NEW RAGCHAIN LOADED")
def generate_answer(question):

    docs = retrieve_documents(question)

    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )

    sources = []

    for doc in docs:

        sources.append(
            {
                "file": doc.metadata.get(
                    "file_name",
                    "Unknown"
                ),
                "page": doc.metadata.get(
                    "page",
                    "Unknown"
                )
            }
        )

    prompt = f"""
You are a technical document assistant.

Answer ONLY using the provided context.

If the answer cannot be found in the context, say:

"I could not find this information in the documents."

Context:
{context}

Question:
{question}

Answer:
"""

    llm = get_llm()

    response = llm.invoke(prompt)

    return {
        "answer": response.content,
        "sources": sources,
        "retrieved_chunks": len(docs)
    }
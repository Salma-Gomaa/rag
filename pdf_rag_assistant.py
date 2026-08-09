"""
Multi-PDF RAG Document Assistant
==================================
Loads history_of_ai.pdf and future_of_ai.pdf, chunks them, embeds them
into a FAISS vector database, and answers queries by retrieving and
synthesizing information from both documents.

Requires:
    pip install langchain langchain-community langchain-openai
                langchain-text-splitters faiss-cpu python-dotenv pypdf

Setup:
    1. Download the two PDFs and place them in this same folder:
       - history_of_ai.pdf
         https://robogarden-new.s3.us-west-2.amazonaws.com/RGU+Bootcamp+ML/New+course/Module+7/history_of_ai(2).pdf
       - future_of_ai.pdf
         https://robogarden-new.s3.us-west-2.amazonaws.com/RGU+Bootcamp+ML/New+course/Module+7/future_of_ai(2).pdf
    2. Create a ".env" file in this same folder containing:
       OPENAI_API_KEY=your_api_key_here
"""

import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA


# ---------------------------------------------------------------------------
# 1. Environment Setup
# ---------------------------------------------------------------------------

def load_environment():
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY not found. Create a .env file in this folder "
            "with a line like: OPENAI_API_KEY=your_api_key_here"
        )
    return api_key


# ---------------------------------------------------------------------------
# 2. Load Multiple PDF Documents
# ---------------------------------------------------------------------------

def load_pdfs(pdf_paths=("history_of_ai.pdf", "future_of_ai.pdf")):
    all_documents = []

    for path in pdf_paths:
        loader = PyPDFLoader(path)
        documents = loader.load()
        all_documents.extend(documents)

    print(f"Loaded {len(all_documents)} pages total from {len(pdf_paths)} PDFs.")
    return all_documents


# ---------------------------------------------------------------------------
# 3. Split Documents into Chunks
# ---------------------------------------------------------------------------

def split_documents(documents, chunk_size=300, chunk_overlap=50):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks (chunk_size={chunk_size}, overlap={chunk_overlap}).")
    return chunks


# ---------------------------------------------------------------------------
# 4. Create Embeddings and Vector Database
# ---------------------------------------------------------------------------

def build_vector_store(chunks):
    embeddings = OpenAIEmbeddings()
    vector_store = FAISS.from_documents(chunks, embeddings)
    print("FAISS vector database created from all document chunks.")
    return vector_store


# ---------------------------------------------------------------------------
# 5. Configure the Retriever
# ---------------------------------------------------------------------------

def build_retriever(vector_store, k=4):
    retriever = vector_store.as_retriever(search_kwargs={"k": k})
    return retriever


# ---------------------------------------------------------------------------
# 6. Build the RAG Pipeline
# ---------------------------------------------------------------------------

def build_rag_chain(retriever):
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )

    return qa_chain


# ---------------------------------------------------------------------------
# 7. Execute and Evaluate the Query
# ---------------------------------------------------------------------------

def run_query(qa_chain, query="Explain the evolution of AI in a few sentences."):
    result = qa_chain.invoke({"query": query})

    answer = result["result"]
    source_documents = result["source_documents"]

    print("=" * 60)
    print(f"QUERY: {query}")
    print("=" * 60)
    print(f"\nANSWER:\n{answer}")

    print("\n" + "=" * 60)
    print("SOURCE CHUNKS RETRIEVED")
    print("=" * 60)
    for i, doc in enumerate(source_documents, start=1):
        source_file = doc.metadata.get("source", "unknown")
        print(f"\n[Chunk {i}] from {source_file}:")
        print(doc.page_content[:200] + ("..." if len(doc.page_content) > 200 else ""))

    return answer, source_documents


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    load_environment()

    documents = load_pdfs()
    chunks = split_documents(documents, chunk_size=300, chunk_overlap=50)
    vector_store = build_vector_store(chunks)
    retriever = build_retriever(vector_store, k=4)
    qa_chain = build_rag_chain(retriever)

    answer, source_documents = run_query(
        qa_chain, "Explain the evolution of AI in a few sentences."
    )

    return answer, source_documents


if __name__ == "__main__":
    main()

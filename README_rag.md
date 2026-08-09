# Multi-PDF RAG Document Assistant

## Objective

A Retrieval-Augmented Generation (RAG) system that loads two PDFs (`history_of_ai.pdf` and `future_of_ai.pdf`), splits them into overlapping chunks, embeds them into a single FAISS vector database, and answers queries by retrieving and synthesizing the most relevant chunks from both documents using an OpenAI language model.

## Setup Instructions

1. Install the required libraries:
   ```
   pip install langchain langchain-community langchain-openai langchain-text-splitters faiss-cpu python-dotenv pypdf
   ```
2. Download both PDFs and place them in this same folder, keeping these exact filenames:
   - `history_of_ai.pdf` — https://robogarden-new.s3.us-west-2.amazonaws.com/RGU+Bootcamp+ML/New+course/Module+7/history_of_ai(2).pdf
   - `future_of_ai.pdf` — https://robogarden-new.s3.us-west-2.amazonaws.com/RGU+Bootcamp+ML/New+course/Module+7/future_of_ai(2).pdf
3. Create a `.env` file in this same folder containing:
   ```
   OPENAI_API_KEY=your_openai_api_key_here
   ```
   **Do not commit your real `.env` file to GitHub** — add `.env` to a `.gitignore` file so it isn't tracked.
4. Run the script:
   ```
   python3 pdf_rag_assistant.py
   ```

## What the Script Does

1. **Environment Setup** — loads the OpenAI API key from `.env`.
2. **Load PDFs** — `PyPDFLoader` loads both PDFs page by page and combines them into a single document collection.
3. **Chunking** — `RecursiveCharacterTextSplitter` splits all pages into chunks of 300 characters with 50-character overlap.
4. **Embeddings + Vector Store** — `OpenAIEmbeddings` generates vector embeddings for every chunk, stored together in one `FAISS` vector database (so chunks from both PDFs live in the same searchable index).
5. **Retriever** — configured to return the top 4 most relevant chunks (`k=4`) for any given query.
6. **RAG Pipeline** — a `RetrievalQA` chain combines the retriever with `ChatOpenAI`, so retrieved chunks are passed to the LLM to generate a grounded answer.
7. **Query Execution** — submits the query *"Explain the evolution of AI in a few sentences."* and prints both the generated answer and the specific source chunks retrieved (labeled by which PDF they came from), so you can confirm the answer draws on both documents.

## Notes

- This requires a valid OpenAI API key and an internet connection to run, since it calls the OpenAI API for both embeddings and the chat model.
- The `future_of_ai.pdf`/`history_of_ai.pdf` filenames must match exactly what's in the code, since `PyPDFLoader` reads them from disk by filename.

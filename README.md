# Technical Document RAG Assistant

A Retrieval-Augmented Generation (RAG) application that allows users to upload multiple technical PDF documents and ask natural language questions grounded in document content.

Built using LangChain, FAISS, BM25, HuggingFace Embeddings, Groq Llama 3.1, and Streamlit.

---

## Features

- Upload and process multiple PDF documents
- Automatic text chunking and preprocessing
- Semantic retrieval using FAISS vector search
- Keyword retrieval using BM25
- Hybrid Retrieval (FAISS + BM25)
- Source-grounded answers with page references
- Fast inference using Groq Llama 3.1
- Interactive Streamlit UI
- Multi-document question answering

---

## Architecture

```text
PDF Documents
      │
      ▼
PDF Loader
(PyPDFLoader)
      │
      ▼
Text Chunking
(RecursiveCharacterTextSplitter)
      │
      ▼
Embeddings
(all-MiniLM-L6-v2)
      │
      ▼
FAISS Vector Store
      │
      ▼
Hybrid Retrieval
(FAISS + BM25)
      │
      ▼
Groq Llama 3.1
      │
      ▼
Answer + Sources
```

---

## Application Screenshots

### Home Page

![Home](assets/home.png)

---

### Upload Multiple PDFs

![Upload PDFs](assets/upload_pdfs.png)

---

### Process Documents

Documents are chunked, embedded, and indexed into the vector store.

![Processed PDFs](assets/processed_pdfs.png)

---

### Ask Questions

The assistant retrieves relevant chunks and generates source-grounded answers.

![Q&A Demo](assets/qa_demo.png)

---

## Tech Stack

### Frontend
- Streamlit

### LLM
- Groq API
- Llama 3.1 8B Instant

### Retrieval
- FAISS
- BM25

### Embeddings
- sentence-transformers/all-MiniLM-L6-v2

### Framework
- LangChain

### Language
- Python

---

## Project Structure

```text
rag-tech-doc-qa/
│
├── app.py
├── styles.css
├── requirements.txt
├── README.md
├── .gitignore
│
├── src/
│   ├── pdfloader.py
│   ├── embeddings.py
│   ├── hybrid_retriever.py
│   ├── ragchain.py
│   └── document_processor.py
│
├── assets/
│   ├── home.png
│   ├── upload_pdfs.png
│   ├── processed_pdfs.png
│   └── qa_demo.png
│
├── data/
└── vectorstore/
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/technical-document-rag-assistant.git
cd technical-document-rag-assistant
```

Create virtual environment:

```bash
python -m venv venv
```

Activate environment:

### Windows

```bash
venv\Scripts\activate
```

### Linux/Mac

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Environment Variables

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
```

---

## Run Application

```bash
streamlit run app.py
```

---

## Example Questions

- What is cloud computing?
- Explain virtualization.
- What are the characteristics of cloud services?
- What are the benefits of cloud computing?
- Compare public and private cloud models.
- Summarize this document.

---

## Future Improvements

- Conversational memory
- PDF page preview
- OCR support for scanned PDFs
- Cross-document citations
- Reranking models
- Deployment on Hugging Face Spaces

---

## Resume Highlights

- Built a Retrieval-Augmented Generation (RAG) system for querying technical PDF documents using LangChain, FAISS, BM25, HuggingFace embeddings, and Groq Llama 3.1.
- Implemented hybrid retrieval combining semantic vector search and keyword-based ranking to improve answer relevance.
- Developed a Streamlit-based interface supporting multi-document ingestion, source-grounded responses, and real-time document analytics.
- Processed and indexed 500+ document chunks with efficient vector storage and retrieval pipelines.

---

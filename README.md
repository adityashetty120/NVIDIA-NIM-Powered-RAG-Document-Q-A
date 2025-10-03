# Document Q&A Bot (RAG with NVIDIA NIM)

This project is a **Retrieval-Augmented Generation (RAG)** application built with **Streamlit** and **LangChain**.  
It allows you to upload PDF documents, embed them using **NVIDIA embeddings**, and ask natural language questions.  
The app retrieves relevant document chunks with **FAISS** and generates answers using any **LLM** hosted on NVIDIA NIM.

---

## Features
- Upload multiple PDF documents
- Automatic document chunking and embeddings with NVIDIA
- Fast similarity search using FAISS
- Retrieval-augmented question answering with `ChatNVIDIA`
- Interactive Streamlit interface

---

## How it Works (RAG Pipeline)
- Load PDFs → PDFs are parsed with `PyPDFDirectoryLoader`.
- Chunking → Text is split into ~700-character chunks.
- Embedding → Chunks are converted into vectors using `NVIDIAEmbeddings`.
- Indexing → Vectors are stored in FAISS for similarity search.
- Retrieval → For a query, top-k chunks are retrieved by similarity.
- Generation → Retrieved context + query are passed to `ChatNVIDIA` to produce an answer.
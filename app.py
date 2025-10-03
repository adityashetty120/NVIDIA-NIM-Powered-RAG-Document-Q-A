import streamlit as st
import os
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings, ChatNVIDIA
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chains.retrieval import create_retrieval_chain
from langchain_community.vectorstores import FAISS
import time
from dotenv import load_dotenv
load_dotenv()

#Loading the API Key
os.environ['NVIDIA_API_KEY']=os.getenv('NVIDIA_API_KEY')

# Initialize the NVIDIA LLM
llm = ChatNVIDIA(model="meta/llama-3.3-70b-instruct", temperature=0.3)

def vector_embedding():
    if "vectors" not in st.session_state:
        st.session_state.embeddings = NVIDIAEmbeddings()
        st.session_state.loader = PyPDFDirectoryLoader("./documents")
        st.session_state.docs = st.session_state.loader.load()
        st.session_state.text_splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=50)
        st.session_state.final_documents = st.session_state.text_splitter.split_documents(st.session_state.docs[:30])
        st.session_state.vectors = FAISS.from_documents(st.session_state.final_documents, st.session_state.embeddings)

# Create documents directory if it doesn't exist
if not os.path.exists("./documents"):
    os.makedirs("./documents")

st.title("Document Q&A Bot (NVIDIA NIM)")

# Add file uploader section
uploaded_files = st.file_uploader("Upload your PDF documents", type=['pdf'], accept_multiple_files=True)

if uploaded_files:
    for uploaded_file in uploaded_files:
        # Save uploaded files to documents directory
        with open(os.path.join("documents", uploaded_file.name), "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success(f"Saved {uploaded_file.name} to documents folder")

prompt = ChatPromptTemplate.from_template(
"""
Answer the questions based on the provided context only.
Please provide the most accurate response based on the question asked.
<context>
{context}
<context>
Question: {input}

"""
)

prompt1 = st.text_input("Enter your question from the provided documents")

if st.button("Document Embedding"):
    # Clear existing vectors when processing new documents
    if "vectors" in st.session_state:
        del st.session_state.vectors
    vector_embedding()
    st.write("FAISS Vector Store created with the provided documents using NVIDIA Embeddings")

if prompt1:
    document_chain=create_stuff_documents_chain(llm, prompt)
    retriever=st.session_state.vectors.as_retriever()
    retrieval_chain=create_retrieval_chain(retriever, document_chain)
    start=time.process_time()
    response=retrieval_chain.invoke({"input":prompt1})
    print("Response time:", time.process_time()-start)
    st.write(response['answer'])

    # with st.expander("Document Similarity Search"):
    #     for i, doc in enumerate(response["context"]):
    #         st.write(doc.page_content)
    #         st.write("----------------------------------")

import streamlit as st
import os
import time
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_ollama import OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS  
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_huggingface.embeddings import HuggingFaceEmbeddings

load_dotenv()

groq_api = os.environ['GROQ_API_KEY']

tt = ChatGroq(groq_api_key=groq_api, model="gemma2-9b-it")

prompt = ChatPromptTemplate.from_template(
    """
Answer the following questions according to the context given. Please provide the most accurate answers only
<context>
{context}
</context>
Question: {input}
"""
)

# UI title
st.title("Research Papers QA")

@st.cache_data
def create_vectorstoredb(pdf_dir: str):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    loader = PyPDFDirectoryLoader(pdf_dir)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    chunks = splitter.split_documents(docs[:50])
    vectors = FAISS.from_documents(chunks, embeddings)
    return vectors

if st.button("Document Embedding"):
    st.session_state.vectors = create_vectorstoredb("research papers")
    st.success("Document Embedding Done Successfully")

# User query
user_prompt = st.text_input("Enter your query from research papers")

if user_prompt:
    if "vectors" not in st.session_state:
        st.warning("Please embed documents first.")
    else:
        # Prepare chain
        retriever = st.session_state.vectors.as_retriever()
        stuff_chain = create_stuff_documents_chain(tt, prompt)
        qa_chain = create_retrieval_chain(retriever, stuff_chain)

        # Run chain and measure
        start = time.time()
        result = qa_chain.invoke({"input": user_prompt})
        elapsed = time.time() - start

        # Display answer
        st.subheader("Answer")
        answer = result.get("result") or result.get("output_text") or result.get("answer")
        st.write(answer)
        st.caption(f"Response time: {elapsed:.2f} seconds")

        # Show similar docs
        if result.get("context"):
            with st.expander("Document Similarity Search"):
                for i, doc in enumerate(result['context'], 1):
                    st.markdown(f"**Chunk {i}:**")
                    st.write(doc.page_content)
                    st.write("---")

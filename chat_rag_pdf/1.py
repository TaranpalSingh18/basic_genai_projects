from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.messages import AIMessage, HumanMessage
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
import streamlit as st
import os
from dotenv import load_dotenv
load_dotenv()


st.title("Chat PDF-RAG Application with Message History")
st.write("Chat Input")

api_key = st.text_input("Enter Your Groq API Key :", type="password")

if api_key is not None:
    llm =- ChatGroq(model="Gemma2-9b-It", api_key=api_key)

    session_id = st.text_input("Session ID: ", value="default_session")

    if "store" not in st.session_state:
        st.session_state.store={}

    uploaded_docs = st.file_uploader("Choose the files you want to upload: ",type="pdf", accept_multiple_files=True)

    if uploaded_docs:
        document = []
        for upload_file in uploaded_docs:
            document[upload_file]=uploaded_docs



else:
    st.write("You have not inserted the groq api key properly")

#the below decorator helps me to save the embeddings data in the cache memory, yaani jab jab function call hoga toh har baar embeddings nahi hongi
# @st.cache_data
# def create_vectorestoredb(pdfDirectory:str):
#     embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
#     docs = PyPDFDirectoryLoader("research papers")
#     loader=docs.load()
#     splitter=RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
#     text_splitter = splitter.split_documents(loader)
#     db = FAISS.from_documents(documents=text_splitter,embedding=embeddings)
    






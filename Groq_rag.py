from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import streamlit as st
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

load_dotenv()

model = ChatGroq(model='tinyllama:latest ')

prompt = ChatPromptTemplate.from_template('''
Answer from the following context only.
Please provide the most accurate result based on the context only.

Context:
{context}

Question:
{input}
''')


def generate_embedding():
    if "vectors" not in st.session_state:
        st.session_state.embeddings = OpenAIEmbeddings()
        st.session_state.loader = PyPDFDirectoryLoader('data')
        st.session_state.documents = st.session_state.loader.load()  
        
        # now need to split in chunks


        st.session_state.splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        st.session_state.splitted = st.session_state.splitter.split_documents(st.session_state.documents)
        st.session_state.vectors = FAISS.from_documents(st.session_state.splitted, embedding=st.session_state.embeddings)
        st.write("vector Database is ready !")

st.title("GROQ LPU RAG CHATBOT")

st.write("please click the button below to add embeddings of your personal data")

if st.button('Generate Embeddings'):
    generate_embedding()


user_prompt = st.text_input("enter your query for uploaded documents")

if st.button("Answer"):
    if user_prompt:
        if "vectors" in st.session_state:
            document_context = create_stuff_documents_chain(model, prompt)
            retriever = st.session_state.vectors.as_retriever()
            rag_chain = create_retrieval_chain(retriever, document_context)
            response = rag_chain.invoke({"input": user_prompt})
            st.write(response["answer"])
        else:
            st.warning("Please generate embeddings first.")





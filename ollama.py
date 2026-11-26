import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.llms import Ollama
from dotenv import load_dotenv


load_dotenv()

prompt = ChatPromptTemplate.from_messages([
    ('system', 'you are a helpful assistance'),
    ('human', 'Question:{Question}')
])


def generate_r(llm, temperature, query):
    llm_instance = Ollama(model=llm, temperature=temperature)
    chain = prompt | llm_instance | StrOutputParser()
    return chain.invoke({"Question": query})


st.title("Ollama ChatBot Q and A App")

query_user = st.text_input("hey , whats your query ?")

st.sidebar.title("settings")
temperature = st.sidebar.slider('Temperature :', min_value=0.0, max_value=2.0, value=1.0)

model_name = st.sidebar.selectbox("Model is :", ['tinyllama:latest', 'qwen2.5-coder:1.5b', 'nomic-embed-text:latest'])

response = generate_r(model_name, temperature, query_user)

if st.button('Answer'):
    if query_user:
        st.write(response)

    else:
        st.warning('Hey Please write some query')    
from langchain_community.document_loaders import PyPDFLoader
from langchain_classic.chains import load_summarize_chain
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv


load_dotenv()

model = ChatGroq(model='llama-3.1-8b-instant')
loader=PyPDFLoader('temporary.pdf')

docs=loader.load_and_split()
prompt=PromptTemplate(template='write a summary of the following text : \n {text}',input_variables=['text'])

chain=load_summarize_chain(llm=model,chain_type='stuff',prompt=prompt,verbose=True)

response=chain.run(docs)
print(response)

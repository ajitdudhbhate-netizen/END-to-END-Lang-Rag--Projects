
from langchain_community.document_loaders import PyPDFLoader
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize LLM
model = ChatGroq(model="llama-3.1-8b-instant")

# Load PDF
loader = PyPDFLoader("temporary.pdf")
docs = loader.load()

# Split documents into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000,
    chunk_overlap=200)

docs = splitter.split_documents(docs)

# Map prompt: Summarize individual chunks
map_prompt = PromptTemplate(
    template="""Write a concise summary of the following text:
{text}
Summary:""",
    input_variables=["text"])

# Combine prompt: Combine individual summaries
combine_prompt = PromptTemplate(
    template="""Combine the following summaries into one
comprehensive and well-structured summary:

{text}

Final Summary:""",
    input_variables=["text"])

# Create Map-Reduce summarization chain
chain = load_summarize_chain(
    llm=model,
    chain_type="map_reduce",
    map_prompt=map_prompt,
    combine_prompt=combine_prompt,
    verbose=True)

# Generate summary
response = chain.invoke({"input_documents": docs})

# Print final output
print(response["output_text"])

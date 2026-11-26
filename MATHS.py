
import os
import streamlit as st
import numexpr as ne

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_classic.agents import initialize_agent, AgentType
from langchain_core.tools import Tool

from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler


# Load environment variables
load_dotenv()


# Streamlit page configuration
st.set_page_config(
    page_title="Math Problem Solver",
    page_icon="🧮",
    layout="wide")

st.title("🧮 Text to Math Problem Solver Using Groq LLaMA")

st.write(
    "Enter a mathematical question or a general knowledge question. "
    "The AI agent will solve it using Groq LLaMA.")


# Groq API key
groq_api = st.sidebar.text_input(
    "Enter your Groq API Key",
    type="password",
    value=os.getenv("GROQ_API_KEY", ""))


if not groq_api:
    st.info("Please enter your Groq API key to continue.")
    st.stop()


# Initialize Groq LLM

# Initialize Groq LLM
os.environ["GROQ_API_KEY"] = groq_api

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0)


# Calculator function
def calculator(expression):
    try:
        result = ne.evaluate(expression)
        return str(result)

    except Exception as e:
        return f"Calculation error: {str(e)}"


# Initialize Wikipedia wrapper
import wikipedia
# Initialize Wikipedia wrapper
wikipedia_wrapper = WikipediaAPIWrapper(
    wiki_client=wikipedia,
    top_k_results=3,
    doc_content_chars_max=2000)

# Create Wikipedia tool
wikipedia_tool = Tool(
    name="Wikipedia",
    func=wikipedia_wrapper.run,
    description=(
        "Use this tool to search Wikipedia for factual information "
        "about people, places, science, history and other topics."))


# Create calculator tool
calculator_tool = Tool(
    name="Calculator",
    func=calculator,
    description=(
        "Use this tool to perform mathematical calculations. "
        "Input must be a mathematical expression such as "
        "25 * 10 or (100 + 50) / 2."))


# Combine tools
tools = [
    wikipedia_tool,
    calculator_tool]


# Initialize LangChain agent
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True,
    handle_parsing_errors=True)


# User input
question = st.text_area(
    "Enter your question:",
    placeholder="Example: If I invest 5000 rupees monthly for 5 years at 12% annual return, what will be the approximate future value?",
    height=120)


# Solve button
if st.button("Solve Problem", type="primary"):

    if not question.strip():
        st.warning("Please enter a question.")

    else:

        st.subheader("Solution")

        try:

            with st.spinner("AI is thinking..."):

                callback_container = st.container()

                callback_handler = StreamlitCallbackHandler(
                    callback_container)

                response = agent.invoke(
                    {"input": question},
                    config={
                        "callbacks": [callback_handler]})

            st.success("Solution generated successfully!")

            st.markdown(response["output"])

        except Exception as e:

            st.error(f"An error occurred: {str(e)}")


# Footer
st.divider()

st.caption("Powered by Groq LLaMA, LangChain, Wikipedia and Streamlit")




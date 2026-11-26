import streamlit as st

st.set_page_config(page_title="Test App")

st.title("Streamlit is Working!")

st.success("Your Streamlit application is running.")

name = st.text_input("Enter your name")

if st.button("Submit"):
    st.write(f"Hello, {name}!")
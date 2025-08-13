import os
from dotenv import load_dotenv
load_dotenv()

from langchain_core.prompts import ChatPromptTemplate
prompt = ChatPromptTemplate.from_template("Explain {topic} in simple terms.")

# from langchain_openai import ChatOpenAI
from langchain_mistralai import ChatMistralAI

llm = ChatMistralAI(
    model="mistralai/mistral-7b-instruct",
    temperature=0.7,
    api_key=os.getenv("API_KEY"),
    base_url="https://openrouter.ai/api/v1"  
)



# llm = ChatOpenAI(
#     model="mistralai/mistral-small-24b-instruct-2501:free",
#     temperature=0.7,
#     openai_api_key=os.getenv("API_KEY"),                 #  api_key=os.getenv("API_KEY"),
#     openai_api_base="https://openrouter.ai/api/v1"        #  base_url="https://openrouter.ai/api/v1"
# )

from langchain_core.output_parsers import StrOutputParser
output_parser = StrOutputParser()


chain = prompt | llm | output_parser

import streamlit as sl
sl.title("💬 CHAT-BOT ")
topic = sl.text_input("Enter a topic:", "")
if sl.button("Generate Explanation") and topic:
    with sl.spinner("Generating response..."):
        response = chain.invoke({"topic": topic})
        sl.write(response)




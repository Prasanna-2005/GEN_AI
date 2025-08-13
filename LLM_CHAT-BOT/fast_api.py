### WEB SERVER's[API]  via  LANGSERVE ,[FASTAPI AND UVICORN]


from langserve import add_routes
from fastapi import FastAPI
import uvicorn

app = FastAPI(
    title="Lchain server",
    version="1.0",
    description="Simple server"
)

# //***************************************************************************************************************
import os
from dotenv import load_dotenv
load_dotenv()

# //***************************************************************************************************************

from langchain_core.prompts import ChatPromptTemplate
prompt_1 = ChatPromptTemplate.from_template("Generate content for {topic} in simple terms around 30 words")
prompt_2 = ChatPromptTemplate.from_template("Explain {topic} in simple terms around 40 words")

# //***************************************************************************************************************
from langchain_openai import ChatOpenAI
from langchain_mistralai import ChatMistralAI

llm1 = ChatMistralAI(
    model="mistralai/mistral-7b-instruct",
    temperature=0.7,
    api_key=os.getenv("API_KEY"),
    endpoint="https://openrouter.ai/api/v1"  
)

llm2 = ChatOpenAI(
    model="mistralai/mistral-small-24b-instruct-2501:free",
    temperature=0.7,
    api_key=os.getenv("API_KEY"),                 #  api_key=os.getenv("API_KEY"),
    base_url="https://openrouter.ai/api/v1"       #  base_url="https://openrouter.ai/api/v1"
)

# //***************************************************************************************************************
from langchain_core.output_parsers import StrOutputParser
output_parser = StrOutputParser()
# //***************************************************************************************************************

add_routes(app  , prompt_1 | llm1 |output_parser , path="/generate30")
add_routes(app  , prompt_2 | llm2 |output_parser , path="/generate40")

if __name__=="__main__":
    uvicorn.run(app,host="localhost",port=8000)


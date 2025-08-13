import tempfile
import os
import streamlit as st


import nest_asyncio
nest_asyncio.apply()

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface.embeddings import HuggingFaceEmbeddings

from langchain.agents.agent_toolkits import (
    create_vectorstore_agent,
    VectorStoreToolkit,
    VectorStoreInfo
)
from langchain_openai import ChatOpenAI

# UI setup
st.title('🔗 PDF-Chat - Ask your doubts!')
st.subheader('Load your PDF, ask questions, and receive answers directly from the document.')

# File upload
st.subheader('Upload your PDF')
uploaded_file = st.file_uploader('', type=['pdf', 'tsv', 'csv', 'txt', 'tab', 'xlsx', 'xls'])

if uploaded_file is not None:
    temp_dir = tempfile.TemporaryDirectory()
    temp_file_path = os.path.join(temp_dir.name, uploaded_file.name)
    with open(temp_file_path, "wb") as temp_file:
        temp_file.write(uploaded_file.read())
    st.write(" Uploaded:", uploaded_file.name)


    loader = PyPDFLoader(temp_file_path)
    pages = loader.load_and_split()
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Create Chroma store
    store = Chroma.from_documents(pages, embeddings, collection_name='Pdf')

    # Define vectorstore info
    vectorstore_info = VectorStoreInfo(
        name="Pdf",
        description="A PDF file to answer your questions",
        vectorstore=store
    )


    llm = ChatOpenAI(
        model="deepseek/deepseek-r1:free",
        temperature=0.1,
        verbose=True,
        openai_api_key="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",     
        openai_api_base="https://openrouter.ai/api/v1"
    )

    # Build LangChain agent
    toolkit = VectorStoreToolkit(vectorstore_info=vectorstore_info,llm=llm)
    agent_executor = create_vectorstore_agent(
    llm=llm,
    toolkit=toolkit,
    verbose=True,
    handle_parsing_errors=True  
)

    # Input prompt
    prompt = st.text_input('Input your prompt here')

    if prompt:
        response = agent_executor.run(prompt)
        st.write("🧠 Response:")
        st.write(response)

        with st.expander('📚 Document Similarity Search'):
            search = store.similarity_search_with_score(prompt)
            if search:
                st.write(search[0][0].page_content)
            else:
                st.write("No relevant document chunks found.")

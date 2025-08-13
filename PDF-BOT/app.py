from langchain_community.vectorstores.cassandra import Cassandra
from langchain.indexes.vectorstore import VectorStoreIndexWrapper
from langchain_openai import ChatOpenAI
from langchain.text_splitter import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
import streamlit as st
import tempfile
import os
from datasets import load_dataset
import cassio
from PyPDF2 import PdfReader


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

    raw_text = ''
    pdfReader= PdfReader(temp_file_path)
    for i,page in enumerate(pdfReader.pages):
        content = page.extract_text()
        if content:
            raw_text += content

    cassio.init(token=os.environ.get("ASTRA_DB_APPLICATION_TOKEN"),database_id=os.environ.get("ASTRA_DB_ID"),keyspace=os.environ.get("keyspace"))

    llm = ChatOpenAI(
        model="mistralai/mistral-7b-instruct", 
        temperature=0.1,
        verbose=True,
        openai_api_key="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",     
        openai_api_base="https://openrouter.ai/api/v1"
    )
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    astra_vector_store = Cassandra(
        embedding= embeddings,
        table_name="chatapp",
        session=None,
    )

    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size = 800,
        chunk_overlap = 200,
        length_function = len
    )
    texts = text_splitter.split_text(raw_text)
    astra_vector_store.add_texts(texts[:600])
    astra_vector_index=VectorStoreIndexWrapper(vectorstore=astra_vector_store)

    prompt = st.text_input('Input your prompt here')

    if prompt:
        response = astra_vector_index.query(prompt,llm=llm).strip()
        st.write("Response:")
        st.write(response)

        with st.expander('📚 RELEVANCE::'):
            for search,score in astra_vector_store.similarity_search_with_score(prompt,k=10):
                if search:
                    st.write(search.page_content[:200].strip())
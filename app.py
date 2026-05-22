import os
import tempfile
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
#from langchain_ollama import OllamaLLM
from langchain_groq import ChatGroq

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="RAG AI Agent",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 RAG AI Agent with PDF Upload")

# -----------------------------
# EMBEDDING MODEL
# -----------------------------
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -----------------------------
# LLM
# -----------------------------
from langchain_groq import ChatGroq

llm = ChatGroq(
   model="llama-3.1-8b-instant",  # LLaMA3 via Groq cloud
    api_key=os.getenv("api_key")
)
# -----------------------------
# PDF UPLOAD
# -----------------------------
uploaded_files = st.file_uploader(
    "Upload PDF files",
    type="pdf",
    accept_multiple_files=True
)

# -----------------------------
# PROCESS PDFs
# -----------------------------
if uploaded_files:

    all_docs = []

    with st.spinner("Processing PDFs..."):

        for uploaded_file in uploaded_files:

            # Save temp PDF
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temp_file:

                temp_file.write(uploaded_file.read())
                temp_path = temp_file.name

            # Load PDF
            loader = PyPDFLoader(temp_path)
            docs = loader.load()

            all_docs.extend(docs)

        # Chunking
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(all_docs)

        # Create Vector DB
        db = FAISS.from_documents(
            chunks,
            embedding
        )

        # Retriever
        retriever = db.as_retriever(
            search_kwargs={"k": 4}
        )

    st.success("PDFs processed successfully!")

    # -----------------------------
    # CHAT SECTION
    # -----------------------------
    query = st.text_input("Ask a question from PDFs")

    if query:

        with st.spinner("Thinking..."):

            # Retrieve docs
            docs = retriever.invoke(query)

            # Create context
            context = "\n\n".join(
                [doc.page_content for doc in docs]
            )

            # Prompt
            prompt = f"""
            You are a helpful AI assistant.

            Answer ONLY from the provided context.

            If answer is not available in context,
            say:
            "I could not find this in the uploaded PDFs."

            Context:
            {context}

            Question:
            {query}
            """

            # Generate response
            response = llm.invoke(prompt)

            # Show answer
            st.subheader("Answer")
            st.write(response.content)

            # Optional Source Chunks
            with st.expander("View Retrieved Context"):

                for i, doc in enumerate(docs):

                    st.markdown(f"### Chunk {i+1}")
                    st.write(doc.page_content)
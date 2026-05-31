import streamlit as st
import tempfile
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from transformers import pipeline


# -------------------------
# Page Config
# -------------------------
st.set_page_config(
    page_title="AI Knowledge Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Knowledge Assistant")
st.write("Upload a PDF and ask questions about its content.")


# -------------------------
# Load Embedding Model
# -------------------------
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# -------------------------
# Load LLM
# -------------------------
@st.cache_resource
def load_llm():
    return pipeline(
        "text-generation",
        model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        max_new_tokens=256,
        temperature=0.3
    )


embeddings = load_embeddings()
generator = load_llm()


# -------------------------
# Upload PDF
# -------------------------
uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

if uploaded_file is not None:

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as tmp_file:

        tmp_file.write(uploaded_file.read())
        pdf_path = tmp_file.name

    # -------------------------
    # Load PDF
    # -------------------------
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    # -------------------------
    # Split Documents
    # -------------------------
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    docs = splitter.split_documents(documents)

    # -------------------------
    # Create FAISS Index
    # -------------------------
    with st.spinner("Creating vector database..."):

        vector_db = FAISS.from_documents(
            docs,
            embeddings
        )

    st.success(
        f"Document processed successfully! ({len(docs)} chunks)"
    )

    # -------------------------
    # Question Input
    # -------------------------
    question = st.text_input(
        "Ask a question about the document:"
    )

    if question:

        with st.spinner("Searching relevant context..."):

            retrieved_docs = vector_db.similarity_search(
                question,
                k=3
            )

        context = "\n\n".join(
            [doc.page_content for doc in retrieved_docs]
        )

        prompt = f"""
You are a helpful AI assistant.

Use only the information provided in the context.

Context:
{context}

Question:
{question}

Answer:
"""

        with st.spinner("Generating answer..."):

            result = generator(
                prompt,
                do_sample=True
            )[0]["generated_text"]

        if "Answer:" in result:
            answer = result.split("Answer:")[-1].strip()
        else:
            answer = result

        st.subheader("Answer")
        st.write(answer)

        with st.expander("Retrieved Context"):
            st.write(context)

    # Cleanup temporary file
    os.remove(pdf_path)
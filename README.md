# AI Knowledge Assistant (RAG + LLM)

An AI-powered Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents and ask questions about their content in natural language. The system retrieves the most relevant document sections using semantic search and generates context-aware answers using a Large Language Model (LLM).

## Features

* Upload and process PDF documents
* Semantic document search using Hugging Face embeddings
* Fast similarity search with FAISS vector database
* Retrieval-Augmented Generation (RAG) pipeline
* Context-aware answer generation using open-source LLMs
* Interactive Streamlit web interface
* Real-time question answering over custom documents

## Tech Stack

* Python
* LangChain
* FAISS
* Hugging Face Transformers
* Sentence Transformers
* Streamlit
* PyPDF

## Architecture

1. Upload PDF document
2. Extract and split text into chunks
3. Generate embeddings using Hugging Face models
4. Store embeddings in a FAISS vector database
5. Retrieve relevant document chunks based on user queries
6. Generate responses using an LLM and retrieved context
7. Display answers through a Streamlit interface

## Project Structure
```text
AI-Knowledge-Assistant/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```
## Local Setup
### Clone the Repository

```bash
git clone https://github.com/Megha504/AI-Knowledge-Assistant.git
cd AI-Knowledge-Assistant
```

### Create a Virtual Environment

**Windows**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run the Application
```bash
streamlit run app.py
```

### Access the Application
After running the command, Streamlit will provide a local URL similar to:

```text
http://localhost:8501
```
Open the URL in your browser.

### Usage

1. Launch the application.
2. Upload a PDF document.
3. Wait for document processing and vector indexing.
4. Enter a question related to the uploaded document.
5. View the generated answer based on retrieved document context.

## Project Structure

```text
AI-Knowledge-Assistant/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Project Outcomes

* Implemented Retrieval-Augmented Generation (RAG) for document-based question answering.
* Improved response relevance by combining vector retrieval with LLM reasoning.
* Gained hands-on experience with embeddings, vector databases, prompt engineering, and Generative AI applications.
* Integration with larger open-source LLMs


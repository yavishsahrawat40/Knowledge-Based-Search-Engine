# 📚 Knowledge-Base Search Engine

This project is a full-stack Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents and ask questions about their content.

## 🏛️ Architecture

The application consists of a FastAPI backend for document processing and a Streamlit frontend for user interaction. It uses a local vector database (ChromaDB) for storing document embeddings and a local LLM (Ollama with Llama 3) for answer synthesis.

## 🛠️ Tech Stack

-   **Backend:** FastAPI, LangChain, Uvicorn
-   **Frontend:** Streamlit
-   **LLM:** Ollama (Llama 3)
-   **Embeddings:** Sentence-Transformers (`all-MiniLM-L6-v2`)
-   **Vector Store:** ChromaDB

## 🚀 Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/yavishsahrawat40/Knowledge-Based-Search-Engine
    cd knowledge-based-search-engine
    ```

2.  **Create and activate a Conda environment:**
    ```bash
    conda create --name kb-env python=3.11 -y
    conda activate kb-env
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Install and run Ollama:**
    -   Download and install [Ollama](https://ollama.com/).
    -   Pull the Llama 3 model: `ollama pull llama3`

## ▶️ How to Run the Application

You need to run the backend and frontend in two separate terminals.

**Terminal 1: Start the Backend**
```bash
cd backend
uvicorn main:app --reload
```

**Terminal 2: Start the Frontend**
```bash
cd frontend
streamlit run app.py
```

The application will be available at `http://localhost:8501`.
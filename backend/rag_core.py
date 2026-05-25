import os
import logging
from pathlib import Path
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.llms import Ollama  # <- ADD THIS IMPORT
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

# --- Configuration ---
# Load environment variables from .env file
load_dotenv()

# Configure logger
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants
BASE_DIR = Path(__file__).resolve().parent
CHROMA_DB_PATH = str(BASE_DIR / "chroma_db")
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL_NAME = "gpt-3.5-turbo"

# --- RAG Core Components ---
# Global variable for the RAG chain to avoid re-initializing on every call
rag_chain = None

def initialize_rag_pipeline(force_reload: bool = False) -> bool:
    """
    Initializes the RAG pipeline by setting up the vector store, retriever, and LLM chain.

    Returns True when the pipeline is ready, or False when no vector database
    exists yet. This lets the API start before the first document upload.
    """
    global rag_chain
    
    if rag_chain is not None and not force_reload:
        logger.info("RAG pipeline is already initialized.")
        return True

    if force_reload:
        rag_chain = None

    try:
        # 1. Load the Vector Store
        if not os.path.exists(CHROMA_DB_PATH):
            logger.warning(f"Vector database not found at {CHROMA_DB_PATH}. Upload documents to create it.")
            return False

        # 2. Initialize Embeddings
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
        
        vectordb = Chroma(persist_directory=CHROMA_DB_PATH, embedding_function=embeddings)
        
        # 3. Initialize the LLM
        llm = Ollama(model="llama3") # <- ADD THIS LINE
        
        # 4. Create the Retriever
        retriever = vectordb.as_retriever(search_kwargs={"k": 3}) # Retrieve top 3 relevant chunks

        # 5. Create a Prompt Template
        prompt_template = """
        You are an expert Q&A assistant. Use ONLY the following context to answer the user's question.
        If the answer is not found in the context, state that you could not find an answer in the provided documents.
        Do not make up information. Be concise and professional.

        Context:
        {context}

        Question: {question}

        Answer:
        """
        PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

        # 6. Create the RAG Chain
        rag_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": PROMPT},
            return_source_documents=True
        )
        
        logger.info("RAG pipeline initialized successfully.")
        return True

    except Exception as e:
        logger.error(f"Failed to initialize RAG pipeline: {e}")
        raise

def is_rag_pipeline_initialized() -> bool:
    """Returns whether the RAG pipeline is ready to answer questions."""
    return rag_chain is not None

def answer_query(question: str) -> dict:
    """
    Answers a user query using the initialized RAG pipeline.

    Args:
        question: The user's question.

    Returns:
        A dictionary containing the answer and unique source documents.
    """
    if rag_chain is None:
        raise RuntimeError("RAG pipeline is not initialized. Call initialize_rag_pipeline() first.")

    logger.info(f"Received query: {question}")
    result = rag_chain.invoke({"query": question})

    answer = result.get("result")
    source_docs = result.get("source_documents", [])

    # --- THIS IS THE CORRECTED PART ---
    # Use a set of tuples to find unique sources, then convert back to dicts
    unique_sources = set()
    for doc in source_docs:
        source = os.path.basename(doc.metadata.get("source", "Unknown"))
        page = doc.metadata.get("page", "N/A")
        unique_sources.add((source, page))

    sources = [{"source": s, "page": p} for s, p in sorted(list(unique_sources))]
    # --- END OF CORRECTION ---

    logger.info(f"Generated answer: {answer}")
    return {"answer": answer, "sources": sources}

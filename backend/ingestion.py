import os
import logging
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Configure logger
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Define the path for the persistent vector database
CHROMA_DB_PATH = "./chroma_db" # Renamed for consistency with previous steps
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

def ingest_documents(doc_paths: list[str]):
    """
    Loads new documents, splits them, creates embeddings, and adds them to a
    persistent Chroma vector database, avoiding duplicates.
    """
    # 1. Initialize embeddings and vector database
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    
    # Load the persistent database if it exists, otherwise create it
    if os.path.exists(CHROMA_DB_PATH):
        logger.info(f"Loading existing vector database from {CHROMA_DB_PATH}")
        vectordb = Chroma(persist_directory=CHROMA_DB_PATH, embedding_function=embeddings)
        # Get the set of already ingested source file paths
        # --- THIS IS THE CORRECTED PART ---
        # Get the list of metadata dictionaries
        existing_metadatas = vectordb.get().get('metadatas', [])
        # Extract the 'source' from each metadata dictionary
        existing_files = set(meta.get('source') for meta in existing_metadatas if meta)
        # --- END OF CORRECTION ---
        logger.info(f"Found {len(existing_files)} existing documents in the database.")
    else:
        logger.info("Initializing new vector database.")
        vectordb = None
        existing_files = set()

    # 2. Identify and load only new documents
    new_doc_paths = [p for p in doc_paths if p not in existing_files]
    if not new_doc_paths:
        logger.info("No new documents to ingest. All provided documents are already in the database.")
        return

    logger.info(f"Starting ingestion for {len(new_doc_paths)} new document(s)...")
    documents = []
    for doc_path in new_doc_paths:
        try:
            ext = os.path.splitext(doc_path)[1].lower()
            if ext == ".pdf":
                loader = PyPDFLoader(doc_path)
            elif ext == ".txt":
                loader = TextLoader(doc_path)
            else:
                logger.warning(f"Unsupported file type: {ext}. Skipping {doc_path}")
                continue
            documents.extend(loader.load())
        except Exception as e:
            logger.error(f"Error loading document {doc_path}: {e}")
            continue

    if not documents:
        logger.warning("No new documents were successfully loaded. Aborting ingestion.")
        return

    # 3. Split documents
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(documents)

    # 4. Add to vector database
    if vectordb is None:
        # Create a new DB if one didn't exist
        vectordb = Chroma.from_documents(
            documents=splits,
            embedding=embeddings,
            persist_directory=CHROMA_DB_PATH
        )
    else:
        # Add new documents to the existing DB
        vectordb.add_documents(documents=splits)

    # The Chroma client now automatically persists on creation/addition
    # vectordb.persist() is not strictly necessary with recent versions but is safe to keep

    logger.info(f"Successfully ingested {len(documents)} new pages, split into {len(splits)} chunks.")
    logger.info(f"Vector database persisted at: {CHROMA_DB_PATH}")
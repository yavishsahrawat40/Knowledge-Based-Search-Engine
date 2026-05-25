import os
import uuid
import logging
import aiofiles
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import List

from ingestion import ingest_documents
from rag_core import initialize_rag_pipeline, is_rag_pipeline_initialized, answer_query

# --- Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

UPLOAD_DIR = "./temp_uploads"
if not os.path.exists(UPLOAD_DIR):
    os.makedirs(UPLOAD_DIR)

# --- FastAPI App Initialization ---
app = FastAPI(
    title="Knowledge Base Search Engine API",
    description="API for ingesting documents and answering questions with RAG.",
    version="1.0.0",
)

@app.on_event("startup")
async def startup_event():
    """Initialize the RAG pipeline on application startup."""
    logger.info("Application starting up...")
    initialize_rag_pipeline()

# --- Pydantic Models for Request/Response ---
class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str
    sources: list

# --- API Endpoints ---
@app.get("/", tags=["Health Check"])
def read_root():
    """Root endpoint to check if the API is running."""
    return {"status": "API is running!"}

@app.post("/ingest", tags=["Document Ingestion"])
async def ingest_files(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files were uploaded.")

    saved_file_paths = []
    for file in files:
        if file.content_type != 'application/pdf':
             logger.warning(f"Invalid file type received: {file.filename} ({file.content_type})")
             raise HTTPException(status_code=400, detail=f"Invalid file type: {file.filename}. Only PDFs are allowed.")
        
        unique_filename = f"{uuid.uuid4()}_{file.filename}"
        file_path = os.path.join(UPLOAD_DIR, unique_filename)
        saved_file_paths.append(file_path)

        try:
            async with aiofiles.open(file_path, "wb") as buffer:
                while chunk := await file.read(1024 * 1024):
                    await buffer.write(chunk)
        except Exception as e:
            logger.error(f"Failed to save file {unique_filename}: {e}")
            raise HTTPException(status_code=500, detail=f"Could not save file: {file.filename}")
    
    logger.info(f"Ingesting {len(saved_file_paths)} files...")
    
    try:
        ingest_documents(saved_file_paths)
    except Exception as e:
        logger.error(f"An error occurred during ingestion: {e}")
        for path in saved_file_paths:
            os.remove(path)
        raise HTTPException(status_code=500, detail=f"An error occurred during ingestion: {e}")

    for path in saved_file_paths:
        os.remove(path)

    logger.info("Ingestion successful.")
    # Re-initialize the pipeline to pick up new documents
    initialize_rag_pipeline(force_reload=True)
    return {"status": "success", "message": f"Successfully ingested {len(saved_file_paths)} file(s)."}

@app.post("/query", tags=["Question Answering"], response_model=QueryResponse)
async def query_knowledge_base(request: QueryRequest):
    """
    Endpoint to ask a question to the knowledge base.
    """
    if not is_rag_pipeline_initialized():
        raise HTTPException(
            status_code=503,
            detail="Knowledge base is not ready. Please ingest one or more PDF documents first.",
        )

    try:
        result = answer_query(request.question)
        return result
    except Exception as e:
        logger.error(f"Error processing query '{request.question}': {e}")
        raise HTTPException(status_code=500, detail=str(e))

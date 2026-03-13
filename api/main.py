import sys
sys.path.insert(0, "/app")

import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Dict
from pinecone import Pinecone

from utils.config import PINECONE_API_KEY, PINECONE_INDEX_NAME, API_HOST, API_PORT
from rag.chain import get_rag_chain

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("api")

app = FastAPI(
    title="Olist RAG API",
    description="Retrieval Augmented Generation over 100K+ Olist customer reviews",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


#  Request 

class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = 5
    filter_category: Optional[str] = None
    filter_min_score: Optional[int] = None

class SourceChunk(BaseModel):
    review_text: str
    category: str
    review_score: int
    order_status: str
    similarity_score: float

class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list
    total_sources: int

class IngestRequest(BaseModel):
    data_path: Optional[str] = "/app/data"
    limit: Optional[int] = None  


# Endpoints 

@app.get("/health")
def health():
    return {"status": "ok", "service": "olist-rag-api"}


@app.get("/stats")
def stats():
    """Return Pinecone index stats."""
    try:
        pc    = Pinecone(api_key=PINECONE_API_KEY)
        index = pc.Index(PINECONE_INDEX_NAME)
        s     = index.describe_index_stats()
        return {
            "total_vectors": s.total_vector_count,
            "index_name":    PINECONE_INDEX_NAME,
            "dimension":     s.dimension,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    """
    Ask a question about Olist customer reviews.
    Returns LLM-generated answer grounded in retrieved reviews.
    """
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    # Build optional Pinecone metadata filter
    filter_dict = {}
    if req.filter_category:
        filter_dict["category"] = {"$eq": req.filter_category}
    if req.filter_min_score:
        filter_dict["review_score"] = {"$gte": req.filter_min_score}

    try:
        chain  = get_rag_chain()
        answer, chunks = chain.generate(
            query=req.question,
            top_k=req.top_k,
            filter_dict=filter_dict if filter_dict else None,
        )

        sources = [
            {
                "review_text":      c["review_text"],
                "category":         c["category"],
                "review_score":     c["review_score"],
                "order_status":     c["order_status"],
                "similarity_score": c["score"],
            }
            for c in chunks
        ]

        return QueryResponse(
            question=req.question,
            answer=answer,
            sources=sources,
            total_sources=len(sources),
        )

    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest")
def ingest(req: IngestRequest):
    """
    Trigger full ingestion + embedding pipeline.
    Reads CSVs from data_path, embeds reviews, upserts to Pinecone.
    """
    try:
        from ingestion.ingest import run_ingestion
        from embeddings.embed import run_embedding_pipeline

        logger.info(f"Starting ingestion from {req.data_path}")
        chunks = run_ingestion(req.data_path)

        if req.limit:
            chunks = chunks[:req.limit]
            logger.info(f"Limited to {req.limit} chunks")

        upserted = run_embedding_pipeline(chunks)

        return {
            "status":   "success",
            "chunks":   len(chunks),
            "upserted": upserted,
        }

    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host=API_HOST, port=API_PORT, reload=False)

import sys
sys.path.insert(0, "/app")

import logging
from utils.config import DATA_PATH
from ingestion.ingest import run_ingestion
from embeddings.embed import run_embedding_pipeline

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("pipeline")


if __name__ == "__main__":
    logger.info("Starting Olist RAG Ingestion Pipeline")

    # Ingest and chunk
    logger.info("Step 1/2 — Ingesting and chunking reviews...")
    chunks = run_ingestion(DATA_PATH)
    logger.info(f" {len(chunks):,} chunks ready for embedding")

    # Embed and upsert to Pinecone
    logger.info("Step 2/2 — Embedding and upserting to Pinecone...")
    upserted = run_embedding_pipeline(chunks)

    logger.info(f"Pipeline complete!")
    logger.info(f"  Chunks processed : {len(chunks):,}")
    logger.info(f"  Vectors upserted : {upserted:,}")

import sys
sys.path.insert(0, "/app")

import logging
import time
from typing import List, Dict
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
from utils.config import (
    PINECONE_API_KEY, PINECONE_INDEX_NAME,
    EMBEDDING_MODEL, EMBEDDING_DIMENSION,
    BATCH_SIZE, HF_TOKEN
)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("embeddings")


def init_pinecone() -> Pinecone:
    logger.info("Initializing Pinecone...")
    pc = Pinecone(api_key=PINECONE_API_KEY)

    existing = [idx.name for idx in pc.list_indexes()]

    if PINECONE_INDEX_NAME not in existing:
        logger.info(f"Creating Pinecone index '{PINECONE_INDEX_NAME}'...")
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
        while not pc.describe_index(PINECONE_INDEX_NAME).status["ready"]:
            logger.info("Waiting for index to be ready...")
            time.sleep(2)
        logger.info("Index ready")
    else:
        logger.info(f"Index '{PINECONE_INDEX_NAME}' already exists")

    return pc


def load_embedding_model() -> SentenceTransformer:
    logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)
    logger.info("Model loaded")
    return model


def embed_and_upsert(chunks: List[Dict], model: SentenceTransformer, pc: Pinecone):

    index = pc.Index(PINECONE_INDEX_NAME)
    total = len(chunks)
    upserted = 0

    logger.info(f"Embedding and upserting {total:,} chunks in batches of {BATCH_SIZE}...")

    for i in range(0, total, BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]

        # Encode batch
        texts  = [c["text"] for c in batch]
        vectors = model.encode(texts, show_progress_bar=False)

        # Build Pinecone upsert payload
        upsert_data = []
        for chunk, vector in zip(batch, vectors):
            upsert_data.append({
                "id":       chunk["id"],
                "values":   vector.tolist(),
                "metadata": chunk["metadata"],
            })

        # Upsert to Pinecone
        index.upsert(vectors=upsert_data)
        upserted += len(batch)

        if upserted % 500 == 0 or upserted == total:
            logger.info(f"Upserted {upserted:,}/{total:,} vectors")

    # Final index stats
    stats = index.describe_index_stats()
    logger.info(f"Pinecone index stats: {stats.total_vector_count:,} total vectors")
    return upserted


def run_embedding_pipeline(chunks: List[Dict]) -> int:
    pc     = init_pinecone()
    model  = load_embedding_model()
    count  = embed_and_upsert(chunks, model, pc)
    return count


if __name__ == "__main__":
    from utils.config import DATA_PATH
    from ingestion.ingest import run_ingestion

    chunks  = run_ingestion(DATA_PATH)
    upserted = run_embedding_pipeline(chunks)
    logger.info(f"Pipeline complete — {upserted:,} vectors in Pinecone")

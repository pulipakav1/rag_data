# Olist Review Intelligence — RAG Data Platform

An end-to-end Retrieval Augmented Generation (RAG) pipeline built on 100,000+ real Brazilian e-commerce customer reviews. Combines a production data engineering pipeline with LLM-powered Q&A to extract business insights from unstructured review text.

## Architecture

```
Olist Reviews CSV (100K+ reviews)
            ↓
    [Ingestion Pipeline]
    Clean, enrich with product metadata
    Build structured text chunks
            ↓
    [HuggingFace Embeddings]
    sentence-transformers/all-MiniLM-L6-v2
    384-dimension dense vectors
            ↓
    [Pinecone Vector DB]
    Semantic similarity search
    Metadata filtering by category/score
            ↓
    [LangChain RAG Chain]
    Retrieve top-k similar reviews
    Ground LLM answer in real data
            ↓
    [Claude LLM]
    Generate business insights
            ↓
    [FastAPI + Streamlit]
    REST API + Chat UI
```

## Tech Stack

| Component | Technology |
|---|---|
| Embeddings | HuggingFace sentence-transformers |
| Vector DB | Pinecone |
| LLM | Anthropic Claude |
| API | FastAPI |
| Dashboard | Streamlit |
| Containerization | Docker Compose |
| Language | Python 3.11 |

## Features

- **Semantic search** — finds relevant reviews by meaning, not keyword matching
- **Metadata filtering** — filter by product category or minimum review score
- **Grounded answers** — LLM answers cite specific retrieved reviews
- **Chat interface** — conversational Q&A with source visibility
- **REST API** — `/query`, `/ingest`, `/stats`, `/health` endpoints

## Quick Start

### Prerequisites
- Docker and Docker Compose
- Pinecone account (free tier)
- Anthropic API key
- Olist dataset CSVs

### Setup

```bash
# 1. Clone the repo
git clone https://github.com/yourusername/olist-rag
cd olist-rag

# 2. Add Olist CSVs to data/ folder
mkdir data
# Copy CSVs into data/

# 3. Configure environment
cp .env.example .env
# Fill in API keys in .env

# 4. Run ingestion pipeline (one-time)
docker-compose run ingest

# 5. Start API + Dashboard
docker-compose up api dashboard

# 6. Open dashboard
# http://localhost:8502
```

## Example Questions

- "What are customers saying about late deliveries?"
- "Which product categories have the most complaints?"
- "Why are customers giving 1-star reviews?"
- "What do customers love about electronics products?"
- "What are common issues with furniture orders?"

## API Endpoints

```
POST /query   — ask a question, get RAG answer + sources
POST /ingest  — trigger ingestion + embedding pipeline
GET  /stats   — Pinecone index stats
GET  /health  — health check
```

## Project Structure

```
olist-rag/
├── ingestion/
│   ├── ingest.py              ← clean, enrich, chunk reviews
│   └── ingest_and_embed.py   ← standalone pipeline runner
├── embeddings/
│   └── embed.py              ← HuggingFace encode + Pinecone upsert
├── rag/
│   └── chain.py              ← retrieval + LLM generation
├── api/
│   └── main.py               ← FastAPI endpoints
├── dashboard/
│   └── app.py                ← Streamlit chat UI
├── utils/
│   └── config.py             ← shared config
├── Dockerfile.pipeline
├── docker-compose.yml
└── requirements.txt
```

## Skills Demonstrated

- End-to-end RAG pipeline design and implementation
- Vector embeddings with HuggingFace sentence-transformers
- Pinecone vector database indexing and semantic retrieval
- LLM prompt engineering for grounded answer generation
- FastAPI REST API with Pydantic validation
- Streamlit interactive chat interface
- Docker Compose multi-service orchestration
- Metadata filtering for targeted retrieval

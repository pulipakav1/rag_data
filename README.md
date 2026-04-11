# Olist Review Intelligence — RAG Data Platform

<p align="center">
  <img src="https://img.shields.io/badge/Claude-Anthropic-412991?style=flat-square&logo=anthropic&logoColor=white"/>
  <img src="https://img.shields.io/badge/Pinecone-Vector%20DB-000000?style=flat-square&logo=pinecone&logoColor=white"/>
  <img src="https://img.shields.io/badge/HuggingFace-Embeddings-FFD21E?style=flat-square&logo=huggingface&logoColor=black"/>
  <img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white"/>
  <img src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white"/>
  <img src="https://img.shields.io/badge/Reviews-100K+-blue?style=flat-square"/>
</p>

> End-to-end RAG pipeline over **100K+ real Brazilian e-commerce
> reviews** — semantic search via Pinecone + HuggingFace embeddings,
> grounded answers from Claude, and metadata filtering by category
> and score. Business users query customer sentiment in plain
> English — no SQL required.

---

## Why RAG Over Keyword Search?

Traditional keyword search over 100K reviews breaks down fast —
it can't handle synonyms, intent, or nuance. A search for
"slow shipping" won't find reviews that say "waited three weeks."

This platform replaces keyword search with **semantic retrieval**:
embed all reviews once, query with natural language, get answers
grounded in real customer data with source citations.

---

## Architecture

```
Olist Reviews CSV (100K+ reviews)
            │
            ▼
┌───────────────────────────────┐
│      Ingestion Pipeline       │
│  Clean · Enrich with metadata │
│  Build structured text chunks │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│     HuggingFace Embeddings    │
│  sentence-transformers        │
│  all-MiniLM-L6-v2             │
│  384-dimension dense vectors  │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│       Pinecone Vector DB      │
│  Semantic similarity search   │
│  Metadata filtering by        │
│  category / score             │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│      LangChain RAG Chain      │
│  Retrieve top-k reviews       │
│  Ground LLM answer in         │
│  real customer data           │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│         Claude LLM            │
│  Generate business insights   │
│  with source citations        │
└───────────────┬───────────────┘
                │
                ▼
┌───────────────────────────────┐
│     FastAPI + Streamlit       │
│  REST API · Chat UI           │
└───────────────────────────────┘
```

---

## What It Does

| Capability | Detail |
|---|---|
| **Semantic Search** | Finds relevant reviews by meaning, not keywords |
| **Metadata Filtering** | Filter by product category or minimum review score |
| **Grounded Answers** | Claude answers cite specific retrieved reviews |
| **Chat Interface** | Conversational Q&A with source visibility |
| **REST API** | `/query` · `/ingest` · `/stats` · `/health` |

---

## Stack

| Component | Technology |
|---|---|
| Embeddings | HuggingFace `sentence-transformers/all-MiniLM-L6-v2` |
| Vector DB | Pinecone |
| LLM | Anthropic Claude |
| Orchestration | LangChain RAG chain |
| API | FastAPI + Pydantic |
| Dashboard | Streamlit |
| Containerization | Docker Compose |
| Language | Python 3.11 |

---

## Example Queries

```
"What are customers saying about late deliveries?"
"Which product categories have the most complaints?"
"Why are customers giving 1-star reviews?"
"What do customers love about electronics products?"
"What are common issues with furniture orders?"
```

---

## Quick Start

### Prerequisites
- Docker and Docker Compose
- Pinecone account (free tier works)
- Anthropic API key
- Olist dataset CSVs

### Setup

```bash
git clone https://github.com/pulipakav1/rag_data.git
cd rag_data

# Add Olist CSVs to data/
mkdir data
# Copy CSVs into data/

# Configure environment
cp .env.example .env
# Fill in PINECONE_API_KEY and ANTHROPIC_API_KEY in .env

# Run ingestion pipeline (one-time)
docker-compose run ingest

# Start API + Dashboard
docker-compose up api dashboard
```

Open **http://localhost:8502**

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/query` | Ask a question — returns RAG answer + source reviews |
| `POST` | `/ingest` | Trigger ingestion + embedding pipeline |
| `GET` | `/stats` | Pinecone index stats |
| `GET` | `/health` | Health check |

### Example request

```bash
POST /query
{
  "question": "What are customers saying about late deliveries?",
  "top_k": 5,
  "filter": {"category": "electronics"}
}
```

---

## Project Structure

```
olist-rag/
├── ingestion/
│   ├── ingest.py              # Clean, enrich, chunk reviews
│   └── ingest_and_embed.py    # Standalone pipeline runner
├── embeddings/
│   └── embed.py               # HuggingFace encode + Pinecone upsert
├── rag/
│   └── chain.py               # Retrieval + LLM generation
├── api/
│   └── main.py                # FastAPI endpoints
├── dashboard/
│   └── app.py                 # Streamlit chat UI
├── utils/
│   └── config.py              # Shared config
├── Dockerfile.pipeline
├── docker-compose.yml
└── requirements.txt
```

---

## What Makes This Different

Most RAG demos use toy datasets with 10 documents. This one:

- **100K+ real reviews** — production-scale ingestion pipeline,
  not a tutorial example
- **Metadata filtering** — retrieval is targeted by category
  and score, not just semantic similarity
- **Grounded answers** — Claude is constrained to answer
  only from retrieved reviews, reducing hallucination
- **End-to-end Docker Compose** — ingest, API, and UI
  are all separate services, mirroring a real deployment
- **Real business questions** — designed around actual
  e-commerce analytics use cases, not generic Q&A

---

## License

MIT — use and modify freely.

---

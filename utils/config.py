import os

# Paths
DATA_PATH       = os.getenv("DATA_PATH", "/app/data")
REVIEWS_FILE    = "olist_order_reviews_dataset.csv"
PRODUCTS_FILE   = "olist_products_dataset.csv"
ORDERS_FILE     = "olist_orders_dataset.csv"
CATEGORY_FILE   = "product_category_name_translation.csv"

# Pinecone
PINECONE_API_KEY    = os.getenv("PINECONE_API_KEY", "")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "olist-reviews")

#  HuggingFace 
HF_TOKEN            = os.getenv("HF_TOKEN", "")
EMBEDDING_MODEL     = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# LLM 
ANTHROPIC_API_KEY   = os.getenv("ANTHROPIC_API_KEY", "")
LLM_MODEL           = "claude-3-haiku-20240307"

# Chunking 
CHUNK_SIZE          = 512
CHUNK_OVERLAP       = 50
BATCH_SIZE          = 100

# API 
API_HOST            = "0.0.0.0"
API_PORT            = 8000

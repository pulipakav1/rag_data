import os
import sys
sys.path.insert(0, "/app")

import pandas as pd
import logging
from typing import List, Dict

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ingestion")


def load_and_enrich(data_path: str) -> pd.DataFrame:
    logger.info("Loading Olist datasets...")

    reviews = pd.read_csv(os.path.join(data_path, "olist_order_reviews_dataset.csv"))
    orders  = pd.read_csv(os.path.join(data_path, "olist_orders_dataset.csv"))
    items   = pd.read_csv(os.path.join(data_path, "olist_order_items_dataset.csv"))
    products = pd.read_csv(os.path.join(data_path, "olist_products_dataset.csv"))
    category = pd.read_csv(os.path.join(data_path, "product_category_name_translation.csv"))

    # Translate product categories to English
    products = products.merge(category, on="product_category_name", how="left")
    products["category"] = products["product_category_name_english"].fillna(
        products["product_category_name"]
    )

    df = (
        reviews
        .merge(orders[["order_id", "order_status"]], on="order_id", how="left")
        .merge(items[["order_id", "product_id"]].drop_duplicates("order_id"),
               on="order_id", how="left")
        .merge(products[["product_id", "category"]], on="product_id", how="left")
    )

    df = df[df["review_comment_message"].notna()].copy()
    df["review_score"] = pd.to_numeric(df["review_score"], errors="coerce")
    df = df[df["review_score"].notna()]
    df["category"] = df["category"].fillna("unknown")

    logger.info(f"Loaded {len(df):,} reviews with comment text")
    return df


def build_chunks(df: pd.DataFrame) -> List[Dict]:
    
    chunks = []

    for _, row in df.iterrows():
        review_text = str(row["review_comment_message"]).strip()
        if len(review_text) < 10:
            continue

        # Build rich text for embedding
        text = (
            f"Product Category: {row['category']}\n"
            f"Review Score: {int(row['review_score'])} out of 5\n"
            f"Order Status: {row.get('order_status', 'unknown')}\n"
            f"Customer Review: {review_text}"
        )

        metadata = {
            "review_id":    str(row.get("review_id", "")),
            "order_id":     str(row.get("order_id", "")),
            "product_id":   str(row.get("product_id", "")),
            "category":     str(row["category"]),
            "review_score": int(row["review_score"]),
            "order_status": str(row.get("order_status", "unknown")),
            "review_text":  review_text[:500],  # truncate for metadata limit
            "text":         text[:1000],
        }

        chunks.append({
            "id":       f"review_{row.get('review_id', len(chunks))}",
            "text":     text,
            "metadata": metadata,
        })

    logger.info(f"Built {len(chunks):,} chunks from reviews")
    return chunks


def run_ingestion(data_path: str) -> List[Dict]:
    df     = load_and_enrich(data_path)
    chunks = build_chunks(df)
    return chunks


if __name__ == "__main__":
    from utils.config import DATA_PATH
    chunks = run_ingestion(DATA_PATH)
    logger.info(f"Sample chunk:\n{chunks[0]['text'][:300]}")

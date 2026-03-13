import sys
sys.path.insert(0, "/app")

import logging
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
import anthropic

from utils.config import (
    PINECONE_API_KEY, PINECONE_INDEX_NAME,
    EMBEDDING_MODEL, ANTHROPIC_API_KEY, LLM_MODEL
)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("rag")


class OlistRAGChain:
    """
    End-to-end RAG chain for Olist e-commerce review Q&A.
    Retrieves semantically similar reviews from Pinecone
    and uses Claude to generate grounded answers.
    """

    def __init__(self):
        logger.info("Initializing RAG chain...")
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        self.pc    = Pinecone(api_key=PINECONE_API_KEY)
        self.index = self.pc.Index(PINECONE_INDEX_NAME)
        self.llm   = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        logger.info("RAG chain ready")

    def retrieve(self, query: str, top_k: int = 5,
                 filter_dict: Dict = None) -> List[Dict]:
        """
        Embed query and retrieve top-k matching reviews from Pinecone.
        Optionally filter by category or review_score.
        """
        query_vector = self.embedding_model.encode(query).tolist()

        results = self.index.query(
            vector=query_vector,
            top_k=top_k,
            include_metadata=True,
            filter=filter_dict,
        )

        retrieved = []
        for match in results.matches:
            retrieved.append({
                "score":        round(match.score, 4),
                "review_text":  match.metadata.get("review_text", ""),
                "category":     match.metadata.get("category", ""),
                "review_score": match.metadata.get("review_score", ""),
                "order_status": match.metadata.get("order_status", ""),
                "review_id":    match.metadata.get("review_id", ""),
            })

        logger.info(f"Retrieved {len(retrieved)} chunks for query: '{query[:60]}'")
        return retrieved

    def build_prompt(self, query: str, context_chunks: List[Dict]) -> str:
        """Build RAG prompt with retrieved review context."""
        context_text = ""
        for i, chunk in enumerate(context_chunks, 1):
            context_text += (
                f"\n--- Review {i} ---\n"
                f"Category: {chunk['category']}\n"
                f"Score: {chunk['review_score']}/5\n"
                f"Status: {chunk['order_status']}\n"
                f"Review: {chunk['review_text']}\n"
            )

        prompt = f"""You are an analyst for Olist, a Brazilian e-commerce platform.
Answer the question below using ONLY the customer reviews provided as context.
Be specific, cite review details, and highlight patterns across multiple reviews.
If the context doesn't contain enough information, say so clearly.

CUSTOMER REVIEWS CONTEXT:
{context_text}

QUESTION: {query}

ANSWER:"""
        return prompt

    def generate(self, query: str, top_k: int = 5,
                 filter_dict: Dict = None) -> Tuple[str, List[Dict]]:
        """
        Full RAG pipeline:
        1. Retrieve relevant reviews
        2. Build grounded prompt
        3. Generate answer with Claude
        Returns (answer, retrieved_chunks)
        """
        #  Retrieve
        chunks = self.retrieve(query, top_k=top_k, filter_dict=filter_dict)

        if not chunks:
            return "No relevant reviews found for this query.", []

        #  Build prompt
        prompt = self.build_prompt(query, chunks)

        #  Generate
        response = self.llm.messages.create(
            model=LLM_MODEL,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}]
        )

        answer = response.content[0].text
        logger.info(f"Generated answer ({len(answer)} chars)")
        return answer, chunks


# Singleton for API reuse 
_chain = None

def get_rag_chain() -> OlistRAGChain:
    global _chain
    if _chain is None:
        _chain = OlistRAGChain()
    return _chain


if __name__ == "__main__":
    chain = OlistRAGChain()
    answer, chunks = chain.generate(
        "What are customers saying about late deliveries?"
    )
    print("ANSWER:")
    print(answer)
    print("\nSOURCES:")
    for c in chunks:
        print(f"  [{c['review_score']}/5] {c['category']} — {c['review_text'][:100]}")

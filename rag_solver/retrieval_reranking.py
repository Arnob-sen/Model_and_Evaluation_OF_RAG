"""
Retrieval and Reranking Module
Handles document retrieval using bi-encoder and reranking using cross-encoder.
"""

import numpy as np
import faiss
from typing import List, Tuple
from sentence_transformers import SentenceTransformer, CrossEncoder


class RetrievalReranking:
    """
    Handles retrieval and reranking of documents from corpus.
    Uses bi-encoder for initial retrieval and cross-encoder for reranking.
    """

    def __init__(
        self,
        corpus: List[str],
        bi_encoder_model: str = "all-MiniLM-L6-v2",
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        initial_retrieve_k: int = 20,
        rerank_k: int = 5,
    ):
        """
        Initialize retrieval and reranking components.

        Args:
            corpus: List of documents to search from
            bi_encoder_model: Model name for bi-encoder (sentence transformer)
            reranker_model: Model name for cross-encoder reranker
            initial_retrieve_k: Number of candidates to retrieve initially
            rerank_k: Number of top documents after reranking
        """
        self.corpus = corpus
        self.initial_retrieve_k = initial_retrieve_k
        self.rerank_k = rerank_k

        # Initialize bi-encoder for retrieval
        self.bi_encoder = SentenceTransformer(bi_encoder_model)
        corpus_embeddings = self.bi_encoder.encode(corpus, normalize_embeddings=True)
        
        # Build FAISS index
        self.index = faiss.IndexFlatIP(corpus_embeddings.shape[1])
        self.index.add(corpus_embeddings.astype(np.float32))

        # Initialize cross-encoder for reranking
        self.reranker = CrossEncoder(reranker_model, max_length=512)

    def retrieve_and_rerank(self, query: str, k: int | None = None) -> Tuple[str, List[str]]:
        """
        Retrieve and rerank documents for a given query.

        Args:
            query: Query string
            k: Optional override for initial retrieve k (defaults to self.initial_retrieve_k)

        Returns:
            Tuple of (concatenated context string, list of selected documents)
        """
        k = k or self.initial_retrieve_k
        
        # Step 1: Bi-encoder retrieval
        query_vec = self.bi_encoder.encode([query], normalize_embeddings=True).astype(np.float32)
        scores, indices = self.index.search(query_vec, k * 2)
        candidates = [self.corpus[i] for i in indices[0]]

        # Step 2: Cross-encoder reranking
        if len(candidates) <= self.rerank_k:
            selected = candidates
        else:
            pairs = [[query, doc] for doc in candidates]
            rerank_scores = self.reranker.predict(pairs)
            top_indices = np.argsort(rerank_scores)[-self.rerank_k:][::-1]
            selected = [candidates[i] for i in top_indices]

        # Return concatenated context and list of documents
        context_str = "\n\n".join(selected)
        return context_str, selected


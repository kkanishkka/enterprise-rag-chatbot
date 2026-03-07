"""
Cross-Encoder Reranker (Production-style RAG component)

Model: cross-encoder/ms-marco-MiniLM-L-6-v2

What it does:
- Takes (query, chunk_text) pairs
- Outputs a relevance score
- We sort chunks by score (descending)
"""

from typing import List, Dict, Any, Optional

class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self.model = None

    def _lazy_load(self) -> bool:
        """Load model only when first used (faster startup)."""
        if self.model is not None:
            return True
        try:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(self.model_name)
            print(f"[Reranker] Loaded CrossEncoder: {self.model_name}")
            return True
        except Exception as e:
            print(f"[Reranker] Failed to load CrossEncoder ({self.model_name}): {e}")
            self.model = None
            return False

    def rerank(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        top_n: int = 10,
        text_key: str = "text",
        max_chars: int = 1200,
    ) -> List[Dict[str, Any]]:
        """
        Rerank chunks by relevance to the query.
        Returns top_n chunks (or fewer if input smaller).

        max_chars: we truncate chunk text to keep reranking fast.
        """
        if not chunks:
            return []

        if not self._lazy_load():
            # If model can't load, return original order (safe fallback)
            return chunks[:top_n]

        # Build (query, text) pairs
        pairs = []
        for ch in chunks:
            txt = (ch.get(text_key) or "")
            if len(txt) > max_chars:
                txt = txt[:max_chars]
            pairs.append((query, txt))

        try:
            scores = self.model.predict(pairs)  # higher = more relevant
        except Exception as e:
            print(f"[Reranker] predict() failed: {e}")
            return chunks[:top_n]

        # Attach scores
        scored = []
        for ch, sc in zip(chunks, scores):
            ch2 = dict(ch)
            ch2["rerank_score"] = float(sc)
            scored.append(ch2)

        # Sort descending by rerank_score
        scored.sort(key=lambda x: x.get("rerank_score", -1e9), reverse=True)
        return scored[:top_n]
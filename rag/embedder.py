"""
Embedding wrapper for local SentenceTransformers with optional
Hugging Face Inference API fallback.

WHY THIS VERSION IS BETTER:
- Local embeddings are much faster and more stable for offline ingestion
- Batch encoding is supported
- HF API is used only as fallback
- Output is always a single 1D vector per text for ChromaDB
"""

import time
from typing import List, Optional

import numpy as np
import requests

from .config import Config

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None


class HFEmbedder:
    """
    Embedding wrapper with:
    1. Local SentenceTransformer (preferred)
    2. HF Inference API fallback
    """

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or getattr(
            Config,
            "HF_EMBEDDING_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2",
        )

        self.api_url = (
            f"https://router.huggingface.co/hf-inference/models/"
            f"{self.model_name}/pipeline/feature-extraction"
        )

        self.headers = {
            "Authorization": f"Bearer {getattr(Config, 'HF_API_TOKEN', '')}",
            "Content-Type": "application/json",
        }

        self.max_retries = 3
        self.retry_delay = 2
        self.batch_size = 32

        self.local_model = None
        self.use_local = False

        print(f"[Embedder] Using embedding model: {self.model_name}")
        print(f"[Embedder] HF endpoint: {self.api_url}")

        self._initialize_local_model()

    # ------------------------------------------------------------------
    # INITIALIZATION
    # ------------------------------------------------------------------

    def _initialize_local_model(self):
        """Try to initialize local SentenceTransformer model."""
        if SentenceTransformer is None:
            print("[Embedder] sentence-transformers not installed. Local embeddings unavailable.")
            return

        try:
            print("[Embedder] Loading local SentenceTransformer model...")
            self.local_model = SentenceTransformer(self.model_name)
            self.use_local = True
            print("[Embedder] Local embedding model loaded successfully.")
        except Exception as e:
            self.local_model = None
            self.use_local = False
            print(f"[Embedder] Failed to load local model, will use HF fallback: {e}")

    # ------------------------------------------------------------------
    # HF RESPONSE PROCESSING
    # ------------------------------------------------------------------

    def _flatten_hf_output(self, result) -> Optional[List[float]]:
        """
        HF feature-extraction may return:
        - (1, seq_len, dim)
        - (seq_len, dim)
        - (1, dim)
        - (dim,)
        Convert all to 1D vector using mean pooling when needed.
        """
        try:
            arr = np.array(result, dtype="float32")

            if arr.ndim == 3:
                # (1, seq_len, dim) -> mean over seq_len -> (dim,)
                arr = arr.mean(axis=1)[0]
            elif arr.ndim == 2:
                # (seq_len, dim) or (1, dim)
                if arr.shape[0] == 1:
                    arr = arr[0]
                else:
                    arr = arr.mean(axis=0)
            elif arr.ndim == 1:
                pass
            else:
                print(f"[Embedder] Unexpected embedding array shape: {arr.shape}")
                return None

            return arr.tolist()

        except Exception as e:
            print(f"[Embedder] Error flattening HF output: {e}")
            return None

    # ------------------------------------------------------------------
    # HF API CALLS
    # ------------------------------------------------------------------

    def _make_hf_request(self, text: str) -> Optional[List[float]]:
        """Call HF feature-extraction API for a single text."""
        if not getattr(Config, "HF_API_TOKEN", None):
            print("[Embedder] HF_API_TOKEN not set. Cannot call HF API.")
            return None

        payload = {"inputs": [text]}

        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    self.api_url,
                    headers=self.headers,
                    json=payload,
                    timeout=(10, 60),
                )

                if response.status_code == 200:
                    result = response.json()
                    emb = self._flatten_hf_output(result)
                    if emb is None:
                        print(f"[Embedder] Unexpected HF response format: {type(result)}")
                    return emb

                if response.status_code == 429:
                    print(f"[Embedder] HF rate limited, retrying in {self.retry_delay}s...")
                    time.sleep(self.retry_delay)
                    continue

                print(f"[Embedder] HF API error {response.status_code}: {response.text}")
                return None

            except requests.exceptions.Timeout:
                print("[Embedder] HF request timed out.")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    return None

            except requests.exceptions.SSLError as e:
                print(f"[Embedder] HF SSL error: {e}")
                return None

            except requests.exceptions.RequestException as e:
                print(f"[Embedder] HF request error: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    return None

        return None

    # ------------------------------------------------------------------
    # LOCAL EMBEDDINGS
    # ------------------------------------------------------------------

    def _embed_text_local(self, text: str) -> Optional[List[float]]:
        """Embed a single text locally."""
        if not self.local_model:
            return None

        try:
            emb = self.local_model.encode(
                text,
                convert_to_numpy=True,
                normalize_embeddings=False,
            )
            return emb.tolist()
        except Exception as e:
            print(f"[Embedder] Local single-text embedding failed: {e}")
            return None

    def _embed_texts_local(self, texts: List[str]) -> List[Optional[List[float]]]:
        """Embed multiple texts locally in batches."""
        if not self.local_model:
            return [None] * len(texts)

        try:
            embeddings = self.local_model.encode(
                texts,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=False,
                show_progress_bar=True,
            )
            return [emb.tolist() for emb in embeddings]
        except Exception as e:
            print(f"[Embedder] Local batch embedding failed: {e}")
            return [None] * len(texts)

    # ------------------------------------------------------------------
    # PUBLIC API
    # ------------------------------------------------------------------

    def embed_text(self, text: str) -> Optional[List[float]]:
        """Embed a single text. Prefer local; fallback to HF."""
        if not text or not text.strip():
            return None

        # Prefer local embeddings
        if self.use_local:
            emb = self._embed_text_local(text)
            if emb is not None:
                return emb

        # Fallback to HF API
        return self._make_hf_request(text)

    def embed_texts(self, texts: List[str]) -> List[Optional[List[float]]]:
        """
        Embed multiple texts.
        Prefer local batch embedding for speed.
        Fallback to HF one-by-one only if local unavailable.
        """
        if not texts:
            return []

        # Prefer local batch embedding
        if self.use_local:
            embeddings = self._embed_texts_local(texts)

            # If local succeeded for most/all, return
            if any(emb is not None for emb in embeddings):
                return embeddings

            print("[Embedder] Local batch embedding returned empty results, switching to HF fallback.")

        # HF fallback: one-by-one
        embeddings: List[Optional[List[float]]] = []
        for idx, text in enumerate(texts):
            emb = self._make_hf_request(text)
            if emb is None:
                print(f"[Embedder] Skipping text index {idx}: embedding failed")
            embeddings.append(emb)

        return embeddings

    def embed_chunks(self, chunks: List[dict]) -> List[dict]:
        """Add embeddings to chunks in-place."""
        if not chunks:
            return chunks

        texts = [chunk.get("text", "") for chunk in chunks]
        embeddings = self.embed_texts(texts)

        for chunk, emb in zip(chunks, embeddings):
            chunk["embedding"] = emb

        return chunks

    def test_connection(self) -> bool:
        """
        Test embedding pipeline.
        Checks local model first; if unavailable, tests HF API.
        """
        test_text = "This is a test sentence."

        if self.use_local:
            emb = self._embed_text_local(test_text)
            ok = emb is not None and len(emb) > 0
            print(f"[Embedder] Local embedding connection: {'OK' if ok else 'FAILED'}")
            if ok:
                print(f"[Embedder] Embedding dimension: {len(emb)}")
            return ok

        emb = self._make_hf_request(test_text)
        ok = emb is not None and len(emb) > 0
        print(f"[Embedder] HF embedding API connection: {'OK' if ok else 'FAILED'}")
        if ok:
            print(f"[Embedder] Embedding dimension: {len(emb)}")
        return ok
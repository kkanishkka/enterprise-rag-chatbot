"""
Embedding wrapper using Hugging Face Inference Router (feature-extraction)
"""
import requests
from typing import List, Optional
import time
import numpy as np

from .config import Config


class HFEmbedder:
    """Embedding wrapper using Hugging Face feature-extraction API (no mock)"""
    
    def __init__(self, model_name: Optional[str] = None):
        # Example: "sentence-transformers/all-MiniLM-L6-v2"
        self.model_name = model_name or getattr(
            Config,
            "HF_EMBEDDING_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2",
        )

        # ✅ Correct HF router URL for embeddings (feature-extraction pipeline)
        # Docs / discussions confirm this pattern:
        # https://router.huggingface.co/hf-inference/models/{MODEL}/pipeline/feature-extraction
        self.api_url = (
            f"https://router.huggingface.co/hf-inference/models/"
            f"{self.model_name}/pipeline/feature-extraction"
        )

        self.headers = {
            "Authorization": f"Bearer {Config.HF_API_TOKEN}",
            "Content-Type": "application/json",
        }
        self.max_retries = 3
        self.retry_delay = 1

        print(f"[Embedder] Using embedding model: {self.model_name}")
        print(f"[Embedder] HF endpoint: {self.api_url}")

    # ---------- INTERNAL: call HF feature-extraction ----------

    def _make_request(self, text: str) -> Optional[List[float]]:
        """Call Hugging Face feature-extraction API and return a 1D embedding."""
        if not Config.HF_API_TOKEN:
            print("[Embedder] HF_API_TOKEN not set. Cannot call HF API.")
            return None

        # HF expects a LIST of inputs for feature-extraction
        payload = {"inputs": [text]}

        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    self.api_url,
                    headers=self.headers,
                    json=payload,
                    timeout=30,
                )

                if response.status_code == 200:
                    result = response.json()
                    embedding = self._flatten_hf_output(result)
                    if embedding:
                        return embedding
                    print(f"[Embedder] Unexpected HF response format: {result}")
                    return None

                elif response.status_code == 429:
                    print(
                        f"[Embedder] HF rate limited, retrying in "
                        f"{self.retry_delay} seconds..."
                    )
                    time.sleep(self.retry_delay)
                    continue

                else:
                    # 401/403 → token/permissions, 404 → wrong URL/model
                    print(
                        f"[Embedder] HF API error {response.status_code}: "
                        f"{response.text}"
                    )
                    return None

            except requests.exceptions.RequestException as e:
                print(f"[Embedder] HF request error: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    return None

        return None

    def _flatten_hf_output(self, result) -> Optional[List[float]]:
        """
        HF feature-extraction returns nested lists, e.g.:
        [[[-0.06, 0.01, ...]]] or [[-0.06, 0.01, ...]]
        This flattens / averages to one 1D vector.
        """
        try:
            arr = np.array(result, dtype="float32")
            # Common shapes:
            # (1, seq_len, dim) or (1, dim) or (dim,)
            if arr.ndim == 3:
                # (1, seq_len, dim) -> average over seq_len, then take row
                arr = arr.mean(axis=1)[0]
            elif arr.ndim == 2:
                # (1, dim) -> take row 0
                arr = arr[0]
            elif arr.ndim == 1:
                # already 1D
                pass
            else:
                print(f"[Embedder] Unexpected embedding array shape: {arr.shape}")
                return None

            return arr.tolist()
        except Exception as e:
            print(f"[Embedder] Error flattening HF output: {e}")
            return None

    # ---------- PUBLIC METHODS ----------

    def embed_text(self, text: str) -> Optional[list]:
        """
        Embed a single text string. Returns a vector or None on failure.
        """
        if not text or not text.strip():
            return None

        payload = {
            "inputs": text,
            "parameters": {"truncate": True},
        }

        try:
            response = requests.post(
                self.api_url,
                headers=self.headers,
                json=payload,
                timeout=30,
            )
            response.raise_for_status()
            data = response.json()

            # HF inference returns either [vector] or [[vector]]
            if isinstance(data, list) and isinstance(data[0], list):
                return data[0]
            elif isinstance(data, list):
                return data
            else:
                print(f"[Embedder] Unexpected HF response format: {data}")
                return None

        except Exception as e:
            print(f"[Embedder] HF request error: {e}")
            # 👇 IMPORTANT: pehle yahan RuntimeError raise hota tha, ab sirf None return karenge
            return None

    def embed_texts(self, texts: list) -> list:
        """
        Embed multiple texts. Returns list of vectors (or None for failures).
        """
        embeddings = []
        for idx, text in enumerate(texts):
            emb = self.embed_text(text)
            if emb is None:
                print(f"[Embedder] Skipping text index {idx}: embedding failed")
            embeddings.append(emb)
        return embeddings

    def embed_chunks(self, chunks: List[dict]) -> List[dict]:
        """Add embeddings to chunks."""
        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.embed_texts(texts)

        for chunk, embedding in zip(chunks, embeddings):
            chunk["embedding"] = embedding

        return chunks

    def test_connection(self) -> bool:
        """Test if REAL HF feature-extraction API is working."""
        try:
            test_text = "This is a test sentence."
            emb = self._make_request(test_text)
            if emb is not None and len(emb) > 0:
                print("[Embedder] Real HF embedding API connection: OK")
                return True
            print("[Embedder] Real HF embedding API connection: FAILED")
            return False
        except Exception as e:
            print(f"[Embedder] Test connection error: {e}")
            return False
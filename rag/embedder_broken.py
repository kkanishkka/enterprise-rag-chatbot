"""
HuggingFace embedding wrapper
"""
import requests
import json
from typing import List, Optional
import time

from .config import Config


class HFEmbedder:
    """HuggingFace Inference API embedding wrapper"""
    
    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or Config.HF_EMBEDDING_MODEL
        # Use new router endpoint with task parameter
        self.api_url = f"https://router.huggingface.co/hf-inference/models/{self.model_name}"
        self.headers = Config.get_hf_headers()
        self.max_retries = 3
        self.retry_delay = 1

    def _make_request(self, text: str) -> Optional[List[float]]:
        """Make API request with retry logic"""
        payload = {"inputs": {"sentences": [text]}}
        
        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    self.api_url,
                    headers=self.headers,
                    json=payload,
                    timeout=30
                )
                
                if response.status_code == 200:
                    result = response.json()
                    # Handle different response formats
                    if isinstance(result, list) and len(result) > 0:
                        return result[0]  # Direct embedding
                    elif isinstance(result, dict) and 'embeddings' in result:
                        return result['embeddings'][0]
                    
                    print(f"[Embedder] Unexpected response format: {result}")
                    return None
                
                elif response.status_code == 429:
                    print(f"[Embedder] Rate limited, retrying in {self.retry_delay} seconds...")
                    time.sleep(self.retry_delay)
                    continue
                
                elif response.status_code == 503:
                    print(f"[Embedder] Model loading, retrying in {self.retry_delay} seconds...")
                    time.sleep(self.retry_delay)
                    continue
                
                else:
                    print(f"[Embedder] HF API error {response.status_code}: {response.text}")
                    return None
                    
            except requests.exceptions.RequestException as e:
                print(f"[Embedder] Request error: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    return None
        
        return None

    def embed_text(self, text: str) -> Optional[List[float]]:
        """Generate embedding for a single text"""
        if not text or not text.strip():
            return None
        
        return self._make_request(text.strip())
    
    def embed_texts(self, texts: List[str]) -> List[Optional[List[float]]]:
        """Generate embeddings for multiple texts"""
        embeddings = []
        
        for text in texts:
            embedding = self.embed_text(text)
            embeddings.append(embedding)
            
            # Small delay to avoid rate limiting
            time.sleep(0.1)
        
        return embeddings
    
    def embed_chunks(self, chunks: List[dict]) -> List[dict]:
        """Add embeddings to chunks"""
        texts = [chunk['text'] for chunk in chunks]
        embeddings = self.embed_texts(texts)
        
        for chunk, embedding in zip(chunks, embeddings):
            chunk['embedding'] = embedding
        
        return chunks
    
    def test_connection(self) -> bool:
        """Test if the embedding API is working"""
        test_text = "This is a test sentence."
        embedding = self.embed_text(test_text)
        return embedding is not None and len(embedding) > 0

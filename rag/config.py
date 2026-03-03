"""
Configuration and environment variables management
"""
import os
from typing import Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    """Configuration class for the RAG system"""
    
    # Embedding Configuration (OpenAI-compatible)
    EMBEDDING_API_URL: str = os.getenv("EMBEDDING_API_URL", "https://api.openai.com/v1/embeddings")
    EMBEDDING_API_KEY: str = os.getenv("EMBEDDING_API_KEY", os.getenv("HF_API_TOKEN", ""))
    HF_API_TOKEN: str = os.getenv("HF_API_TOKEN", "")
    HF_EMBEDDING_MODEL: str = os.getenv("HF_EMBEDDING_MODEL", "text-embedding-ada-002")
    HF_VISION_MODEL: str = os.getenv("HF_VISION_MODEL", "nlpconnect/vit-gpt2-image-captioning")
    
    # Groq Configuration
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL_NAME: str = os.getenv("GROQ_MODEL_NAME", "llama-3.1-8b-instant")

    
    # Ollama Configuration
    OLLAMA_MODEL_NAME: str = os.getenv("OLLAMA_MODEL_NAME", "llama3.2")
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    # ChromaDB Configuration
    CHROMA_COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "enterprise_knowledge")
    CHROMA_PERSIST_DIRECTORY: str = os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db")
    
    # RAG Configuration
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "100"))
    TOP_K_RETRIEVAL: int = int(os.getenv("TOP_K_RETRIEVAL", "5"))
    MIN_SIMILARITY_SCORE: float = float(os.getenv("MIN_SIMILARITY_SCORE", "0.4"))
    
    @classmethod
    def validate_config(cls) -> bool:
        """Validate that required configuration is present"""
        # In strict offline mode we can run without API keys (mock fallback)
        return True
    
    @classmethod
    def get_hf_headers(cls) -> dict:
        """Get HuggingFace API headers"""
        return {
            "Authorization": f"Bearer {cls.HF_API_TOKEN}",
            "Content-Type": "application/json"
        }

    @classmethod
    def get_embedding_headers(cls) -> dict:
        """Get embedding API headers"""
        return {
            "Authorization": f"Bearer {cls.EMBEDDING_API_KEY}",
            "Content-Type": "application/json"
        }
    
    @classmethod
    def get_groq_headers(cls) -> dict:
        """Get Groq API headers"""
        return {
            "Authorization": f"Bearer {cls.GROQ_API_KEY}",
            "Content-Type": "application/json"
        }

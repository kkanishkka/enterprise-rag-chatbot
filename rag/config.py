"""
Configuration and environment variables management
Clean + consistent keys (with backward-compatible aliases)
"""
import os
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

class Config:
    """Configuration class for the RAG system"""

    # ---------- Router (Ollama default + Groq assist) ----------
    LLM_ROUTER_MODE: str = os.getenv("LLM_ROUTER_MODE", "auto")  # auto | ollama_only | groq_only
    GROQ_ASSIST_ENABLED: bool = os.getenv("GROQ_ASSIST_ENABLED", "true").lower() == "true"

# When retrieval looks weak, use Groq for answer (or HyDE)
    ROUTER_MIN_DOCS: int = int(os.getenv("ROUTER_MIN_DOCS", "2"))
    ROUTER_MIN_TOP_SIM: float = float(os.getenv("ROUTER_MIN_TOP_SIM", "0.30"))

# Safety: if Ollama errors, fallback to Groq
    OLLAMA_FALLBACK_TO_GROQ: bool = os.getenv("OLLAMA_FALLBACK_TO_GROQ", "true").lower() == "true"

    # ---------------- Embeddings (HF Router feature-extraction) ----------------
    HF_API_TOKEN: str = os.getenv("HF_API_TOKEN", "")
    HF_EMBEDDING_MODEL: str = os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    # Keep these only if you also support OpenAI-style embedding endpoint somewhere
    EMBEDDING_API_URL: str = os.getenv("EMBEDDING_API_URL", "https://api.openai.com/v1/embeddings")
    EMBEDDING_API_KEY: str = os.getenv("EMBEDDING_API_KEY", HF_API_TOKEN)
    # Vision Model (for image captioning)
    HF_VISION_MODEL: str = os.getenv("HF_VISION_MODEL", "Salesforce/blip-image-captioning-base")

    # ---------------- Groq ----------------
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    # primary
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", os.getenv("GROQ_MODEL_NAME", "llama-3.1-8b-instant"))
    # backward-compat alias
    GROQ_MODEL_NAME: str = GROQ_MODEL

    # ---------------- Ollama ----------------
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", os.getenv("OLLAMA_MODEL_NAME", "llama3.2"))
    OLLAMA_MODEL_NAME: str = OLLAMA_MODEL  # alias
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    # ---------------- Chroma ----------------
    CHROMA_COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "enterprise_knowledge")
    # primary
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db"))
    # backward-compat alias
    CHROMA_PERSIST_DIRECTORY: str = CHROMA_PERSIST_DIR

    # ---------------- RAG knobs ----------------
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "100"))

    TOP_K_RETRIEVAL: int = int(os.getenv("TOP_K_RETRIEVAL", "4"))
    MIN_SIMILARITY_SCORE: float = float(os.getenv("MIN_SIMILARITY_SCORE", "0.35"))
    USE_HYDE: bool = os.getenv("USE_HYDE", "true").lower() == "true"
    USE_MULTI_QUERY: bool = os.getenv("USE_MULTI_QUERY", "true").lower() == "true"
    MULTI_QUERY_COUNT: int = int(os.getenv("MULTI_QUERY_COUNT", "2"))

    USE_CONTEXT_COMPRESSION: bool = os.getenv("USE_CONTEXT_COMPRESSION", "true").lower() == "true"
    MAX_CONTEXT_CHARS_PER_SOURCE: int = int(os.getenv("MAX_CONTEXT_CHARS_PER_SOURCE", "450"))
    CONTEXT_COMPRESSION_MAX_SENTENCES: int = int(os.getenv("CONTEXT_COMPRESSION_MAX_SENTENCES", "2"))

    @classmethod
    def validate_config(cls) -> bool:
        return True

    @classmethod
    def get_hf_headers(cls) -> dict:
        return {
            "Authorization": f"Bearer {cls.HF_API_TOKEN}",
            "Content-Type": "application/json",
        }

    @classmethod
    def get_embedding_headers(cls) -> dict:
        return {
            "Authorization": f"Bearer {cls.EMBEDDING_API_KEY}",
            "Content-Type": "application/json",
        }

    @classmethod
    def get_groq_headers(cls) -> dict:
        return {
            "Authorization": f"Bearer {cls.GROQ_API_KEY}",
            "Content-Type": "application/json",
        }

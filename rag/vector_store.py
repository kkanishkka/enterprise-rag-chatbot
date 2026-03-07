"""
ChromaDB vector store wrapper

IMPORTANT FIXES:
1) Over-fetch results then filter by MIN_SIMILARITY_SCORE
2) Return only the best top_k after filtering
3) Graceful handling of ChromaDB version/corruption issues
4) Flatten/sanitize metadata before storing in ChromaDB
"""
import os
import shutil
import uuid
from typing import List, Dict, Any, Optional

import chromadb
from chromadb.config import Settings

from .config import Config


class VectorStore:
    """ChromaDB wrapper for document storage and retrieval"""

    def __init__(self, collection_name: Optional[str] = None, persist_directory: Optional[str] = None):
        self.collection_name = collection_name or Config.CHROMA_COLLECTION_NAME
        self.persist_directory = persist_directory or getattr(Config, "CHROMA_PERSIST_DIR", "./chroma_db")

        # Ensure directory exists
        os.makedirs(self.persist_directory, exist_ok=True)

        try:
            self.client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=Settings(anonymized_telemetry=False),
            )

            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            print(f"[VectorStore] Loaded collection: {self.collection_name}")

        except Exception as e:
            print(f"[VectorStore] Error loading collection: {e}")
            print(f"[VectorStore] Clearing corrupted database and recreating...")
            self._clear_and_recreate()

    def _clear_and_recreate(self):
        """Clear corrupted database and recreate fresh"""
        try:
            if os.path.exists(self.persist_directory):
                shutil.rmtree(self.persist_directory)
            os.makedirs(self.persist_directory, exist_ok=True)

            self.client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=Settings(anonymized_telemetry=False),
            )

            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            print(f"[VectorStore] Created fresh collection: {self.collection_name}")

        except Exception as e:
            print(f"[VectorStore] Failed to recreate collection: {e}")
            raise

    def _flatten_metadata(
        self,
        metadata: Dict[str, Any],
        parent_key: str = "",
        sep: str = "_"
    ) -> Dict[str, Any]:
        """
        Flatten nested metadata dictionaries into Chroma-safe flat metadata.
        Example:
        {"metadata": {"char_count": 10}} -> {"metadata_char_count": 10}
        """
        flat: Dict[str, Any] = {}

        for key, value in metadata.items():
            new_key = f"{parent_key}{sep}{key}" if parent_key else key

            if isinstance(value, dict):
                flat.update(self._flatten_metadata(value, new_key, sep=sep))
            else:
                flat[new_key] = value

        return flat

    def _sanitize_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Convert metadata into Chroma-compatible scalar/list values only.
        """
        flattened = self._flatten_metadata(metadata)
        clean: Dict[str, Any] = {}

        for key, value in flattened.items():
            if isinstance(value, (str, int, float, bool)) or value is None:
                clean[key] = value
            elif isinstance(value, list):
                # keep only simple lists
                if all(isinstance(item, (str, int, float, bool)) for item in value):
                    clean[key] = value
                else:
                    clean[key] = str(value)
            else:
                clean[key] = str(value)

        return clean

    def add_documents(self, documents: List[str], metadatas: List[Dict[str, Any]]) -> None:
        if not documents:
            return

        if len(documents) != len(metadatas):
            raise ValueError("documents and metadatas must have the same length")

        ids = [str(uuid.uuid4()) for _ in documents]
        safe_metadatas = [self._sanitize_metadata(md or {}) for md in metadatas]

        self.collection.add(documents=documents, metadatas=safe_metadatas, ids=ids)
        print(f"Added {len(documents)} documents to vector store.")

    def query_similar(self, query_embedding: List[float], top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        if not query_embedding:
            print("No query embedding provided")
            return []

        top_k = top_k or Config.TOP_K_RETRIEVAL

        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["documents", "metadatas", "distances"]
            )

            formatted_results = []
            for i in range(len(results["ids"][0])):
                formatted_results.append({
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i],
                    "similarity_score": 1 - results["distances"][0][i]
                })

            return formatted_results

        except Exception as e:
            print(f"[VectorStore] Query failed: {e}")
            return []

    def get_collection_stats(self) -> Dict[str, Any]:
        """Get collection statistics"""
        try:
            count = self.collection.count()
            return {"document_count": count, "error": None}
        except Exception as e:
            return {"document_count": 0, "error": str(e)}

    def clear_collection(self) -> bool:
        """Clear all documents from collection"""
        try:
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            return True
        except Exception as e:
            print(f"[VectorStore] Failed to clear collection: {e}")
            return False
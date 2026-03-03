"""
ChromaDB vector store wrapper
"""
import os
import uuid
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings

from .config import Config


class VectorStore:
    """ChromaDB wrapper for document storage and retrieval"""
    
    def __init__(self, collection_name: Optional[str] = None, persist_directory: Optional[str] = None):
        self.collection_name = collection_name or Config.CHROMA_COLLECTION_NAME
        self.persist_directory = persist_directory or Config.CHROMA_PERSIST_DIRECTORY
        
        # Create persist directory if it doesn't exist
        os.makedirs(self.persist_directory, exist_ok=True)
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        
        self.collection = None
        self._initialize_collection()
    
    def _initialize_collection(self):
        """Initialize or get the collection"""
        try:
            # Try to get existing collection
            self.collection = self.client.get_collection(name=self.collection_name)
            print(f"Loaded existing collection: {self.collection_name}")
        except Exception:
            # Create new collection if it doesn't exist
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"description": "Enterprise knowledge documents"}
            )
            print(f"Created new collection: {self.collection_name}")
    
    def add_documents(self, chunks: List[Dict[str, Any]]) -> bool:
        """Add document chunks to the vector store"""
        if not chunks:
            print("No chunks to add")
            return False
        
        try:
            documents: List[str] = []
            embeddings: List[List[float]] = []
            metadatas: List[Dict[str, Any]] = []
            ids: List[str] = []
            
            for chunk in chunks:
                if "embedding" not in chunk or chunk["embedding"] is None:
                    print(f"Skipping chunk {chunk.get('id', 'unknown')} - no embedding")
                    continue
                
                # Document text
                documents.append(chunk["text"])
                embeddings.append(chunk["embedding"])
                
                # 🔹 Start with all top-level fields except text, embedding, meta
                metadata: Dict[str, Any] = {
                    k: v for k, v in chunk.items()
                    if k not in ("text", "embedding", "meta")
                }

                # 🔹 Flatten meta dict (char_count, start_char, end_char, etc.)
                meta_dict = chunk.get("meta") or {}
                for mk, mv in meta_dict.items():
                    # Only keep primitive values
                    if isinstance(mv, (str, int, float, bool)) or mv is None:
                        metadata[mk] = mv

                # 🔹 Ensure there's a generic 'source' field
                if "source" not in metadata:
                    if "source_file" in metadata:
                        metadata["source"] = metadata["source_file"]
                    elif "doc_name" in metadata:
                        metadata["source"] = metadata["doc_name"]
                    else:
                        metadata["source"] = "unknown"
                
                metadatas.append(metadata)
                
                # Use existing ID or generate new one
                chunk_id = chunk.get("id", str(uuid.uuid4()))
                ids.append(chunk_id)
            
            if not documents:
                print("No valid chunks with embeddings to add")
                return False
            
            # Add to collection
            self.collection.add(
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids
            )
            
            print(f"Successfully added {len(documents)} chunks to vector store")
            print(f"Collection now contains {self.collection.count()} documents")
            return True
            
        except Exception as e:
            print(f"Error adding documents to vector store: {e}")
            return False
    
    def query_similar(self, query_embedding: List[float], top_k: int = None) -> List[Dict[str, Any]]:
        """Query for similar documents
        
        Returns a list of dicts:
        {
            'text': <chunk text>,
            'metadata': <metadata dict>,
            'distance': <chroma distance>,
            'similarity_score': <1 - distance>  # NOTE: just a rough number
        }
        """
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
            
            formatted_results: List[Dict[str, Any]] = []
            docs = results.get("documents", [[]])
            metas = results.get("metadatas", [[]])
            dists = results.get("distances", [[]])
            
            if docs and docs[0]:
                for i in range(len(docs[0])):
                    distance = dists[0][i]
                    # This is just a rough score now; we are NOT filtering on it.
                    similarity = 1.0 - distance
                    
                    formatted_results.append({
                        "text": docs[0][i],
                        "metadata": metas[0][i],
                        "distance": distance,
                        "similarity_score": similarity,
                    })
            
            print(f"Retrieved {len(formatted_results)} results from vector store.")
            return formatted_results
            
        except Exception as e:
            print(f"Error querying vector store: {e}")
            return []
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection"""
        try:
            count = self.collection.count()
            return {
                "collection_name": self.collection_name,
                "document_count": count,
                "persist_directory": self.persist_directory,
            }
        except Exception as e:
            print(f"Error getting collection stats: {e}")
            return {"error": str(e)}
    
    def clear_collection(self) -> bool:
        """Clear all documents from the collection"""
        try:
            # Delete the collection and recreate it
            self.client.delete_collection(name=self.collection_name)
            self._initialize_collection()
            print(f"Cleared collection: {self.collection_name}")
            return True
        except Exception as e:
            print(f"Error clearing collection: {e}")
            return False
    
    def is_empty(self) -> bool:
        """Check if the collection is empty"""
        try:
            return self.collection.count() == 0
        except Exception:
            return True
    
    def test_connection(self) -> bool:
        """Test if the vector store is working"""
        try:
            stats = self.get_collection_stats()
            return "error" not in stats
        except Exception:
            return False
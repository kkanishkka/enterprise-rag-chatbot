"""
RAG retrieval pipeline
"""
import base64
from typing import List, Dict, Any, Optional, Iterable
from collections import defaultdict

from .config import Config
from .embedder import HFEmbedder
from .vector_store import VectorStore
from .llm import LLMManager
from .vision import VisionProcessor


class RAGPipeline:
    """Main RAG pipeline for question answering"""
    
    def __init__(self):
        self.embedder = HFEmbedder()
        self.vector_store = VectorStore()
        self.llm_manager = LLMManager()
        self.vision_processor = VisionProcessor()
        
        self.system_prompt = """You are an Enterprise Knowledge Assistant.

        IMPORTANT RULES:
        1. Only use the provided context.
        2. Do NOT paraphrase or summarize.
        3. Do NOT add explanations, introductions, or citations.
        4. Copy the exact sentence or sentences from the context that answer the question, word for word.
        5. If the answer is not in the context, reply exactly:
        I don't know based on the current documents."""

        # ------------ Advanced RAG helpers (HyDE, RRF, parent aggregation) ------------

    def _generate_hyde_answer(self, question: str, use_groq: bool) -> Optional[str]:
        """
        Generate a hypothetical answer (HyDE) to improve retrieval.
        If anything fails, return None and we fall back gracefully.
        """
        hyde_system = (
            "You are helping a retrieval system for enterprise policy documents. "
            "Given a user question, write a short hypothetical answer that could "
            "appear in an internal company policy or SOP. Do NOT say you don't know; "
            "just write 1-2 realistic paragraphs."
        )
        hyde_user = f"Question:\n{question}\n\nWrite a realistic answer paragraph."
        try:
            result = self.llm_manager.generate_response(hyde_system, hyde_user, use_groq)
            if result and result.get("answer"):
                return result["answer"]
        except Exception as e:
            print(f"[HyDE] Error generating hypothetical answer: {e}")
        return None

    def _rrf_fuse(self, lists: List[List[Dict[str, Any]]], k: int = 60) -> List[Dict[str, Any]]:
        """
        Reciprocal Rank Fusion over multiple ranked lists.
        Each list is in 'best first' order.
        """
        scores: Dict[str, Dict[str, Any]] = {}

        for lst in lists:
            for rank, item in enumerate(lst, start=1):
                meta = item.get("metadata", {}) or {}
                # Build a stable key from source + chunk_index
                key = f"{meta.get('source', 'unknown')}::{meta.get('chunk_index', 0)}"
                if key not in scores:
                    scores[key] = {"item": item, "score": 0.0}
                scores[key]["score"] += 1.0 / (k + rank)

        fused_items = sorted(scores.values(), key=lambda x: x["score"], reverse=True)
        return [entry["item"] for entry in fused_items]

    def _aggregate_by_parent(self, chunks: List[Dict[str, Any]], max_parents: int = 3) -> List[Dict[str, Any]]:
        """
        Simple parent-child style aggregation:
        group chunks by 'source', sort by chunk_index, and merge their text.
        """
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for ch in chunks:
            src = ch.get("metadata", {}).get("source", "Unknown")
            grouped[src].append(ch)

        aggregated: List[Dict[str, Any]] = []
        for src, group in grouped.items():
            # sort by chunk_index
            ordered = sorted(group, key=lambda x: x.get("metadata", {}).get("chunk_index", 0))
            merged_text = " ".join([c["text"] for c in ordered])
            # keep metadata of first chunk but note children
            base = ordered[0]
            meta = dict(base.get("metadata", {}))
            meta["child_count"] = len(ordered)
            aggregated.append(
                {
                    "text": merged_text,
                    "metadata": meta,
                    "distance": base.get("distance"),
                    "similarity_score": base.get("similarity_score"),
                }
            )

        # sort aggregated parents by best similarity among their children
        aggregated_sorted = sorted(
            aggregated,
            key=lambda x: x.get("similarity_score", 0.0),
            reverse=True,
        )
        return aggregated_sorted[:max_parents]
    
    def process_question(self, question: str, image_base64: Optional[str] = None, use_groq: bool = False) -> Dict[str, Any]:
        """Process a question and return answer with sources (Advanced RAG)."""

        # ---------- 1) Handle image (if any) ----------
        if image_base64:
            image_description = self.vision_processor.generate_caption(image_base64)
            enhanced_question = f"Image description: {image_description}\nUser question: {question}"
        else:
            enhanced_question = question

        # ---------- 2) Base question embedding ----------
        question_embedding = self.embedder.embed_text(enhanced_question)
        if not question_embedding:
            return {
                "answer": "Sorry, I encountered an error processing your question.",
                "sources": [],
                "used_llm": "none",
                "error": "Failed to generate question embedding",
            }

        # ---------- 3) Base retrieval ----------
        base_results = self.vector_store.query_similar(
            question_embedding, top_k=Config.TOP_K_RETRIEVAL
        )

        # ---------- 4) HyDE generation + retrieval ----------
        hyde_text = self._generate_hyde_answer(question, use_groq)
        hyde_results: List[Dict[str, Any]] = []
        if hyde_text:
            hyde_embedding = self.embedder.embed_text(hyde_text)
            if hyde_embedding:
                hyde_results = self.vector_store.query_similar(
                    hyde_embedding, top_k=Config.TOP_K_RETRIEVAL
                )

        # ---------- 5) RRF fusion of base + HyDE ----------
        candidate_lists = []
        if base_results:
            candidate_lists.append(base_results)
        if hyde_results:
            candidate_lists.append(hyde_results)

        if not candidate_lists:
            return {
                "answer": "I don't know based on the current documents.",
                "sources": [],
                "used_llm": "none",
                "error": None,
            }

        fused_results = (
            self._rrf_fuse(candidate_lists) if len(candidate_lists) > 1 else candidate_lists[0]
        )

        # ---------- 6) Parent-style aggregation ----------
        # For now, TechNova-only corpus, so no org filtering needed.
        top_results = fused_results[: Config.TOP_K_RETRIEVAL]
        parent_results = self._aggregate_by_parent(
            top_results, max_parents=min(3, Config.TOP_K_RETRIEVAL)
        )

        # ---------- 7) Build context from aggregated parents ----------
        context = self._build_context(parent_results)

        # ---------- 8) LLM answer (still strict extractive) ----------
        user_prompt = f"""You are given some company documents as CONTEXT and a user QUESTION.

CONTEXT:
{context}

QUESTION:
{question}

TASK:
From the CONTEXT, find the sentence or sentences that answer the QUESTION.
Copy them exactly as they appear in the CONTEXT, without changing any words.
If the answer is not present in the CONTEXT, reply exactly:
I don't know based on the current documents.

ANSWER:"""

        result = self.llm_manager.generate_response(self.system_prompt, user_prompt, use_groq)

        if not result or not result.get("answer"):
            return {
                "answer": "Sorry, I encountered an error while generating a response. Please try again later.",
                "sources": parent_results,
                "used_llm": result.get("used_llm", "none") if result else "none",
                "error": "LLM generation failed",
            }

        return {
            "answer": result["answer"],
            "sources": parent_results,
            "used_llm": result["used_llm"],
            "error": None,
        }
    
    def _build_context(self, chunks: List[Dict[str, Any]]) -> str:
        """Build context string from retrieved (possibly aggregated) chunks."""
        context_parts: List[str] = []

        for i, chunk in enumerate(chunks, 1):
            metadata = chunk.get("metadata", {}) or {}

        # Human-readable label parts
            doc_name = metadata.get("doc_name")
            department = metadata.get("department")
            source_file = metadata.get("source_file") or metadata.get("source")
            child_count = metadata.get("child_count")  # from _aggregate_by_parent

            label_parts: List[str] = []
            if doc_name:
                label_parts.append(str(doc_name))
            if department:
                label_parts.append(str(department))
            if source_file:
                label_parts.append(str(source_file))
            if child_count:
                label_parts.append(f"{child_count} chunks merged")

            label = " | ".join(label_parts) if label_parts else "Unknown source"

            text = chunk.get("text", "")
            context_parts.append(f"[Source {i}: {label}]\n{text}")

        return "\n\n".join(context_parts)
    
    def ingest_documents(self, files: List[tuple]) -> Dict[str, Any]:
        """Ingest documents into RAG system"""
        from .ingest import DocumentIngester
        
        ingester = DocumentIngester()
        
        # Process files
        chunks = ingester.ingest_multiple_files(files)
        
        if not chunks:
            return {
                'success': False,
                'message': 'No valid content extracted from files',
                'chunks_processed': 0
            }
        
        # Generate embeddings
        chunks_with_embeddings = self.embedder.embed_chunks(chunks)
        
        # Filter out chunks that failed to embed
        valid_chunks = [chunk for chunk in chunks_with_embeddings if chunk['embedding'] is not None]
        
        if not valid_chunks:
            return {
                'success': False,
                'message': 'Failed to generate embeddings for any chunks',
                'chunks_processed': 0
            }
        
        # Store in vector database
        success = self.vector_store.add_documents(valid_chunks)
        
        return {
            'success': success,
            'message': f'Successfully processed {len(valid_chunks)} chunks',
            'chunks_processed': len(valid_chunks),
            'total_chunks': len(chunks)
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """Get system statistics"""
        vector_stats = self.vector_store.get_collection_stats()
        llm_status = self.llm_manager.get_available_backends()
        
        return {
            'vector_store': vector_stats,
            'llm_backends': llm_status
        }
    
    def clear_documents(self) -> bool:
        """Clear all documents from system"""
        return self.vector_store.clear_collection()
    
    def is_empty(self) -> bool:
        """Check if the system has any documents"""
        return self.vector_store.is_empty()
"""
RAG retrieval pipeline (HF embeddings + Chroma + HyDE + RRF + Reranker + Parent aggregation)
Improved multimodal behavior:
- image caption is included in retrieval
- image caption is also included in final prompt
- image questions can answer from image description when clear
- VisionProcessor is lazily initialized to avoid breaking text-only queries
"""
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict

from .config import Config
from .embedder import HFEmbedder
from .vector_store import VectorStore
from .llm import LLMManager
from .reranker import CrossEncoderReranker


class RAGPipeline:
    """Main RAG pipeline for question answering"""

    def __init__(self):
        self.embedder = HFEmbedder()
        self.vector_store = VectorStore()
        self.llm_manager = LLMManager()
        self.reranker = CrossEncoderReranker()

        # VisionProcessor is lazily initialized (only when image is provided)
        # This prevents breaking text-only queries
        self.vision_processor = None

        # Strict extractive prompt for normal text-only enterprise QA
        self.system_prompt = """You are an Enterprise Knowledge Assistant.

IMPORTANT RULES:
1) Only use the provided context.
2) You may combine relevant facts from multiple context chunks when needed.
3) Keep the answer concise, accurate, and grounded in the context.
4) Do not invent facts or add unsupported information.
5) If the answer is not present in the context, reply exactly:
I don't know based on the current documents.
"""

        # More flexible prompt for image-based questions
        self.image_system_prompt = """You are an Enterprise Knowledge Assistant.

IMPORTANT RULES:
1) You may use BOTH:
   - the IMAGE DESCRIPTION
   - the RETRIEVED CONTEXT
2) If the user's question is about what is visible in the image, answer primarily from the IMAGE DESCRIPTION.
3) If the question is about enterprise policy, security, cloud, network, or company meaning, use the RETRIEVED CONTEXT when relevant.
4) If the RETRIEVED CONTEXT is weak or not directly relevant, but the IMAGE DESCRIPTION is enough to answer the question, answer from the IMAGE DESCRIPTION.
5) Only say "I don't know based on the current documents." if neither the IMAGE DESCRIPTION nor the RETRIEVED CONTEXT is enough.
6) Keep the answer short, clear, and grounded. Do not invent details not supported by the image or context.
"""

    def _get_vision_processor(self):
        """Lazy initialization of VisionProcessor - only created when needed."""
        if self.vision_processor is None:
            from .vision import VisionProcessor
            try:
                self.vision_processor = VisionProcessor()
                print("[DEBUG] VisionProcessor initialized lazily")
            except Exception as e:
                print(f"[ERROR] Failed to initialize VisionProcessor: {e}")
                return None
        return self.vision_processor

    # -------------------- HyDE --------------------

    def _generate_hyde_answer(self, question: str, use_groq: bool) -> Optional[str]:
        """
        Generate a hypothetical answer (HyDE) to improve retrieval.
        """
        hyde_system = (
            "You are helping a retrieval system for enterprise policy documents. "
            "Given a user question, write a short hypothetical answer that could "
            "appear in an internal company policy, SOP, cloud/network guide, or security document. "
            "Do NOT say you don't know; just write 1-2 realistic paragraphs."
        )
        hyde_user = f"Question:\n{question}\n\nWrite a realistic answer paragraph."
        try:
            result = self.llm_manager.generate_response(hyde_system, hyde_user, use_groq)
            if result and result.get("answer"):
                return result["answer"]
        except Exception as e:
            print(f"[HyDE] Error generating hypothetical answer: {e}")
        return None
    




    #----multiquery----
    def _generate_multi_queries(self, question: str, use_groq: bool) -> List[str]:
        """
        Generate alternate search queries for the same user question.
        Used for Multi-Query Retrieval.
        """
        mq_system = (
            "You are helping a retrieval system for enterprise policy documents. "
            "Generate 3 short alternate search queries for the user's question. "
            "Keep them concise, semantically different, and useful for vector retrieval. "
            "Return one query per line only. No numbering. No explanations."
        )

        mq_user = f"Question:\n{question}\n\nGenerate alternate search queries."

        try:
            result = self.llm_manager.generate_response(mq_system, mq_user, use_groq)
            if not result or not result.get("answer"):
                return []

            raw_lines = result["answer"].splitlines()
            queries: List[str] = []

            for line in raw_lines:
                q = line.strip()
                q = q.lstrip("-•1234567890. ").strip()
                if q:
                    queries.append(q)

            # remove duplicates + remove exact same as original
            unique_queries: List[str] = []
            seen = set()
            original = question.lower().strip()

            for q in queries:
                key = q.lower().strip()
                if key and key != original and key not in seen:
                    seen.add(key)
                    unique_queries.append(q)

            max_q = getattr(Config, "MULTI_QUERY_COUNT", 3)
            return unique_queries[:max_q]

        except Exception as e:
            print(f"[MultiQuery] Error generating alternate queries: {e}")
            return []

    def _compress_text_for_query(self, text: str, question: str, max_sentences: int = 3) -> str:
        """
        Lightweight extractive context compression.
        Keeps only the most query-relevant sentences.
        """
        if not text:
            return ""

        # simple sentence split
        raw_sentences = text.replace("\n", " ").split(".")
        sentences = [s.strip() for s in raw_sentences if s.strip()]

        if not sentences:
            return text[:500]

        question_terms = set(question.lower().split())
        scored_sentences = []

        for sent in sentences:
            sent_terms = set(sent.lower().split())
            overlap = len(question_terms.intersection(sent_terms))
            scored_sentences.append((overlap, sent))

        scored_sentences.sort(key=lambda x: x[0], reverse=True)

        best_sentences = [sent for score, sent in scored_sentences[:max_sentences] if sent.strip()]
        if not best_sentences:
            return text[:500]

        compressed = ". ".join(best_sentences).strip()
        if compressed and not compressed.endswith("."):
            compressed += "."

        return compressed

    # -------------------- RRF --------------------

    def _rrf_fuse(self, lists: List[List[Dict[str, Any]]], k: int = 60) -> List[Dict[str, Any]]:
        """
        Reciprocal Rank Fusion over multiple ranked lists.
        Each list is in 'best first' order.
        """
        scores: Dict[str, Dict[str, Any]] = {}

        for lst in lists:
            for rank, item in enumerate(lst, start=1):
                meta = item.get("metadata", {}) or {}
                key = f"{meta.get('source', 'unknown')}::{meta.get('chunk_index', 0)}"
                if key not in scores:
                    scores[key] = {"item": item, "score": 0.0}
                scores[key]["score"] += 1.0 / (k + rank)

        fused_items = sorted(scores.values(), key=lambda x: x["score"], reverse=True)
        return [entry["item"] for entry in fused_items]

    # -------------------- Parent aggregation --------------------

    def _aggregate_by_parent(self, chunks: List[Dict[str, Any]], max_parents: int = 5) -> List[Dict[str, Any]]:
        """
        Group chunks by source, sort by chunk_index, and merge their text.
        """
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for ch in chunks:
            src = (ch.get("metadata", {}) or {}).get("source", "Unknown")
            grouped[src].append(ch)

        aggregated: List[Dict[str, Any]] = []
        for src, group in grouped.items():
            ordered = sorted(group, key=lambda x: (x.get("metadata", {}) or {}).get("chunk_index", 0))
            max_child_chunks = 2
            ordered = ordered[:max_child_chunks]
            merged_text = " ".join([c.get("text", "") for c in ordered])

            base = ordered[0]
            meta = dict(base.get("metadata", {}) or {})
            meta["child_count"] = len(ordered)

            aggregated.append(
                {
                    "text": merged_text,
                    "metadata": meta,
                    "distance": base.get("distance"),
                    "similarity_score": base.get("similarity_score", 0.0),
                }
            )

        aggregated_sorted = sorted(
            aggregated,
            key=lambda x: x.get("similarity_score", 0.0),
            reverse=True
        )
        return aggregated_sorted[:max_parents]

    # -------------------- Context builder --------------------

    def _build_context(self, chunks: List[Dict[str, Any]], question: Optional[str] = None) -> str:
        context_parts: List[str] = []

        for i, chunk in enumerate(chunks, 1):
            metadata = chunk.get("metadata", {}) or {}

            doc_name = metadata.get("doc_name")
            department = metadata.get("department")
            source_file = metadata.get("source_file") or metadata.get("source")
            child_count = metadata.get("child_count")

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
            text = chunk.get("text", "") or ""

            use_compression = getattr(Config, "USE_CONTEXT_COMPRESSION", True)
            max_sentences = getattr(Config, "CONTEXT_COMPRESSION_MAX_SENTENCES", 3)

            if use_compression and question:
                text = self._compress_text_for_query(text, question, max_sentences=max_sentences)

            max_chars_per_source = getattr(Config, "MAX_CONTEXT_CHARS_PER_SOURCE", 700)
            if len(text) > max_chars_per_source:
                text = text[:max_chars_per_source] + "..."

            context_parts.append(f"[Source {i}: {label}]\n{text}")

        return "\n\n".join(context_parts)
    # -------------------- Main method --------------------

    def process_question(
        self,
        question: str,
        image_base64: Optional[str] = None,
        use_groq: bool = False
    ) -> Dict[str, Any]:
        """
        Process a question and return answer with sources.
        Supports both text-only and image+text queries.
        - use_groq is used for HyDE generation (optional)
        - Final answering uses AUTO router
        """

        image_description = None
        is_image_mode = bool(image_base64)

        # 1) Handle image (lazy VisionProcessor initialization)
        if is_image_mode:
            vision = self._get_vision_processor()
            if vision is not None:
                try:
                    image_description = vision.generate_caption(image_base64)
                    if image_description and not image_description.startswith("Unable"):
                        enhanced_question = f"Image description: {image_description}\nUser question: {question}"
                        print("[DEBUG] Image caption:", image_description)
                        print("[DEBUG] Enhanced question:", enhanced_question)
                    else:
                        # Image captioning failed - fall back to text-only
                        print(f"[WARN] Image captioning failed: {image_description}")
                        print("[INFO] Falling back to text-only query")
                        is_image_mode = False
                        enhanced_question = question
                except Exception as e:
                    # Image captioning threw exception - handle gracefully
                    print(f"[ERROR] Image captioning failed with exception: {e}")
                    print("[INFO] Falling back to text-only query")
                    is_image_mode = False
                    enhanced_question = question
            else:
                # VisionProcessor not available - fall back to text-only
                print("[WARN] VisionProcessor not available, falling back to text-only query")
                is_image_mode = False
                enhanced_question = question
        else:
            enhanced_question = question

        # 2) Embed question
        question_embedding = self.embedder.embed_text(enhanced_question)
        if not question_embedding:
            return {
                "answer": "Sorry, I encountered an error processing your question.",
                "sources": [],
                "used_llm": "none",
                "router_reason": "",
                "error": "Failed to generate question embedding",
                "image_description": image_description,
            }

               # 3) Base retrieval
        top_k = Config.TOP_K_RETRIEVAL
        candidate_k = max(15, top_k * 3)

        candidate_lists: List[List[Dict[str, Any]]] = []

        base_results = self.vector_store.query_similar(question_embedding, top_k=candidate_k)
        if base_results:
            candidate_lists.append(base_results)

        # 4) HyDE retrieval
        use_hyde = getattr(Config, "USE_HYDE", True)
        hyde_results: List[Dict[str, Any]] = []

        if use_hyde:
            hyde_text = self._generate_hyde_answer(enhanced_question, use_groq)
            if hyde_text:
                hyde_embedding = self.embedder.embed_text(hyde_text)
                if hyde_embedding:
                    hyde_results = self.vector_store.query_similar(hyde_embedding, top_k=candidate_k)
                    if hyde_results:
                        candidate_lists.append(hyde_results)

        # 5) Multi-Query retrieval
        use_multi_query = getattr(Config, "USE_MULTI_QUERY", True)
        multi_queries: List[str] = []

        if use_multi_query:
            multi_queries = self._generate_multi_queries(enhanced_question, use_groq)
            print(f"[DEBUG] Multi-queries: {multi_queries}")

        for mq in multi_queries:
            mq_embedding = self.embedder.embed_text(mq)
            if not mq_embedding:
                continue

            mq_results = self.vector_store.query_similar(mq_embedding, top_k=candidate_k)
            if mq_results:
                candidate_lists.append(mq_results)

        if not candidate_lists:
            return {
                "answer": "I don't know based on the current documents.",
                "sources": [],
                "used_llm": "none",
                "router_reason": "",
                "error": None,
                "image_description": image_description,
            }
        # 5) RRF fusion
        fused_results = self._rrf_fuse(candidate_lists) if len(candidate_lists) > 1 else candidate_lists[0]

        # 6) Rerank
        fused_top_n = max(25, candidate_k)
        rerank_pool = fused_results[:fused_top_n]
        reranked = self.reranker.rerank(
            query=enhanced_question,
            chunks=rerank_pool,
            top_n=min(3, len(rerank_pool)),
            text_key="text",
)

        # 7) Parent aggregation
        parent_results = self._aggregate_by_parent(
            reranked,
            max_parents=max(5, top_k),
        )

        print("\n[DEBUG] Top retrieved parent results:")
        for i, item in enumerate(parent_results[:3], 1):
            meta = item.get("metadata", {}) or {}
            print(f"\n--- Result {i} ---")
            print("Source:", meta.get("source") or meta.get("source_file") or "Unknown")
            print("Text:", (item.get("text", "") or "")[:400])

        # 8) Build context
        context = self._build_context(parent_results, enhanced_question)
        # 9) Build final prompt
        if is_image_mode:
            user_prompt = f"""IMAGE DESCRIPTION:
{image_description if image_description else "No image description available."}

RETRIEVED CONTEXT:
{context if context else "No relevant retrieved context available."}

USER QUESTION:
{question}

TASK:
- First check whether the IMAGE DESCRIPTION is enough to answer the question.
- If yes, answer directly from the IMAGE DESCRIPTION.
- If the question asks about enterprise policy, security meaning, cloud/network meaning, or company rules, use the RETRIEVED CONTEXT when it is relevant.
- If both IMAGE DESCRIPTION and RETRIEVED CONTEXT are useful, combine them carefully.
- If neither is enough, reply exactly:
I don't know based on the current documents.

ANSWER:"""
            active_system_prompt = self.image_system_prompt
        else:
            user_prompt = f"""You are given some company documents as CONTEXT and a user QUESTION.

CONTEXT:
{context}

QUESTION:
{question}

TASK:
- Copy ONLY the exact sentence(s) from CONTEXT that answer the QUESTION.
- Return the minimum lines needed (1–3 bullets or 1 short paragraph).
- If answer is not present, reply exactly:
I don't know based on the current documents.

ANSWER:"""
            active_system_prompt = self.system_prompt

        # 10) Confidence for AUTO router
        top_sim = 0.0
        if parent_results:
            top_sim = max([float(d.get("similarity_score", 0.0)) for d in parent_results] + [0.0])

        confidence = {
            "n_docs": len(parent_results),
            "top_sim": float(top_sim),
        }

        llm_out = self.llm_manager.generate(
            system_prompt=active_system_prompt,
            user_prompt=user_prompt,
            prefer="auto",
            confidence=confidence,
            temperature=0.2,
        )

        answer = (llm_out.get("answer") or "").strip()
        used_llm = llm_out.get("used_llm", "none")
        router_reason = llm_out.get("router_reason", "")

        # 11) Return sources
        sources: List[str] = []
        for item in parent_results[:top_k]:
            meta = item.get("metadata", {}) or {}
            label = meta.get("source_file") or meta.get("source") or meta.get("doc_name") or "Unknown"
            sources.append(str(label))

        return {
            "answer": answer if answer else "I don't know based on the current documents.",
            "sources": sources,
            "used_llm": used_llm,
            "router_reason": router_reason,
            "error": None,
            "image_description": image_description,
        }

    # -------------------- Streamlit helper methods --------------------

    def ingest_documents(self, files: List[Tuple[str, bytes]]) -> Dict[str, Any]:
        """
        Optional: Ingest documents from Streamlit upload.
        Keep compatible with older UI if you add upload feature later.
        """
        try:
            from .ingest import DocumentIngester
        except Exception as e:
            return {
                "success": False,
                "message": f"DocumentIngester import failed: {e}",
                "chunks_processed": 0,
            }

        ingester = DocumentIngester()

        chunks = ingester.ingest_multiple_files(files)
        if not chunks:
            return {
                "success": False,
                "message": "No valid content extracted from files",
                "chunks_processed": 0
            }

        chunks_with_embeddings = self.embedder.embed_chunks(chunks)
        valid_chunks = [c for c in chunks_with_embeddings if c.get("embedding") is not None]

        if not valid_chunks:
            return {
                "success": False,
                "message": "Failed to generate embeddings for any chunks",
                "chunks_processed": 0
            }

        # Prepare documents and metadatas for vector store
        documents = [c["text"] for c in valid_chunks]

        metadatas = []
        for c in valid_chunks:
            md = {}

            for k, v in c.items():
                if k in ("text", "embedding"):
                     continue

                if k == "metadata" and isinstance(v, dict):
            # unwrap nested metadata dict into top-level metadata
                    md.update(v)
                else:
                    md[k] = v

            metadatas.append(md)
        try:
            self.vector_store.add_documents(documents, metadatas)
            success = True
        except Exception as e:
            print(f"[RAGPipeline] Failed to add documents to vector store: {e}")
            success = False

        return {
            "success": success,
            "message": f"Successfully processed {len(valid_chunks)} chunks",
            "chunks_processed": len(valid_chunks),
            "total_chunks": len(chunks),
        }

    def _safe_collection_count(self) -> int:
        """
        Try multiple ways to get document/chunk count from VectorStore.
        Works even if VectorStore doesn't implement helper methods.
        """
        vs = self.vector_store

        if hasattr(vs, "get_collection_stats"):
            try:
                stats = vs.get_collection_stats()
                return int(stats.get("document_count", 0))
            except Exception:
                pass

        for attr in ["collection", "_collection"]:
            if hasattr(vs, attr):
                col = getattr(vs, attr)
                try:
                    if hasattr(col, "count"):
                        return int(col.count())
                except Exception:
                    pass

        for attr in ["client", "_client"]:
            if hasattr(vs, attr):
                try:
                    pass
                except Exception:
                    pass

        return 0

    def get_stats(self) -> Dict[str, Any]:
        """Used by Streamlit sidebar to show vector store + backend status"""
        document_count = self._safe_collection_count()

        vector_stats = {
            "document_count": document_count,
            "collection_name": getattr(Config, "CHROMA_COLLECTION_NAME", "unknown"),
            "persist_directory": getattr(Config, "CHROMA_PERSIST_DIRECTORY", "unknown"),
        }

        try:
            llm_status = self.llm_manager.get_available_backends()
        except Exception as e:
            llm_status = {"error": str(e)}

        return {"vector_store": vector_stats, "llm_backends": llm_status}

    def clear_documents(self) -> bool:
        """Clear all documents from vector store (best effort)"""
        vs = self.vector_store
        if hasattr(vs, "clear_collection"):
            try:
                return bool(vs.clear_collection())
            except Exception:
                return False
        return False

    def is_empty(self) -> bool:
        """Check if vector store has any documents (safe)"""
        return self._safe_collection_count() == 0

# rag/advanced_ingest.py

import os
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import uuid

import numpy as np
import pdfplumber

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)


# ========= DATA CLASSES =========

@dataclass
class DocumentMetaData:
    """Metadata for an entire processed document."""
    filename: str
    total_pages: int
    extraction_method: str
    total_characters: int = 0
    quality_score: float = 0.0


@dataclass
class ProcessedDocument:
    """Full document text + per-page details and metadata."""
    content: str
    metadata: DocumentMetaData
    page_contents: List[Dict[str, Any]]


@dataclass
class ChunkMetadata:
    """Metadata for individual chunks."""
    chunk_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    parent_document_id: str = ""
    chunk_index: int = 0
    start_char: int = 0
    end_char: int = 0
    token_count: int = 0
    page_numbers: List[int] = field(default_factory=list)
    chunk_type: str = "content"  # content, header, footer, table, etc.
    semantic_score: float = 0.0


@dataclass
class DocumentChunk:
    """Individual document chunk with content and metadata."""
    content: str
    metadata: ChunkMetadata
    embedding: Optional[np.ndarray] = None


# ========= DOCUMENT PROCESSOR =========

class AdvancedPDFProcessor:
    """
    Production-grade PDF processor with quality assessment and error handling.

    Works from filepath OR raw bytes (for Streamlit uploads), using pdfplumber.
    """

    def __init__(self, min_chars_per_page: int = 100):
        self.min_chars_per_page = min_chars_per_page

    # --- public entrypoints ---

    def load_pdf_file(self, pdf_path: str) -> ProcessedDocument:
        """Load & process PDF from a file path."""
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        # pdfplumber can open a file path directly
        with open(pdf_path, "rb") as f:
            return self._load_pdf_stream(f, os.path.basename(pdf_path))

    def load_pdf_bytes(self, file_content: bytes, filename: str = "uploaded.pdf") -> ProcessedDocument:
        """Load & process PDF from raw bytes (e.g., Streamlit upload)."""
        import io
        f = io.BytesIO(file_content)
        return self._load_pdf_stream(f, filename)

    # --- core logic ---

    def _load_pdf_stream(self, file_obj, filename: str) -> ProcessedDocument:
        """Core routine to read & evaluate a PDF stream with pdfplumber."""
        logger.info(f"Processing PDF: {filename}")

        try:
            # pdfplumber.open accepts a file-like object
            with pdfplumber.open(file_obj) as pdf:
                metadata = DocumentMetaData(
                    filename=filename,
                    total_pages=len(pdf.pages),
                    extraction_method="pdfplumber",
                )

                page_contents: List[Dict[str, Any]] = []
                full_text_parts: List[str] = []

                for page_num, page in enumerate(pdf.pages, start=1):
                    try:
                        raw_text = page.extract_text() or ""
                        cleaned_text = self._clean_text(raw_text)
                        quality_score = self._assess_text_quality(cleaned_text)

                        page_info = {
                            "page_number": page_num,
                            "raw_text": raw_text,
                            "cleaned_text": cleaned_text,
                            "char_count": len(cleaned_text),
                            "quality_score": quality_score,
                        }
                        page_contents.append(page_info)
                        full_text_parts.append(cleaned_text)

                        logger.debug(
                            f"Processed page {page_num}: {len(cleaned_text)} chars, "
                            f"quality={quality_score:.2f}"
                        )
                    except Exception as e:
                        logger.warning(
                            f"Error processing page {page_num} of {filename}: {e}"
                        )
                        page_contents.append(
                            {
                                "page_number": page_num,
                                "raw_text": "",
                                "cleaned_text": "",
                                "char_count": 0,
                                "quality_score": 0.0,
                                "error": str(e),
                            }
                        )

            full_text = "\n\n".join(full_text_parts)

            metadata.total_characters = len(full_text)
            metadata.quality_score = self._calculate_document_quality(page_contents)

            logger.info(
                f"PDF processed successfully: {metadata.filename} | "
                f"pages={metadata.total_pages}, "
                f"chars={metadata.total_characters}, "
                f"quality={metadata.quality_score:.2f}"
            )

            return ProcessedDocument(
                content=full_text.strip(),
                metadata=metadata,
                page_contents=page_contents,
            )

        except Exception as e:
            logger.error(f"Failed to process PDF {filename}: {e}")
            raise

    # ---- helpers ----

    def _clean_text(self, text: str) -> str:
        """Basic cleanup for extracted text."""
        if not text:
            return ""

        # collapse whitespace
        text = " ".join(text.split())

        # remove common artifacts
        artifacts = ["\\x00", "\\ufffd", "\\u2022"]
        for a in artifacts:
            text = text.replace(a, "")

        # normalize smart quotes
        text = text.replace("\u201c", '"').replace("\u201d", '"')
        text = text.replace("\u2018", "'").replace("\u2019", "'")

        return text.strip()

    def _assess_text_quality(self, text: str) -> float:
        """Assess quality of extracted text (0.0 to 1.0)."""
        if not text:
            return 0.0

        char_count = len(text)
        words = text.split()
        word_count = len(words)

        # 1) length score vs minimum target per page
        length_score = min(char_count / max(self.min_chars_per_page, 1), 1.0)

        # 2) average word length in a reasonable band
        avg_word_length = char_count / max(word_count, 1)
        word_ratio_score = 1.0 if 3 <= avg_word_length <= 8 else 0.5

        # 3) special char ratio (too many = bad OCR)
        special_count = sum(
            1 for c in text if not c.isalnum() and c not in ".,!?;:-\"' "
        )
        special_ratio = special_count / max(len(text), 1)
        special_char_score = 1.0 - min(special_ratio * 2, 0.5)

        return (length_score + word_ratio_score + special_char_score) / 3.0

    def _calculate_document_quality(self, page_contents: List[Dict[str, Any]]) -> float:
        """Average quality score across all pages."""
        if not page_contents:
            return 0.0
        scores = [p.get("quality_score", 0.0) for p in page_contents]
        return float(sum(scores) / len(scores))


# ========= INTELLIGENT CHUNKER =========

class IntelligentChunker:
    """
    Chunker with three strategies:
    - fixed: fixed-size sliding window with overlap
    - semantic: paragraph-based (split on blank lines)
    - hybrid: paragraph-based but splits long paragraphs
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        min_chunk_size: int = 100,
        max_chunk_size: int = 2000,
        strategy: str = "hybrid",
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.strategy = strategy

        logger.info(
            f"Initialized IntelligentChunker: strategy={strategy}, "
            f"size={chunk_size}, overlap={chunk_overlap}"
        )

    def chunk_document(self, document: ProcessedDocument) -> List[DocumentChunk]:
        logger.info(
            f"Chunking document {document.metadata.filename} "
            f"with strategy={self.strategy}"
        )

        if self.strategy == "fixed":
            chunks = self._fixed_size_chunking(document)
        elif self.strategy == "semantic":
            chunks = self._semantic_chunking(document)
        elif self.strategy == "hybrid":
            chunks = self._hybrid_chunking(document)
        else:
            raise ValueError(f"Unknown chunking strategy: {self.strategy}")

        logger.info(
            f"Created {len(chunks)} chunks | "
            f"avg={np.mean([len(c.content) for c in chunks]):.0f} chars | "
            f"range={min(len(c.content) for c in chunks)}–"
            f"{max(len(c.content) for c in chunks)} chars"
        )
        return chunks

    # ---- implementations ----

    def _fixed_size_chunking(self, document: ProcessedDocument) -> List[DocumentChunk]:
        text = document.content
        n = len(text)
        chunks: List[DocumentChunk] = []

        start = 0
        idx = 0
        while start < n:
            end = min(start + self.chunk_size, n)
            chunk_text = text[start:end].strip()
            if len(chunk_text) < self.min_chunk_size:
                break

            meta = ChunkMetadata(
                parent_document_id=document.metadata.filename,
                chunk_index=idx,
                start_char=start,
                end_char=end,
                token_count=self._count_tokens(chunk_text),
            )
            chunks.append(DocumentChunk(content=chunk_text, metadata=meta))

            idx += 1
            if end == n:
                break
            start = max(0, end - self.chunk_overlap)

        return chunks

    def _semantic_chunking(self, document: ProcessedDocument) -> List[DocumentChunk]:
        """Very simple semantic chunking: split on double newlines (paragraphs)."""
        text = document.content
        raw_blocks = [b.strip() for b in text.split("\n\n") if b.strip()]

        chunks: List[DocumentChunk] = []
        offset = 0
        idx = 0

        for block in raw_blocks:
            if len(block) < self.min_chunk_size:
                continue

            start = text.find(block, offset)
            if start == -1:
                start = offset
            end = start + len(block)

            meta = ChunkMetadata(
                parent_document_id=document.metadata.filename,
                chunk_index=idx,
                start_char=start,
                end_char=end,
                token_count=self._count_tokens(block),
            )
            chunks.append(DocumentChunk(content=block, metadata=meta))

            idx += 1
            offset = end

        return chunks

    def _hybrid_chunking(self, document: ProcessedDocument) -> List[DocumentChunk]:
        """
        Paragraph-based, but splits paragraphs that are too long
        into fixed-size pieces.
        """
        text = document.content
        raw_blocks = [b.strip() for b in text.split("\n\n") if b.strip()]

        chunks: List[DocumentChunk] = []
        offset = 0
        idx = 0

        for block in raw_blocks:
            start_block = text.find(block, offset)
            if start_block == -1:
                start_block = offset

            if len(block) <= self.max_chunk_size:
                # use whole paragraph as one chunk if it's big enough
                if len(block) >= self.min_chunk_size:
                    end_block = start_block + len(block)
                    meta = ChunkMetadata(
                        parent_document_id=document.metadata.filename,
                        chunk_index=idx,
                        start_char=start_block,
                        end_char=end_block,
                        token_count=self._count_tokens(block),
                    )
                    chunks.append(DocumentChunk(content=block, metadata=meta))
                    idx += 1
                    offset = end_block
                continue

            # paragraph too big -> slice into sub-chunks
            local_start = 0
            while local_start < len(block):
                local_end = min(local_start + self.chunk_size, len(block))
                piece = block[local_start:local_end].strip()
                if len(piece) < self.min_chunk_size:
                    break

                global_start = start_block + local_start
                global_end = start_block + local_end

                meta = ChunkMetadata(
                    parent_document_id=document.metadata.filename,
                    chunk_index=idx,
                    start_char=global_start,
                    end_char=global_end,
                    token_count=self._count_tokens(piece),
                )
                chunks.append(DocumentChunk(content=piece, metadata=meta))

                idx += 1
                if local_end == len(block):
                    break
                local_start = max(0, local_end - self.chunk_overlap)

            offset = start_block + len(block)

        return chunks

    # ---- utility ----

    def _count_tokens(self, text: str) -> int:
        """Lightweight token count approximation."""
        return len(text.split())
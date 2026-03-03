"""
Document ingestion and chunking functionality
"""
import io
import uuid
from typing import List, Dict, Any, Optional
import pdfplumber
import docx
import markdown
from PIL import Image
import base64
import requests

from .config import Config
from .vision import VisionProcessor
# existing imports...
from .advanced_ingest import (
    AdvancedPDFProcessor,
    IntelligentChunker,
    ProcessedDocument,
    DocumentChunk,
)


class DocumentProcessor:
    """Handles document ingestion and text extraction"""
    
    def __init__(self):
        self.vision_processor = VisionProcessor()
    
    def extract_text_from_pdf(self, file_content: bytes) -> str:
        """Extract text from PDF file"""
        try:
            with pdfplumber.open(io.BytesIO(file_content)) as pdf:
                text = ""
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
                return text
        except Exception as e:
            print(f"Error extracting text from PDF: {e}")
            return ""
    
    def extract_text_from_docx(self, file_content: bytes) -> str:
        """Extract text from DOCX file"""
        try:
            doc = docx.Document(io.BytesIO(file_content))
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            print(f"Error extracting text from DOCX: {e}")
            return ""
    
    def extract_text_from_txt(self, file_content: bytes) -> str:
        """Extract text from TXT file"""
        try:
            return file_content.decode('utf-8')
        except UnicodeDecodeError:
            try:
                return file_content.decode('latin-1')
            except Exception as e:
                print(f"Error extracting text from TXT: {e}")
                return ""
    
    def extract_text_from_txt_path(self, file_path: str) -> str:
        """Extract text from a .txt file path with robust error handling"""
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
            
            if not text.strip():
                print(f"[WARN] TXT file {file_path} is empty.")
                return ""
            else:
                print(f"[INFO] Extracted {len(text)} characters from {file_path}")
                return text
                
        except Exception as e:
            print(f"[ERROR] Failed to read {file_path}: {e}")
            return ""
    
    def extract_text_from_markdown(self, file_content: bytes) -> str:
        """Extract text from Markdown file"""
        try:
            text = file_content.decode('utf-8')
            # Convert markdown to plain text
            html = markdown.markdown(text)
            # Simple HTML tag removal
            import re
            clean_text = re.sub('<[^<]+?>', '', html)
            return clean_text
        except Exception as e:
            print(f"Error extracting text from Markdown: {e}")
            return ""
    
    def extract_text_from_image(self, file_content: bytes, filename: str) -> str:
        """Extract description from image using vision model"""
        try:
            # Convert image to base64 for API call
            image_base64 = base64.b64encode(file_content).decode('utf-8')
            caption = self.vision_processor.generate_caption(image_base64)
            return f"[Image: {filename}] {caption}"
        except Exception as e:
            print(f"Error extracting text from image: {e}")
            return f"[Image: {filename}] Unable to process image"
    
    def process_file(self, file_content: bytes, filename: str) -> str:
        """Process a single file and extract text"""
        file_extension = filename.lower().split('.')[-1] if '.' in filename else ''
        
        if file_extension == 'pdf':
            return self.extract_text_from_pdf(file_content)
        elif file_extension in ['docx', 'doc']:
            return self.extract_text_from_docx(file_content)
        elif file_extension == 'txt':
            return self.extract_text_from_txt(file_content)
        elif file_extension in ['md', 'markdown']:
            return self.extract_text_from_markdown(file_content)
        elif file_extension in ['png', 'jpg', 'jpeg', 'gif', 'bmp']:
            return self.extract_text_from_image(file_content, filename)
        else:
            print(f"Unsupported file type: {file_extension}")
            return ""


class TextChunker:
    """Handles text chunking for RAG"""
    
    def __init__(self, chunk_size: int = None, overlap: int = None):
        self.chunk_size = chunk_size or Config.CHUNK_SIZE
        self.overlap = overlap or Config.CHUNK_OVERLAP
        self.org_name = "TechNova Solutions Pvt. Ltd."

    def infer_department(self, filename: str) -> str:
        filename = filename.lower()
        if "hr" in filename:
            return "HR"
        elif "finance" in filename:
            return "Finance"
        elif "security" in filename:
            return "IT Security"
        elif "cyber" in filename:
            return "Cybersecurity"
        else:
            return "General"

    def clean_doc_name(self, filename: str) -> str:
        # Remove extension + underscores, make it pretty
        name = filename
        if "." in name:
            name = name.rsplit(".", 1)[0]
        return name.replace("_", " ").title()

    def chunk_text(self, text: str, source: str, file_type: str) -> List[Dict[str, Any]]:
        """Split raw text into overlapping character-based chunks with rich metadata."""
        if not text.strip():
            return []

        chunks: List[Dict[str, Any]] = []
        start = 0
        text_length = len(text)

        # 🔹 Infer metadata once per file
        department = self.infer_department(source)
        document_name = self.clean_doc_name(source)

        while start < text_length:
            end = min(start + self.chunk_size, text_length)
            chunk_text = text[start:end]

            chunk_metadata: Dict[str, Any] = {
                "id": str(uuid.uuid4()),
                "text": chunk_text,

                # 🔥 Enterprise-level metadata
                "org_name": self.org_name,
                "department": department,
                "doc_name": document_name,
                "source_file": source,
                "file_type": file_type,
                "chunk_index": len(chunks),

                "meta": {
                    "char_count": len(chunk_text),
                    "start_char": start,
                    "end_char": end,
                },
            }

            chunks.append(chunk_metadata)

            if end == text_length:
                break

            # Overlap so context isn’t cut abruptly
            start = end - self.overlap

        return chunks


class DocumentIngester:
    """Main document ingestion orchestrator"""
    
    def __init__(self):
        # existing simple processor for txt/docx/md/images
        self.processor = DocumentProcessor()
        self.chunker = TextChunker()

        # advanced pipeline: used for big PDFs
        self.pdf_processor = AdvancedPDFProcessor()
        self.intelligent_chunker = IntelligentChunker(strategy="hybrid")
    
    def ingest_file(self, file_content: bytes, filename: str) -> List[Dict[str, Any]]:
        """Ingest a single file and return chunks"""

        file_extension = filename.lower().split(".")[-1] if "." in filename else ""

        # ---- Advanced path: PDFs handled with AdvancedPDFProcessor + IntelligentChunker ----
        if file_extension == "pdf":
            try:
                processed_doc: ProcessedDocument = self.pdf_processor.load_pdf_bytes(
                    file_content, filename
                )
            except Exception as e:
                print(f"[ERROR] Failed to process PDF {filename} with advanced pipeline: {e}")
                return []

            # Use intelligent chunker
            doc_chunks: List[DocumentChunk] = self.intelligent_chunker.chunk_document(
                processed_doc
            )

            chunks: List[Dict[str, Any]] = []
            for idx, ch in enumerate(doc_chunks):
                chunk_text = ch.content
                meta = ch.metadata

                chunk_record = {
                    "id": meta.chunk_id,
                    "text": chunk_text,
                    "source": processed_doc.metadata.filename,
                    "chunk_index": meta.chunk_index,
                    "file_type": "pdf",
                    "meta": {
                        "char_count": len(chunk_text),
                        "start_char": meta.start_char,
                        "end_char": meta.end_char,
                        "token_count": meta.token_count,
                        "parent_document_id": meta.parent_document_id,
                    },
                }
                chunks.append(chunk_record)

            print(f"Processed PDF {filename} with advanced pipeline: {len(chunks)} chunks created")
            return chunks

        # ---- Default path: existing logic for txt/docx/md/images ----
        text = self.processor.process_file(file_content, filename)

        if not text:
            print(f"No text extracted from {filename}")
            return []

        # For non-PDFs we keep old behaviour
        chunks = self.chunker.chunk_text(text, filename, file_extension or "unknown")

        print(f"Processed {filename}: {len(chunks)} chunks created")
        return chunks
    
    def ingest_multiple_files(self, files: List[tuple]) -> List[Dict[str, Any]]:
        """Ingest multiple files and return all chunks"""
        all_chunks = []
        
        for file_content, filename in files:
            chunks = self.ingest_file(file_content, filename)
            all_chunks.extend(chunks)
        
        return all_chunks

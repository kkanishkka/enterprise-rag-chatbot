# Multimodal Enterprise Knowledge Assistant

A powerful RAG (Retrieval-Augmented Generation) based knowledge assistant built with Streamlit that allows you to upload company documents and chat with them using AI. Supports text documents (PDF, DOCX, TXT, Markdown) and images with multimodal understanding.

## Features

- 📄 **Multi-format document support**: PDF, DOCX, TXT, Markdown
- 🖼️ **Image understanding**: PNG, JPG, JPEG with AI-powered captioning
- 🤖 **Dual LLM support**: Groq (primary) with Ollama fallback
- 🔍 **Semantic search**: ChromaDB vector database with embeddings
- 💬 **Interactive chat**: Streamlit-based conversational interface
- 📚 **Source citations**: See document sources for each answer
- 🔄 **Automatic fallback**: Seamlessly switches between LLM providers

## Tech Stack

- **Frontend**: Streamlit
- **Vector Database**: ChromaDB
- **Embeddings**: HuggingFace Sentence Transformers
- **Vision Model**: HuggingFace Inference API
- **LLM**: Groq API + Ollama (local fallback)
- **Document Processing**: pdfplumber, python-docx, markdown

## Installation

### 1. Clone the repository
```bash
git clone <repository-url>
cd chatbot
```

### 2. Create virtual environment (recommended)
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up environment variables
```bash
# Copy the example environment file
cp .env.example .env

# Edit .env with your API keys
# You'll need at minimum:
# - HF_API_TOKEN (from HuggingFace)
# - GROQ_API_KEY (from Groq)
```

### 5. (Optional) Set up Ollama for local LLM fallback
```bash
# Install Ollama (https://ollama.ai)
# Pull a model
ollama pull llama3

# Start Ollama server
ollama serve
```

## Configuration

### Required API Keys

1. **HuggingFace API Token**:
   - Get it from: https://huggingface.co/settings/tokens
   - Required for embeddings and vision models

2. **Groq API Key**:
   - Get it from: https://console.groq.com/keys
   - Primary LLM provider

### Optional Configuration

- **Ollama**: Local LLM fallback (requires Ollama installation)
- **Custom models**: Configure different embedding/vision models in `.env`

## Usage

### 1. Start the application
```bash
streamlit run app.py
```

### 2. Upload documents
- Use the sidebar to upload your documents
- Supported formats: PDF, DOCX, TXT, MD, PNG, JPG, JPEG
- Click "Ingest Documents" to process them

### 3. Chat with your documents
- Ask questions in the chat interface
- Optionally upload images along with questions
- View sources for each answer

## Project Structure

```
chatbot/
├── app.py                 # Main Streamlit application
├── rag/                   # RAG system modules
│   ├── __init__.py
│   ├── config.py          # Configuration and environment variables
│   ├── ingest.py          # Document ingestion and chunking
│   ├── embedder.py        # HuggingFace embedding wrapper
│   ├── vision.py          # Vision model wrapper
│   ├── vector_store.py    # ChromaDB wrapper
│   ├── llm.py            # Groq + Ollama wrappers
│   └── retrieval.py       # RAG pipeline assembly
├── .env.example           # Environment variables template
├── requirements.txt        # Python dependencies
└── README.md             # This file
```

## How It Works

### Document Ingestion
1. **Text Extraction**: Extracts text from various file formats
2. **Image Processing**: Generates captions for images using vision models
3. **Chunking**: Splits documents into manageable chunks with overlap
4. **Embedding**: Converts text chunks to vector embeddings
5. **Storage**: Stores embeddings and metadata in ChromaDB

### Question Answering
1. **Question Processing**: Embeds user question (and image if provided)
2. **Retrieval**: Finds relevant document chunks using similarity search
3. **Context Building**: Constructs context from retrieved chunks
4. **LLM Generation**: Uses Groq (or Ollama fallback) to generate answer
5. **Response**: Returns answer with source citations

## Troubleshooting

### Common Issues

1. **Missing API Keys**:
   - Ensure `.env` file is properly configured
   - Check that required tokens are set

2. **Ollama Connection Issues**:
   - Verify Ollama is running: `ollama serve`
   - Check model availability: `ollama list`
   - Ensure correct model name in `.env`

3. **Document Processing Errors**:
   - Some PDFs may be scanned images (text extraction fails)
   - Large files may timeout - try smaller documents first

4. **Memory Issues**:
   - ChromaDB stores embeddings locally - ensure sufficient disk space
   - Large document collections may require more RAM

### Debug Mode

Add print statements or use Streamlit's st.write() for debugging. The system includes error handling and fallback mechanisms.

## API Limits and Considerations

- **HuggingFace**: Rate limits apply to free tier
- **Groq**: Rate limits and token quotas
- **Ollama**: Limited by local hardware resources
- **ChromaDB**: Local storage - consider disk space for large document sets

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is licensed under the MIT License.

## Support

For issues and questions:
1. Check the troubleshooting section
2. Verify your configuration
3. Ensure all dependencies are installed
4. Test API connections individually

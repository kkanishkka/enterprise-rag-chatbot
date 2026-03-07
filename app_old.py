"""
Multimodal Enterprise Knowledge Assistant - Streamlit Application
"""
import streamlit as st
import base64
import io
from typing import List, Tuple, Optional
import time

from rag.retrieval import RAGPipeline
from rag.config import Config


def initialize_session_state():
    """Initialize Streamlit session state"""
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    if 'rag_pipeline' not in st.session_state:
        st.session_state.rag_pipeline = RAGPipeline()
    if 'config_validated' not in st.session_state:
        st.session_state.config_validated = False


def validate_config():
    """Validate configuration and show warnings"""
    if not st.session_state.config_validated:
        if not Config.validate_config():
            st.error("⚠️ Missing required environment variables. Please check your .env file.")
            st.info("Required variables: HF_API_TOKEN, GROQ_API_KEY")
            return False
        st.session_state.config_validated = True
    return True


def render_sidebar():
    """Render the sidebar with document ingestion"""
    with st.sidebar:
        st.title("📄 Documents")
        
        # File uploader
        uploaded_files = st.file_uploader(
            "Upload documents",
            type=['pdf', 'docx', 'txt', 'md', 'png', 'jpg', 'jpeg'],
            accept_multiple_files=True,
            help="Supported formats: PDF, DOCX, TXT, Markdown, PNG, JPG"
        )
        
        # Ingest button
        if st.button("🚀 Ingest Documents", type="primary", disabled=not uploaded_files):
            ingest_documents(uploaded_files)
        
        # Clear documents button
        if st.button("🗑️ Clear All Documents", type="secondary"):
            clear_documents()
        
        # Show stats
        st.divider()
        show_stats()


def ingest_documents(uploaded_files):
    """Process uploaded documents"""
    if not uploaded_files:
        st.warning("Please upload files first.")
        return
    
    # Prepare files for ingestion
    files = []
    for uploaded_file in uploaded_files:
        file_content = uploaded_file.read()
        files.append((file_content, uploaded_file.name))
    
    # Show progress
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    status_text.text("Processing documents...")
    progress_bar.progress(25)
    
    # Ingest documents
    result = st.session_state.rag_pipeline.ingest_documents(files)
    
    progress_bar.progress(75)
    status_text.text("Finalizing...")
    
    if result['success']:
        st.success(f"✅ {result['message']}")
        progress_bar.progress(100)
        status_text.text("Done!")
    else:
        st.error(f"❌ {result['message']}")
    
    # Clear progress after a delay
    time.sleep(2)
    progress_bar.empty()
    status_text.empty()


def clear_documents():
    """Clear all documents from the system"""
    if st.session_state.rag_pipeline.clear_documents():
        st.success("✅ All documents cleared")
        # Clear chat history as well
        st.session_state.messages = []
        st.rerun()
    else:
        st.error("❌ Failed to clear documents")


def show_stats():
    """Show system statistics"""
    stats = st.session_state.rag_pipeline.get_stats()
    
    st.subheader("📊 System Status")
    
    # Vector store stats
    vector_stats = stats['vector_store']
    if 'error' not in vector_stats:
        st.metric("Documents", vector_stats.get('document_count', 0))
    else:
        st.error("Vector store error")
    
    # LLM status
    llm_status = stats['llm_backends']
    st.subheader("🤖 LLM Backends")
    
    if llm_status.get('groq', False):
        st.success("✅ Groq: Available")
    else:
        st.warning("⚠️ Groq: Unavailable")
    
    if llm_status.get('ollama', False):
        st.success("✅ Ollama: Available")
    else:
        st.warning("⚠️ Ollama: Unavailable")


def render_chat_interface():
    """Render the main chat interface"""
    st.title("🏢 Enterprise Knowledge Assistant")
    
    # Check if documents are available
    if st.session_state.rag_pipeline.is_empty():
        st.info("👋 Welcome! Please upload some documents from the sidebar to get started.")
        return
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Show sources for assistant messages
            if message["role"] == "assistant" and "sources" in message:
                with st.expander("📚 Sources"):
                    for i, source in enumerate(message["sources"], 1):
                        st.markdown(f"**Source {i}:** {source['metadata'].get('source', 'Unknown')}")
                        st.markdown(f"**Similarity:** {source['similarity_score']:.2f}")
                        st.markdown(f"**Preview:** {source['text'][:200]}...")
                        st.divider()
    
    # Chat input with optional image
    with st.container():
        col1, col2 = st.columns([4, 1])
        
        with col1:
            question = st.chat_input("Ask a question about your documents...")
        
        with col2:
            uploaded_image = st.file_uploader(
                "📷 Image",
                type=['png', 'jpg', 'jpeg'],
                label_visibility="collapsed",
                key="chat_image_uploader"
            )
    
    # Handle user input
    if question:
        process_user_question(question, uploaded_image)


def process_user_question(question: str, uploaded_image):
    """Process user question and generate response"""
    # Add user message to chat
    user_message = {"role": "user", "content": question}
    if uploaded_image:
        user_message["content"] += f" 📷 (Image: {uploaded_image.name})"
    
    st.session_state.messages.append(user_message)
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(user_message["content"])
        if uploaded_image:
            st.image(uploaded_image)
    
    # Generate response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.text("Thinking...")
        
        # Process image if provided
        image_base64 = None
        if uploaded_image:
            image_bytes = uploaded_image.read()
            image_base64 = base64.b64encode(image_bytes).decode('utf-8')
        
        # Get response from RAG pipeline
        result = st.session_state.rag_pipeline.process_question(question, image_base64)
        
        # Display response
        answer = result['answer']
        sources = result.get('sources', [])
        
        message_placeholder.markdown(answer)
        
        # Add sources to message
        assistant_message = {"role": "assistant", "content": answer, "sources": sources}
        st.session_state.messages.append(assistant_message)


def render_main():
    """Main application renderer"""
    st.set_page_config(
        page_title="Enterprise Knowledge Assistant",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS
    st.markdown("""
    <style>
    .stChatMessage {
        border-radius: 10px;
        padding: 10px;
        margin: 5px 0;
    }
    .stChatMessage[data-testid="chat-message-container-user"] {
        background-color: #E3F2FD;
    }
    .stChatMessage[data-testid="chat-message-container-assistant"] {
        background-color: #F5F5F5;
    }
    </style>
    """, unsafe_allow_html=True)
    
    initialize_session_state()
    
    if not validate_config():
        st.stop()
    
    render_sidebar()
    render_chat_interface()


if __name__ == "__main__":
    render_main()

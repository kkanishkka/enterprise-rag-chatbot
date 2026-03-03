"""
Multimodal Enterprise Knowledge Assistant - Streamlit Application
Offline ingestion version with fast chat interface + optional image input
"""
import streamlit as st
import base64
from typing import Optional, Any
import time

from rag.retrieval import RAGPipeline
from rag.config import Config


def initialize_session_state():
    """Initialize Streamlit session state"""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "rag_pipeline" not in st.session_state:
        st.session_state.rag_pipeline = RAGPipeline()
    if "config_validated" not in st.session_state:
        st.session_state.config_validated = False
    if "use_groq" not in st.session_state:
        st.session_state.use_groq = False


def validate_config():
    """Validate configuration and show warnings"""
    if not st.session_state.config_validated:
        hf_token = getattr(Config, "HF_API_TOKEN", None)
        groq_key = getattr(Config, "GROQ_API_KEY", None)

        if not hf_token:
            st.error(
                "⚠️ HF_API_TOKEN is not set. Hugging Face embeddings will not work. "
                "Please set HF_API_TOKEN in your .env file."
            )
        if not groq_key:
            st.info(
                "ℹ️ GROQ_API_KEY not set. Cloud (Groq) backend will be unavailable; "
                "you can still use local Ollama."
            )

        st.session_state.config_validated = True
    return True


def render_sidebar():
    """Render sidebar with system info and LLM backend selector"""
    with st.sidebar:
        st.title("🤖 System Settings")

        # LLM Backend Selector
        st.subheader("LLM Backend")
        backend_choice = st.radio(
            "Choose LLM backend:",
            [
                "Local (Ollama – default, cheaper)",
                "Cloud (Groq with Ollama fallback)",
            ],
            index=0,
            help="Local uses only Ollama (no network). Cloud tries Groq first, then falls back to Ollama.",
        )

        # Set the use_groq flag based on selection
        st.session_state.use_groq = backend_choice.startswith("Cloud")

        if st.session_state.use_groq:
            st.info("🌐 Using Groq + Ollama fallback")
        else:
            st.info("🏠 Using Ollama only")

        st.divider()

        # System Status
        st.subheader("📊 System Status")

        stats = st.session_state.rag_pipeline.get_stats()

        # Check if documents are available
        if st.session_state.rag_pipeline.is_empty():
            st.error("❌ No documents found in vector store")
            st.warning("Please run: `python offline_ingest.py` to ingest files from `data/` folder.")
        else:
            st.success("✅ Documents loaded")

            # Show vector store stats
            vector_stats = stats.get("vector_store", {})
            if "error" not in vector_stats:
                st.metric("Documents", vector_stats.get("document_count", 0))

        # LLM Backend Status
        st.subheader("🔧 Backend Status")
        llm_status = stats.get("llm_backends", {})

        if llm_status.get("ollama", False):
            st.success("✅ Ollama: Available")
        else:
            st.warning("⚠️ Ollama: Unavailable")

        if llm_status.get("groq", False):
            st.success("✅ Groq: Available")
        else:
            st.warning("⚠️ Groq: Unavailable")

        st.divider()

        # Instructions
        st.subheader("📋 Instructions")
        st.markdown(
            """
        **1. Ingest Documents (run in terminal):**
        ```bash
        python offline_ingest.py
        ```

        **2. Add files to:**
        `./data/` folder

        **Supported formats:**
        - .txt
        - .md  
        - .pdf  

        **3. Then:**
        ```bash
        streamlit run app.py
        ```

        **4. Ask questions below (optionally with an image).**
        """
        )


def render_chat_interface():
    """Render main chat interface with optional image upload"""
    st.title("🏢 Enterprise Knowledge Assistant")

    # Check if documents are available
    if st.session_state.rag_pipeline.is_empty():
        st.warning("👋 Welcome! No documents found in vector store.")
        st.info("Please run `python offline_ingest.py` to ingest files from `data/` folder.")
        st.markdown(
            """
        ### Quick Start:
        1. Create a `data/` folder
        2. Add your documents (.txt, .md, .pdf)
        3. Run: `python offline_ingest.py`
        4. Refresh this page
        """
        )
        return

    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            # Show sources for assistant messages
            if message["role"] == "assistant" and message.get("sources"):
                with st.expander("📚 Sources"):
                    for i, source in enumerate(message["sources"], 1):
                        st.markdown(
                            f"**Source {i}:** {source['metadata'].get('source', 'Unknown')}"
                        )
                        st.markdown(
                            f"**Similarity:** {source.get('similarity_score', 0):.2f}"
                        )
                        st.markdown(f"**Preview:** {source.get('text', '')[:200]}...")
                        st.divider()

                # Show which LLM was used
                if message.get("used_llm"):
                    llm_info = message["used_llm"]
                    if llm_info == "groq":
                        st.caption("🌐 Answered using Groq")
                    elif llm_info == "ollama":
                        st.caption("🏠 Answered using Ollama")
                    else:
                        st.caption("❓ Answer generation failed")

    # Chat input + image upload
    with st.container():
        col1, col2 = st.columns([4, 1])

        with col1:
            question = st.chat_input("Ask a question about your documents...")

        with col2:
            uploaded_image = st.file_uploader(
                "📷",
                type=["png", "jpg", "jpeg"],
                label_visibility="collapsed",
                key="chat_image",
                help="Optional: attach an image (screenshot, photo of document, etc.)",
            )

    # Handle user input
    if question:
        process_user_question(question, uploaded_image)


def process_user_question(question: str, uploaded_image: Optional[Any] = None):
    """Process user question and generate response (with optional image)"""
    # Build user message content
    user_content = question
    if uploaded_image:
        user_content += f" 📷 (Image: {uploaded_image.name})"

    user_message = {"role": "user", "content": user_content}
    st.session_state.messages.append(user_message)

    # Display user message
    with st.chat_message("user"):
        st.markdown(user_message["content"])
        if uploaded_image:
            st.image(uploaded_image)

    # Prepare image as base64 (if provided)
    image_base64 = None
    if uploaded_image:
        # Use getvalue() so we can both display and encode reliably
        image_bytes = uploaded_image.getvalue()
        image_base64 = base64.b64encode(image_bytes).decode("utf-8")

    # Generate response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.text("Thinking...")

        # Get response from RAG pipeline
        use_groq = st.session_state.get("use_groq", False)
        try:
            result = st.session_state.rag_pipeline.process_question(
                question, image_base64, use_groq
            )
        except Exception as e:
            message_placeholder.error(
                f"Sorry, I encountered an error while generating a response: {e}"
            )
            # Still log assistant message so chat flow continues
            assistant_message = {
                "role": "assistant",
                "content": "Sorry, I encountered an error while generating a response.",
                "sources": [],
                "used_llm": "none",
            }
            st.session_state.messages.append(assistant_message)
            return

        # Extract fields
        answer = result.get("answer")
        sources = result.get("sources", [])
        used_llm = result.get("used_llm", "none")

        if answer:
            message_placeholder.markdown(answer)
        else:
            message_placeholder.error(
                "Sorry, I encountered an error while generating a response."
            )

        # Add assistant message to session state
        assistant_message = {
            "role": "assistant",
            "content": answer
            or "Sorry, I encountered an error while generating a response.",
            "sources": sources,
            "used_llm": used_llm,
        }
        st.session_state.messages.append(assistant_message)


def render_main():
    """Main application renderer"""
    st.set_page_config(
        page_title="Enterprise Knowledge Assistant",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Custom CSS
    st.markdown(
        """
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
    """,
        unsafe_allow_html=True,
    )

    initialize_session_state()

    if not validate_config():
        st.stop()

    render_sidebar()
    render_chat_interface()


if __name__ == "__main__":
    render_main()
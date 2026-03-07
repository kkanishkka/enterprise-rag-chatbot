# rag_core.py
import os
import json
import textwrap
import chromadb
import requests

# === CONFIG ====================================================================

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "enterprise_knowledge"

HF_API_URL = (
    "https://router.huggingface.co/hf-inference/models/"
    "sentence-transformers/all-MiniLM-L6-v2/pipeline/feature-extraction"
)

HF_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2"


# === EMBEDDING (QUERY) =========================================================

def embed_query(text: str):
    if not HF_TOKEN:
        raise RuntimeError(
            "HUGGINGFACEHUB_API_TOKEN is not set. "
            "Set it in your environment before running this script."
        )

    headers = {
        "Authorization": f"Bearer {HF_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {"inputs": text}

    resp = requests.post(HF_API_URL, headers=headers, data=json.dumps(payload), timeout=60)
    resp.raise_for_status()

    data = resp.json()

    # Case 1: already a 1D vector
    if isinstance(data, list) and data and isinstance(data[0], (int, float)):
        return data

    # Case 2: batch [[...]]
    if isinstance(data, list) and data and isinstance(data[0], list):
        return data[0]

    raise RuntimeError(
        f"Unexpected HF response format (type {type(data)}): {str(data)[:200]}"
    )


# === CHROMA RETRIEVAL ==========================================================

def get_collection():
    """
    Connect to the existing Chroma DB and return the enterprise_knowledge collection.
    """
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_collection(name=COLLECTION_NAME)
    return collection


def retrieve_context(question: str, k: int = 5) -> str:
    """
    Embed the question, query Chroma, and return a nicely formatted context string.
    """
    collection = get_collection()
    q_emb = embed_query(question)

    results = collection.query(
        query_embeddings=[q_emb],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    blocks = []
    for doc, meta, dist in zip(docs, metas, dists):
        source = meta.get("source", "unknown")
        page = meta.get("page", "n/a")
        block = textwrap.dedent(f"""
        [Source: {source} | page {page} | distance {dist:.4f}]
        {doc}
        """).strip()
        blocks.append(block)

    if not blocks:
        return ""

    return "\n\n---\n\n".join(blocks)


# === OLLAMA CHAT ===============================================================

def ask_ollama_with_context(question: str, context: str) -> str:
    """
    Call Ollama (llama3.2) with the retrieved context + user question.
    """
    system_prompt = (
        "You are an enterprise knowledge assistant for internal company policies, "
        "security, legal, HR, IT, and responsible AI. "
        "Answer ONLY using the provided context. "
        "Do not combine unrelated policies."
        "Do not infer beyond the retrieved text."
        "If the answer is not clearly in the context, say you don't know. "
        "Always mention which sources you used like [source.pdf, page X]."
    )

    user_content = textwrap.dedent(f"""
    Context:
    {context or "(no relevant context found)"}

    User question:
    {question}
    """)

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "stream": False,
    }

    resp = requests.post(OLLAMA_URL, json=payload, timeout=600)
    resp.raise_for_status()
    data = resp.json()
    return data["message"]["content"]


def answer_question(question: str, k: int = 5) -> str:
    """
    High-level helper: question -> retrieve -> call Ollama -> return answer text.
    """
    context = retrieve_context(question, k=k)
    return ask_ollama_with_context(question, context)
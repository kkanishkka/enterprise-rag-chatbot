import os
import json
import chromadb
import requests

# === CONFIG ====================================================================

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "enterprise_knowledge"

HF_API_URL = (
    "https://router.huggingface.co/hf-inference/models/"
    "sentence-transformers/all-MiniLM-L6-v2/pipeline/feature-extraction"
)

# Make sure this is set in your environment like you did for offline_ingest
HF_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")

# === EMBEDDING FUNCTION (HF ROUTER, SAME AS INGEST) ============================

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

    # Case 1: response is already a 1D vector: [f1, f2, ..., fn]
    if isinstance(data, list) and data and isinstance(data[0], (int, float)):
        return data

    # Case 2: response is a batch: [[f1, f2, ..., fn]]
    if isinstance(data, list) and data and isinstance(data[0], list):
        return data[0]

    # Anything else = unexpected
    raise RuntimeError(f"Unexpected HF response format (type {type(data)}): {str(data)[:200]}")
# === RAG QUERY TEST ============================================================

def main():
    # 1. Connect to Chroma
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    # We DON'T pass an embedding_function here, because we are providing
    # query_embeddings manually.
    collection = client.get_collection(name=COLLECTION_NAME)

    # 2. Define a test query
    query = "What is GDPR and what are its key principles?"
    print(f"\n🔍 Query: {query}\n")

    # 3. Embed the query using the same HF model as ingestion
    print("📦 Getting query embedding from HF router...")
    query_embedding = embed_query(query)

    # 4. Query Chroma using the embedding
    print("📚 Querying Chroma collection...\n")
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3,
        include=["documents", "metadatas", "distances"],
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]
    ids   = results.get("ids", [[]])[0]

    if not docs:
        print("⚠️ No documents returned. Check that the collection name and path are correct.")
        return

    for i, (doc, meta, dist, _id) in enumerate(zip(docs, metas, dists, ids), start=1):
        source = meta.get("source", "unknown")
        page = meta.get("page", "n/a")

        print("=" * 80)
        print(f"Result {i} | id={_id}")
        print(f"Source: {source} | Page: {page} | Distance: {dist:.4f}")
        print("-" * 80)
        print(doc[:600].replace("\n", " "), "...")
        print()

if __name__ == "__main__":
    main()
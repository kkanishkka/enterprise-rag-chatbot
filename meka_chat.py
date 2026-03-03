# meka_chat.py
from rag_core import answer_question

if __name__ == "__main__":
    print("🔹 MEKA – Enterprise Knowledge Assistant (RAG + Ollama) 🔹")
    print("Type 'exit' to quit.\n")

    while True:
        q = input("❓ You: ").strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break

        try:
            ans = answer_question(q, k=5)
        except Exception as e:
            print(f"\n⚠️ Error: {e}\n")
            continue

        print("\n🧠 MEKA:\n")
        print(ans)
        print()
        
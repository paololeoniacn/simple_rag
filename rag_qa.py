import sys
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from llama_cpp import Llama

CHROMA_PATH = "chroma_storage"
MODEL_PATH  = "models/mistral-7b-instruct.Q4_K_M.gguf"

# 1. carica embedder e DB
embedder = SentenceTransformer("sentence-transformers/distiluse-base-multilingual-cased-v2")
client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_or_create_collection(name="rag_docs")

# 2. carica LLM locale
llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=4096,
    n_threads=6,        # regola in base ai core effettivi CPU
    temperature=0.2,    # output più preciso
    top_p=0.9,
    repeat_penalty=1.1
)

def retrieve_context(query, k=4):
    q_emb = embedder.encode([query]).tolist()[0]
    results = collection.query(
        query_embeddings=[q_emb],
        n_results=k
    )
    # results["documents"] è lista di liste [[chunk1, chunk2,...]]
    chunks = results["documents"][0]
    metadatas = results["metadatas"][0]
    return list(zip(chunks, metadatas))

def build_prompt(question, retrieved_chunks):
    context_blocks = []
    for chunk, meta in retrieved_chunks:
        source = meta["source"]
        context_blocks.append(f"SORGENTE {source}:\n{chunk}")
    context_text = "\n\n".join(context_blocks)

    # Istruzioni al modello stile system prompt manuale
    prompt = (
        "Sei un assistente RAG. Usa solo le informazioni nel CONTENUTO seguente. "
        "Se non trovi la risposta in CONTENUTO, di' che non è presente.\n\n"
        f"CONTENUTO:\n{context_text}\n\n"
        f"DOMANDA: {question}\n\n"
        "RISPOSTA:"
    )
    return prompt

def answer(question):
    retrieved = retrieve_context(question, k=4)
    prompt = build_prompt(question, retrieved)

    output = llm(
        prompt,
        max_tokens=256,
        stop=["</s>", "DOMANDA:"]
    )
    text = output["choices"][0]["text"].strip()
    return text, retrieved

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python rag_qa.py \"la tua domanda\"")
        sys.exit(1)

    question = sys.argv[1]
    reply, retrieved = answer(question)

    print("=== RISPOSTA ===")
    print(reply)
    print("\n=== FONTI USATE ===")
    for chunk, meta in retrieved:
        print(meta["source"], "chunk", meta["chunk"])


# USAGE
'''
python build_index.py
python rag_qa.py "Chi approva i deploy su produzione?"
python rag_qa.py "Qual è la tecnologia usata per il frontend del progetto Atlas?"
python rag_qa.py "Dove devo segnalare incidenti di sicurezza?"
'''
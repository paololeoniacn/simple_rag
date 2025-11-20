import os
import glob
import uuid
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

# 1. setup embedding model
embedder = SentenceTransformer("sentence-transformers/distiluse-base-multilingual-cased-v2")

# 2. init ChromaDB (persistente su disco)
CHROMA_PATH = "chroma_storage"
client = chromadb.PersistentClient(path=CHROMA_PATH)

collection = client.get_or_create_collection(
    name="rag_docs",
    metadata={"hnsw:space": "cosine"}  # similarità coseno
)

# 3. funzione per chunking
def chunk_text(text, chunk_size=800, chunk_overlap=100):
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - chunk_overlap
    return chunks

# 4. ingest
def ingest_folder(folder_path="docs"):
    files = glob.glob(os.path.join(folder_path, "**/*"), recursive=True)
    docs = []
    metadatas = []
    ids = []

    for fpath in files:
        if os.path.isdir(fpath):
            continue
        # support solo txt/md per semplicità
        if not (fpath.endswith(".txt") or fpath.endswith(".md")):
            continue

        with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read()

        chunks = chunk_text(raw)

        for idx, chunk in enumerate(chunks):
            docs.append(chunk)
            metadatas.append({"source": fpath, "chunk": idx})
            ids.append(str(uuid.uuid4()))

    # 5. calcolo embedding e scrittura in Chroma
    embeddings = embedder.encode(docs).tolist()

    collection.add(
        documents=docs,
        metadatas=metadatas,
        embeddings=embeddings,
        ids=ids
    )

if __name__ == "__main__":
    ingest_folder("docs")
    print("Indicizzazione completata.")

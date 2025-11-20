Obiettivo: Costruire un RAG minimo (Retriever-Augmented Generation) in locale su Apple Silicon M4.

Output finale atteso: script che data una domanda risponde usando testo preso da un piccolo corpus di documenti.

Stack scelto:

* Python 3.11+
* llama.cpp / gpt4all o equivalente modello LLM quantizzato per Apple Silicon (inference locale)
* FAISS o ChromaDB per il retrieval semantico
* SentenceTransformers/all-MiniLM-L6-v2 (o similare) per gli embedding. Useremo una versione già disponibile CPU/Metal.

Nota limite: senza GPU discreta avrai latenze più alte ma è fattibile per test. Apple M4 ha accelerazione Metal che molte lib sfruttano.

Segue il piano operativo completo, in 10 fasi. Esegui in ordine. Non saltare.

────────────────

1. Prepara ambiente
   ────────────────

1.1 Installa Homebrew se non lo hai

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

1.2 Installa Python e git via brew (se non già presenti o se la tua versione Python è vecchia)

```bash
brew install python@3.11 git
```

Verifica:

```bash
python3 --version
pip3 --version
git --version
```

Obiettivo: python3 deve essere >= 3.10.

1.3 Crea una cartella di progetto

```bash
mkdir rag-minimo
cd rag-minimo
```

1.4 Crea ed attiva virtualenv

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Controlla che `(venv)` compaia nel prompt.

────────────────
2. Installa le dipendenze Python
────────────────

Useremo:

* faiss-cpu per indicizzazione vettoriale
* sentence-transformers per embedding
* chromadb come storage vettoriale semplice (opzione senza faiss manuale)
* llama-cpp-python per l'inferenza LLM quantizzato in locale

Installa build tools base (necessario per compilare alcune parti su ARM):

```bash
brew install cmake
```

Poi in venv:

```bash
pip install --upgrade pip setuptools wheel
pip install chromadb sentence-transformers faiss-cpu
pip install llama-cpp-python
```

Nota:

* se `faiss-cpu` fallisce su ARM, usa solo ChromaDB che internamente usa sqlite + hnswlib. In quel caso puoi saltare faiss. Se l'installazione di faiss va liscia lo teniamo per esperimenti futuri.

────────────────
3. Procurati un modello di embedding
────────────────

Scopo: trasformare testo → vettori numerici densi.

Useremo un modello SBERT tipo `all-MiniLM-L6-v2`, piccolo e veloce. È inglese. Se vuoi italiano migliore, puoi usare `sentence-transformers/distiluse-base-multilingual-cased-v2`. Questo copre italiano in modo decente.

Useremo quest'ultimo.

Codice concettuale:

```python
from sentence_transformers import SentenceTransformer
embedder = SentenceTransformer("sentence-transformers/distiluse-base-multilingual-cased-v2")
vec = embedder.encode(["ciao mondo"])
print(vec.shape)  # (1, 512)
```

Per ora basta sapere: `encode()` prende lista di testi e ritorna vettori float.

────────────────
4. Procurati un LLM locale
────────────────

Per RAG ti basta un modello 7B quantizzato GGUF compatibile con llama.cpp. Esempi comuni: LLaMA-like, Mistral 7B, Phi-3-mini, ecc. Piccoli modelli istruiti tipo "instruct". Scegli un modello in lingua italiana o multilingua se possibile.

Flusso tipico:

* Scarichi il file `.gguf` del modello istruction-tuned (es. `mistral-7b-instruct.Q4_K_M.gguf`) in una cartella `models/`.

Crea cartella:

```bash
mkdir models
```

Scarica manualmente da Hugging Face un modello `mistral-7b-instruct` quantizzato GGUF (formato llama.cpp). Salvalo in `models/mistral-7b-instruct.Q4_K_M.gguf`.

Nota: se non puoi per licenza aziendale o rete chiusa puoi usare un modello open Apache-2 come Mixtral Instruct o Phi-3 mini instruct quantizzato GGUF. Il requisito tecnico è: il modello deve accettare prompt stile chat (instruction-following).

llama-cpp-python caricherà quel file.

Test rapido di inferenza (placeholder codice, eseguibile dopo fase 8):

```python
from llama_cpp import Llama
llm = Llama(model_path="models/mistral-7b-instruct.Q4_K_M.gguf", n_ctx=4096, n_threads=6)
out = llm("You are a helpful assistant.\nUser: dimmi una curiosità su Roma\nAssistant:", max_tokens=128)
print(out["choices"][0]["text"])
```

Se ottieni testo, inferenza funziona.

────────────────
5. Capisci l’architettura RAG
────────────────

Pipeline domanda→risposta:

Input utente (query naturale)
→ Embed della query
→ Similarity search top-k document chunks nel database vettoriale
→ Costruzione di un prompt che include quei chunk come “contesto”
→ Passaggio del prompt al modello LLM
→ Output finale

Tu devi costruire 2 cose:
A) fase offline: ingestion / indicizzazione documenti
B) fase online: answer pipeline

────────────────
6. Prepara i documenti e fai chunking
────────────────

Crea una cartella `docs/` e mettici dentro alcuni `.txt` o `.md` o `.pdf` che vuoi interrogare. Per semplicità usa `.txt` o `.md`.

Esempio:

```bash
mkdir docs
# copia dentro manuali, FAQ interne, appunti tecnici ecc
```

Perché chunking: un LLM non può gestire un pdf intero come singolo contesto. Dividiamo in pezzi da ~500 parole con sovrapposizione di ~50 parole per mantenere coerenza locale.

Algoritmo chunking semplice:

* leggi file
* spezza ogni N caratteri
* salva ogni chunk come record con metadati (file, posizione)

────────────────
7. Costruisci lo script di indicizzazione
────────────────

Crea file `build_index.py` con il seguente codice minimo:

```python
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
```

Funzione:

* legge docs
* chunking
* embedding
* salva in `chroma_storage/`

Esegui:

```bash
python build_index.py
```

Se non vedi errori hai un database vettoriale pronto.

────────────────
8. Costruisci lo script di QA RAG
────────────────

Crea file `rag_qa.py`:

```python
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
```

Funzione:

* prende una domanda da linea di comando
* recupera i top-k chunk
* costruisce prompt con quel contesto
* interroga il modello locale
* stampa risposta e fonti

Esegui esempio:

```bash
python rag_qa.py "Qual è la procedura di deploy descritta nei documenti?"
```

Se tutto è corretto vedrai risposta e riferimenti.

────────────────
9. Test di tutto il ciclo
────────────────

9.1 Aggiungi o modifica un file in `docs/` con testo noto (esempio: “La password di staging è XYZ123…”).
9.2 Esegui `python build_index.py` di nuovo per aggiornare l’indice. Nota: questo script aggiunge duplicati. Per demo va bene. Per qualcosa di serio dovresti cancellare e rigenerare la collezione o gestire versionamento.

Per cancellare e rigenerare da zero puoi fare una volta:

```python
client.delete_collection("rag_docs")
```

oppure rimuovere `chroma_storage/` e rilanciare.

9.3 Fai una domanda al QA che richiede quei dati. Verifica che compaiano in risposta. Se il modello inventa cose che non sono nei chunk vuol dire che il prompt è da rendere più rigido (“Non inventare. Se non trovi rispondi 'non presente nei documenti' ”).

────────────────
10. Estensioni successive (facoltative ma utili)
────────────────

10.1 Normalizza formati

* Aggiungi parser PDF → testo. Usa `pypdf` o `pdfminer.six`, estrai testo, poi chunk.

10.2 Interfaccia chat

* Invece di `sys.argv`, entra in loop `while True:` che legge input utente e stampa risposta.

10.3 Citazioni riga-per-riga

* Mantieni `retrieved` e aggiungi in fondo alla risposta “Fonte: <file> chunk <n>”.

10.4 Valutazione qualitativa

* Misura `similarity` e stampa lo score. Se score basso segnala “probabilmente non so rispondere”.

10.5 Ottimizzazione performance su M4

* Riduci `n_ctx` se non ti serve contesto lungo.
* Usa quantizzazione più aggressiva tipo Q4_K_M o Q3_K_M per velocità.
* Limita `max_tokens` nelle risposte.

────────────────
Checklist rapida (riassunto operativo)
────────────────

[ ] brew install python@3.11 cmake git
[ ] python -m venv .venv && source .venv/bin/activate
[ ] pip install chromadb sentence-transformers faiss-cpu llama-cpp-python
[ ] crea `docs/` con i tuoi file di conoscenza
[ ] crea `build_index.py` e lancialo una volta
[ ] scarica un modello instruct GGUF quantizzato in `models/`
[ ] crea `rag_qa.py`
[ ] esegui `python rag_qa.py "la tua domanda"`
[ ] analizza risposta e fonti

Se completi questa checklist hai costruito il tuo primo RAG locale end-to-end su Apple Silicon M4.

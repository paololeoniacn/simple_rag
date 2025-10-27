1) Ambiente
python3 -m venv .venv
source .venv/bin/activate
brew install cmake
--
2) dipendenze Python
pip install --upgrade pip setuptools wheel
pip install chromadb sentence-transformers faiss-cpu
pip install llama-cpp-python
Lista
- faiss-cpu per indicizzazione vettoriale
- sentence-transformers per embedding
- chromadb come storage vettoriale semplice (opzione senza faiss manuale)
- llama-cpp-python per l'inferenza LLM quantizzato in locale
--
3) modello di embedding
per trasformare testo → vettori numerici densi
embedder = SentenceTransformer("sentence-transformers/distiluse-base-multilingual-cased-v2")
--
4) LLM locale
https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GGUF
mistral-7b-instruct-v0.2.Q4_K_M.gguf
Scarichi il file .gguf in models/
TESTA con test_inferece.py
--
5) architettura RAG
Pipeline domanda→risposta:
Input utente (query naturale)
→ Embed della query
→ Similarity search top-k document chunks nel database vettoriale
→ Costruzione di un prompt che include quei chunk come “contesto”
→ Passaggio del prompt al modello LLM
→ Output finale
Build:
A) fase offline: ingestion / indicizzazione documenti
B) fase online: answer pipeline
--
6) Preparare i documenti e chunking
docs/ -> .txt o .md o .pdf da interrogare
Algoritmo chunking:
leggi file
spezza ogni N caratteri 
salva ogni chunk come record con metadati (file, posizione) 
--
7) Costruisci lo script di indicizzazione
legge docs
chunking
embedding
salva in chroma_storage/
output: database vettoriale pronto.
--
8) QA RAG

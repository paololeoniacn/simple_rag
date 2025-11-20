#fai nel terminale conda activate AMINA

#il rag (retrieval augmented generated) è uno strumento di pura IA, che  tramite la prossimità semantica 
#tra gli elementi del documento, riesce a far si che il modello di IA generi una risposta che è più o meno 
#accurata rispetto al contenuto del documento. 

#import necessari 

import os

from langchain_community.document_loaders import PyPDFLoader 
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma 
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

#Una volta installati i pacchetti e definiti gli import devo andare a creare le mie configurazioni 
#vale a dire i path di lavoro, la definizione del modello, e l'embedder 

PERCORSO_PDF = "/home/ubuntu/workspace/AMINAPLAYGROUND/Rag/Astro.pdf"
MODELLO_CHAT = "gpt-oss:120b"
MODELLO_EMBEDDING = "nomic-embed-text"

def main():
    print(f"--- Avvio RAG Locale con {PERCORSO_PDF} --")
    
    if not os.path.exists(PERCORSO_PDF):
        print(f"Errore: file pdf non trovato")
        return
    
    print ("1. Caricamento del file pdf") #Una volta trovato il file pdf, si passa al caricamento e al chunking
    loader = PyPDFLoader(PERCORSO_PDF)
    docs = loader.load()
    
    print ("2. Fase di Chunking del documento") 
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    print(f"   -> Creati {len(splits)} chunk di testo")
    
    
    print("3. Creazione embeddings e vector store")
    
    embeddings = OllamaEmbeddings(model=MODELLO_EMBEDDING)
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory="./db_chroma"
    )
    
    
    print("4. Creazione della catena RAG")
    llm = ChatOllama(model=MODELLO_CHAT)
    
    retriever = vectorstore.as_retriever()
    
    # Creazione del prompt per il RAG
    prompt = ChatPromptTemplate.from_template("""Rispondi alla seguente domanda basandoti esclusivamente sul contesto fornito:

Contesto: {context}

Domanda: {question}

Risposta:""")
    
    # Funzione per formattare i documenti
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    # Creazione della chain con LCEL (LangChain Expression Language)
    qa_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    print("\n--- SISTEMA PRONTO! Scrivi 'esci' per terminare la sessione ---")
    while True:
        query = input("\nDomanda:")
        if query.lower() in ["esci", "exit", "quit"]:
            break
        risultato = qa_chain.invoke(query)
        
        print(f"\nRisposta:\n{risultato}")

if __name__ == "__main__":
    main()
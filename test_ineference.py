##################################################
# 0. CONFIGURAZIONE AMBIENTE
##################################################
import os
import sys
import glob
import contextlib
import io
import pprint
import time

IS_DEBUG_ON = False

# Opzionale: disattiva log di Metal (rumore della libreria su Apple Silicon)
os.environ["GGML_METAL_LOG_LEVEL"] = "0"
# abbassa il livello di log interno di llama.cpp
os.environ["LLAMA_LOG_LEVEL"] = "error"  # possibili: debug, info, warn, error, fatal

from llama_cpp import Llama


# helper: contesto che silenzia stdout+stderr temporaneamente
@contextlib.contextmanager
def quiet():
    if IS_DEBUG_ON:
        # modalità debug: non toccare stdout/stderr
        yield
    else:
        old_out, old_err = sys.stdout, sys.stderr
        try:
            sys.stdout = io.StringIO()
            sys.stderr = io.StringIO()
            yield
        finally:
            sys.stdout = old_out
            sys.stderr = old_err


##################################################
# 1. SCELTA DEL MODELLO
##################################################
# Obiettivo: trovare automaticamente un file .gguf dentro ./models
# Motivo: evitare di hardcodare il nome del modello

model_files = glob.glob(os.path.join("models", "*.gguf"))

if not model_files:
    raise FileNotFoundError(
        "Nessun file .gguf trovato in models/. Metti un modello quantizzato lì."
    )

# Prendiamo il primo modello trovato
# model_path = model_files[0]
##### REFACTOR ####
# Prendo il modello euristicamente meno quantizzato (più grande e più performante)
model_files.sort(key=lambda p: os.path.getsize(p), reverse=True)
model_path = model_files[0]

print("=== MODELLO CARICATO ===")
print(model_path)

##################################################
# 2. COSTRUZIONE DEL PROMPT
##################################################
# Qui simuliamo un mini formato chat:
# - Dichiariamo ruolo del modello
# - Diamo l'input utente
# - Forziamo l'assistente a parlare dopo "Assistant:"
# Nota: questa struttura varia da modello a modello.
# Alcuni modelli vogliono istruzioni diverse. Se la risposta è strana,
# è quasi sempre colpa del prompt.

prompt = (
    "Spiega come se fossi un docente universitario in italiano.\n" 
    "User: dimmi una curiosità su Roma\n" 
    "Assistant:"
)
print("\n=== PROMPT ===\n")
print(prompt)

##################################################
# 3. INIZIALIZZAZIONE LLM (SILENZIATA con @quiet)
##################################################
# Llama() crea un'istanza del modello in RAM e (su Mac M4) su GPU Metal.
# n_ctx = finestra di contesto massima in token
# n_threads = thread CPU usati per la generazione (puoi alzare su M4)

with quiet():
    llm = Llama(
        model_path=model_path,
        n_ctx=4096,
        n_threads=6,
        temperature=0.2,
        top_p=0.9,
    )

    ##################################################
    # 4. INFERENZA (GENERAZIONE TESTO) (SILENZIATO)
    ##################################################
    # llm(...) fa la chiamata di completamento stile llama.cpp.
    # max_tokens = quanti token vogliamo generare in uscita
    # stop = fernare l'output su certe stringhe (quando il modello divaga USER:)
    
    t0 = time.time()
    out = llm(prompt, max_tokens=256, stop=["User:"])
    t1 = time.time()
    
    ##################################################
    # 5. ANALISI RISPOSTA
    ##################################################
    # Struttura di 'out':
    # out["choices"] è una lista di completamenti.
    # Noi prendiamo il primo.
    # out["usage"] contiene i conteggi token usati.

    generated_text = out["choices"][0]["text"]
    finish_reason = out["choices"][0]["finish_reason"]
    usage = out.get("usage", {})

    # forza distruzione esplicita qui dentro
    del llm

print("\n=== RISPOSTA DEL MODELLO ===")
if finish_reason == "stop":
    print("\n✅ Generazione terminata regolarmente (stop token trovato).")
    print("=== Risposta completa ===")
    print(generated_text)
else:
    print("\n⚠️ Attenzione: generazione interrotta prematuramente.")
    print(f"Motivo: {finish_reason}")
    print("=== Testo parziale ===")
    print(generated_text)
    print("\nSuggerimento: aumenta max_tokens o specifica stop tokens appropriati.")

print("\n=== USO RISORSE ===")
print(f"Prompt tokens:     {usage.get('prompt_tokens', 'N/A')}")
print(f"Completion tokens: {usage.get('completion_tokens', 'N/A')}")
print(f"Totale tokens:     {usage.get('total_tokens', 'N/A')}")
print(f"tokens generati:   {usage.get("completion_tokens", 'N/A')}")
print(f"Velocità:          {usage.get('completion_tokens', 0)/(t1-t0):.2f} tok/s")


##################################################
# 6. DEBUG/ISPEZIONE COMPLETA (FACOLTATIVO)
##################################################
# Utile per studio: vedere l'oggetto grezzo ritornato.
# Attento: può essere lungo.
with quiet():
    print("\n=== OGGETTO RAW ===")
    print(out)

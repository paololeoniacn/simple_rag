from llama_cpp import Llama
import glob, os

# ggml_metal_* :: messaggi diagnostici del backend Metal di llama.cpp.
# Segnalano che la memoria GPU (heap Metal) è stata rilasciata dopo l’inferenza.
# SPEGNI AVVISO -> os.environ["GGML_METAL_LOG_LEVEL"] = "0"

# cerca il primo file .gguf nella cartella models/
model_files = glob.glob(os.path.join("models", "*.gguf"))
if not model_files:
    raise FileNotFoundError("Nessun file .gguf trovato in models/")
model_path = model_files[0]
llm = Llama(model_path=model_path, n_ctx=4096, n_threads=6)

# OUT
out = llm(
    "You are a helpful assistant.\nUser: dimmi una curiosità su Roma\nAssistant:",
    max_tokens=128,
)

# PRINTS
print("\n=== Risposta ===")
print(out["choices"][0]["text"])

print("\n=== Uso risorse ===")
usage = out.get("usage", {})
print(f"Prompt tokens:     {usage.get('prompt_tokens', 'N/A')}")
print(f"Completion tokens: {usage.get('completion_tokens', 'N/A')}")
print(f"Totale tokens:     {usage.get('total_tokens', 'N/A')}")

'''
{
  "choices": [
    {
      "text": "testo generato...",
      "finish_reason": "stop",
      "index": 0
    }
  ],
  "usage": {
    "prompt_tokens": 512,
    "completion_tokens": 64,
    "total_tokens": 576
}
}
'''

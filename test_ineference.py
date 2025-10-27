from llama_cpp import Llama
import glob, os

# cerca il primo file .gguf nella cartella models/
model_files = glob.glob(os.path.join("models", "*.gguf"))
if not model_files:
    raise FileNotFoundError("Nessun file .gguf trovato in models/")
model_path = model_files[0]

llm = Llama(model_path=model_path, n_ctx=4096, n_threads=6)

out = llm(
    "You are a helpful assistant.\nUser: dimmi una curiosità su Roma\nAssistant:",
    max_tokens=128,
)
print(out["choices"][0]["text"])

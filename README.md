# RAGTest — Setup

Steps to fix the Pylance "Import 'ollama' could not be resolved" error:

1. Create a virtual environment in the project folder:

```powershell
python -m venv .venv
```

2. Install dependencies from `requirements.txt`:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

3. In VS Code, open the Command Palette and select `Python: Select Interpreter`, then choose the `.venv` interpreter.

4. Reload the window if Pylance still reports missing imports.

If you prefer not to use a venv, run `python -m pip install -r requirements.txt` globally instead.

Pulling Ollama models
---------------------

Pull the models referenced by `Rag_test.py` before running the script. Examples (PowerShell):

```powershell
ollama pull hf.co/CompendiumLabs/bge-base-en-v1.5-gguf
ollama pull hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF
```

Verify installed models with:

```powershell
ollama list
# or
ollama ls
```

If you see a 404 when pulling:
- Check the model identifier is exact.
- If the model is private, authenticate with Hugging Face (e.g. `huggingface-cli login` or set your HF token) then retry.
- Pulling may take significant time and disk space.


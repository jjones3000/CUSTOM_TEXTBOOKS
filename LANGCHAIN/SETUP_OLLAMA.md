# Set up notebook cells for local Llama (Ollama)

No cloud LLM API key is required if Ollama runs on your machine.

## 1. Install Ollama and a model

Install Ollama from the Ollama site, then:

```bash
ollama pull llama3.2
```

## 2. Install the LangChain integration

```python
%pip install -U langchain-ollama python-dotenv
```

## 3. Point the notebook at Ollama

In `.env` (or set in the setup cell):

```text
MODEL_ID=ollama:llama3.2
```

You can leave cloud keys unset for this path. The setup cell treats Ollama as local (no provider key required).

Class form:

```python
from langchain_ollama import ChatOllama
model = ChatOllama(model="llama3.2")
```

Other open-weight models work the same after `ollama pull <name>` and updating `MODEL_ID`.

See [PROVIDERS.md](PROVIDERS.md).

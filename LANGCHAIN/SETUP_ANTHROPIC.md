# Set up notebook cells for Anthropic (Claude)

Use this when you want `main.ipynb` to call Claude instead of OpenAI.

## 1. Install

In a notebook cell (or your environment):

```python
%pip install -U "langchain[anthropic]" python-dotenv
```

## 2. API key

Create a key in the Anthropic console. Add to `.env` in this directory:

```text
ANTHROPIC_API_KEY=sk-ant-...
MODEL_ID=anthropic:claude-sonnet-4-5
```

Use any Claude model id Anthropic documents. Do not commit `.env`.

## 3. Run the existing cells

The setup cell in `main.ipynb` reads `MODEL_ID` and checks for `ANTHROPIC_API_KEY`. Later cells that call `init_chat_model(MODEL_ID)` and `model.invoke(...)` stay the same.

Equivalent class form if you prefer:

```python
from langchain_anthropic import ChatAnthropic
model = ChatAnthropic(model="claude-sonnet-4-5")
```

See [PROVIDERS.md](PROVIDERS.md) for the full vendor list.

# Set up notebook cells for Google (Gemini)

## 1. Install

```python
%pip install -U "langchain[google-genai]" python-dotenv
```

## 2. API key

```text
# .env
GOOGLE_API_KEY=...
MODEL_ID=google_genai:gemini-2.0-flash
```

## 3. Run the notebook

Keep using `init_chat_model(MODEL_ID)`. If the provider prefix fails in your installed version, use:

```python
from langchain_google_genai import ChatGoogleGenerativeAI
model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")
```

Then run the remaining lesson cells that expect a `model` object.

See [PROVIDERS.md](PROVIDERS.md).

# Using other model providers with `main.ipynb`

LangChain does **not** issue language-model API keys. You bring a key (or local server) from each vendor. The notebook uses `init_chat_model("provider:model")`, which is provider-agnostic: change the model string and the matching env var / package.

Keep secrets in a local `.env` (already gitignored) or in your shell. Never hardcode keys in the notebook or commit them. Copy [`.env.example`](.env.example) to `.env` to start.

**Focused setup guides**

| Vendor | Guide |
| --- | --- |
| Anthropic (Claude) | [SETUP_ANTHROPIC.md](SETUP_ANTHROPIC.md) |
| Google (Gemini) | [SETUP_GOOGLE.md](SETUP_GOOGLE.md) |
| Local Llama / Ollama | [SETUP_OLLAMA.md](SETUP_OLLAMA.md) |
| Azure OpenAI / AWS Bedrock | [SETUP_AZURE_BEDROCK.md](SETUP_AZURE_BEDROCK.md) |

## Pattern used in the notebook

1. Install the integration for that provider.
2. Set the provider’s env var (and optional LangSmith vars).
3. Set `MODEL_ID` to `"provider:model-name"`.
4. Run `init_chat_model(MODEL_ID)` — the rest of the lesson cells stay the same.

## OpenAI (default in the notebook)

```bash
pip install -U "langchain[openai]" python-dotenv
```

```bash
# .env
OPENAI_API_KEY=sk-...
```

```python
MODEL_ID = "openai:gpt-4o-mini"
```

## Anthropic (Claude)

```bash
pip install -U "langchain[anthropic]" python-dotenv
```

```bash
# .env
ANTHROPIC_API_KEY=sk-ant-...
```

```python
MODEL_ID = "anthropic:claude-sonnet-4-5"
# or another Claude model id from Anthropic’s docs
```

## Google (Gemini)

```bash
pip install -U "langchain[google-genai]" python-dotenv
```

```bash
# .env
GOOGLE_API_KEY=...
```

```python
MODEL_ID = "google_genai:gemini-2.0-flash"
```

If `init_chat_model` rejects the prefix, use the class form instead:

```python
from langchain_google_genai import ChatGoogleGenerativeAI
model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")
```

## Azure OpenAI

```bash
pip install -U "langchain[openai]" python-dotenv
```

```bash
# .env
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_ENDPOINT=https://YOUR_RESOURCE.openai.azure.com/
OPENAI_API_VERSION=2024-10-21
```

```python
from langchain_openai import AzureChatOpenAI
model = AzureChatOpenAI(
    azure_deployment="YOUR_DEPLOYMENT_NAME",
    api_version="2024-10-21",
)
```

Point later cells at this `model` object instead of `init_chat_model(...)`.

## AWS Bedrock (including Llama and Claude on Bedrock)

```bash
pip install -U langchain-aws boto3 python-dotenv
```

Use normal AWS credentials (`AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / region, or an IAM role)—not a single “LLM key”.

```python
from langchain_aws import ChatBedrock
model = ChatBedrock(
    model_id="anthropic.claude-3-5-sonnet-20241022-v2:0",
    region_name="us-east-1",
)
# Or a Meta Llama model id available in your Bedrock account
```

## Local Llama (and other open weights) via Ollama

No cloud API key if Ollama runs on your machine.

```bash
pip install -U langchain-ollama
# Install and start Ollama separately, then: ollama pull llama3.2
```

```python
MODEL_ID = "ollama:llama3.2"
# or:
from langchain_ollama import ChatOllama
model = ChatOllama(model="llama3.2")
```

## Optional: LangSmith tracing / evaluations

LangSmith is separate from the model vendor. For lessons that call LangSmith:

```bash
# .env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=...
# plus your model-provider key above
```

Without `LANGSMITH_API_KEY`, skip the LangSmith evaluation cells; chat-model lessons still run with only the provider key.

## Quick checklist when switching vendors

| Change | Action |
| --- | --- |
| Package | Install the matching `langchain[...]` / integration |
| Secret | Set that vendor’s env var (or run Ollama locally) |
| Model id | Update `MODEL_ID` or construct the vendor’s chat class |
| Rest of notebook | Keep using `model.invoke(...)` |

See also [lang-chain.html](lang-chain.html) for the full textbook notes.

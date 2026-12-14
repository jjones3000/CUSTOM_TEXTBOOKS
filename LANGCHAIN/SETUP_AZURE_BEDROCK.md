# Set up notebook cells for Azure OpenAI or AWS Bedrock

These providers often need more than a single `MODEL_ID` string. Construct the chat model explicitly, then reuse that `model` in the lesson cells.

## Azure OpenAI

```python
%pip install -U "langchain[openai]" python-dotenv
```

```text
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

Skip or adapt the notebook’s `init_chat_model(MODEL_ID)` cell; keep every later cell that uses `model`.

## AWS Bedrock (Claude, Llama, and others)

```python
%pip install -U langchain-aws boto3 python-dotenv
```

Use standard AWS credentials (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, region, or an IAM role)—not a single LLM key.

```python
from langchain_aws import ChatBedrock

model = ChatBedrock(
    model_id="anthropic.claude-3-5-sonnet-20241022-v2:0",
    region_name="us-east-1",
)
# Or a Meta Llama model id enabled in your Bedrock account
```

See [PROVIDERS.md](PROVIDERS.md) for the shared pattern used in `main.ipynb`.

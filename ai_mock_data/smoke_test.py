"""Step 1: check that Groq, Pinecone and LangSmith keys work."""
import ast
import os
import sys

from dotenv import load_dotenv

load_dotenv()  # must run before the clients are created

from groq import Groq
from langsmith import Client, traceable
from pinecone import Pinecone

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
ls_client = Client()


@traceable(run_type="llm", name="groq_smoke_test", client=ls_client)
def ask_groq(prompt: str) -> str:
    response = Groq().chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content


def check_groq() -> str:
    code = ask_groq(
        "Return only Python code, with no markdown and no explanation. "
        "Write a function split(items, size) that returns a list of batches."
    ).strip()
    code = code.removeprefix("```python").removeprefix("```").removesuffix("```")
    ast.parse(code)  # syntax check only; the generated code is never executed
    return "reply received and it is valid Python syntax"


def check_pinecone() -> str:
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    pc.list_indexes()
    result = pc.inference.embed(
        model="llama-text-embed-v2",
        inputs=["card transactions declined"],
        parameters={"input_type": "passage"},
    )
    return f"key works, embedding dimension = {len(result.data[0]['values'])}"


def check_langsmith() -> str:
    if os.getenv("LANGSMITH_TRACING", "").lower() != "true":
        raise RuntimeError("LANGSMITH_TRACING is not 'true'")
    ls_client.flush()
    next(iter(ls_client.list_projects(limit=1)), None)  # authenticated request
    return "key works; now confirm the 'groq_smoke_test' trace in the web UI"


failed = False
for name, check in [("Groq", check_groq), ("Pinecone", check_pinecone),
                    ("LangSmith", check_langsmith)]:
    try:
        print(f"PASS  {name}: {check()}")
    except Exception as exc:
        failed = True
        print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
sys.exit(1 if failed else 0)
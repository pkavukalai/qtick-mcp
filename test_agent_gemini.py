
# test_agent_gemini.py
import os
from dotenv import load_dotenv
import requests
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, AIMessage


class OllamaHTTPWrapper:
    """Minimal LLM wrapper that forwards chat messages to a local Ollama HTTP API.

    This implements a tiny subset of the interface used by LangChain agents
    (invoke/invoke_with_config) so we can use it without installing provider packages.
    """

    def __init__(self, base_url: str, model: str = "llama3", temperature: float = 0.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature

    def _chat(self, messages: list[HumanMessage]):
        # Ollama chat endpoint typically: POST /api/chat or /api/v1/chat
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": m.content} for m in messages],
            "temperature": self.temperature,
        }
        r = requests.post(url, json=payload, timeout=30)
        r.raise_for_status()
        try:
            data = r.json()
        except Exception:
            # Not a single JSON doc. Try to parse as newline-delimited JSON (streaming).
            text = r.text
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            parts = []
            import json as _json

            for ln in lines:
                try:
                    obj = _json.loads(ln)
                except Exception:
                    # give up and return raw text
                    return text
                # Ollama streaming chunks have 'message' with 'content'
                msg = obj.get("message") or {}
                content = msg.get("content")
                if content:
                    parts.append(content)
            if parts:
                return "".join(parts)
            return text
        # Attempt to pull the text from common keys
        if isinstance(data, dict):
            # Ollama returns {'response': '...'} or {'results': [{'content': '...'}]}
            if "response" in data:
                return data["response"]
            if "results" in data and data["results"]:
                res = data["results"][0]
                return res.get("content") or res.get("response")
        # Fallback to raw text
        return str(data)

    def invoke(self, messages, **kwargs):
        # messages expected as list of BaseMessage; convert to HumanMessage list
        human_msgs = []
        for m in messages:
            if hasattr(m, "content"):
                human_msgs.append(HumanMessage(content=m.content if hasattr(m, "content") else str(m)))
        text = self._chat(human_msgs)
        # Wrap the returned text into an AIMessage so the agent graph can detect it
        try:
            return AIMessage(content=text)
        except Exception:
            # fallback to raw text if AIMessage construction fails
            return text

    def invoke_with_config(self, *args, **kwargs):
        return self.invoke(*args, **kwargs)

    # --- Minimal declarative methods expected by create_agent ---
    def bind_tools(self, *args, **kwargs):
        # create_agent may call this; return self as a runnable-like object
        return self

    def with_structured_output(self, *args, **kwargs):
        return self

    def with_retry(self, *args, **kwargs):
        return self

    def with_fallbacks(self, *args, **kwargs):
        return self

# Load variables from .env if present. This avoids calling
# os.environ.setdefault with a None value (which raised TypeError).
load_dotenv()

from langchain_tools.qtick import (
    appointment_tool,
    appointment_list_tool,
    invoice_create_tool,
    lead_create_tool,
    campaign_tool,
    analytics_tool,
    datetime_tool,
)

tools = [
    datetime_tool(),
    appointment_tool(),
    appointment_list_tool(),
    invoice_create_tool(),
    lead_create_tool(),
    campaign_tool(),
    analytics_tool(),
]

# Use local Ollama server if configured via OLLAMA_URL or default to localhost:11434
ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434")
ollama_model = os.getenv("OLLAMA_MODEL", "llama3")
llm = OllamaHTTPWrapper(base_url=ollama_url, model=ollama_model, temperature=0)

# create_agent returns a compiled StateGraph-like object. We pass the LLM and tools
# directly. The compiled graph expects inputs like {"messages": [...]}
agent = create_agent(model=llm, tools=tools, name="qtick_agent")

def run_case(title: str, prompt: str):
    print("\n" + "="*88)
    print(f"{title}\nPrompt: {prompt}\n")
    try:
        # The compiled agent graph expects an input dict. Use the simple non-streaming
        # invoke pattern and print a best-effort text result.
        inputs = {"messages": [{"role": "user", "content": prompt}]}
        try:
            result = agent.invoke(inputs)
        except Exception:
            import traceback

            traceback.print_exc()
            raise
        # result is typically a dict/state containing messages; try to pretty-print
        # the last AI message if present, otherwise print raw result.
        if isinstance(result, dict) and "messages" in result:
            msgs = result["messages"]
            # find last AI message-like entry
            ai = None
            for m in reversed(msgs):
                if isinstance(m, dict) and m.get("role") in ("assistant", "ai", "system"):
                    ai = m
                    break
            if ai is None and msgs:
                ai = msgs[-1]
            print(ai.get("content") if isinstance(ai, dict) else ai)
        else:
            print(result)
    except Exception as e:
        import traceback

        traceback.print_exc()
        print("ERROR:", e)

if __name__ == "__main__":
    # Make sure: uvicorn app.main:app --reload
    run_case("Datetime Parse", "Convert 'tomorrow 5 PM Singapore' to ISO 8601 (just return the timestamp).")
    run_case("Book Appointment", "Book a haircut for Alex at business 'chillbreeze' tomorrow 5 PM SGT. Service is 'haircut'.")
    run_case("List Appointments", "List confirmed appointments for business 'chillbreeze' between 2025-09-01 and 2025-09-14, page size 10.")
    run_case("Create Invoice", "Create an invoice for 'chillbreeze' for customer Alex: 1x Haircut 25 SGD (8% tax) and 2x Hair serum 12.5 SGD each (no tax).")
    run_case("Create Lead", "Create a new lead for business 'chillbreeze' named Priya N. phone +65 8123 4567 email priya@example.com source walk-in.")
    run_case("Send WhatsApp Campaign", "Send WhatsApp to Priya N. at +65 8123 4567: 'September special: 15% off any treatment!' code SEP15 expires 2025-09-30.")
    run_case("Analytics Report", "Show footfall and revenue metrics for business 'chillbreeze' for the last week.")

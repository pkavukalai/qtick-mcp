import os
from dotenv import load_dotenv
import requests
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, AIMessage


class OllamaHTTPWrapper:
    def __init__(self, base_url: str, model: str = "llama3", temperature: float = 0.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature

    def _chat(self, messages: list[HumanMessage]):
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
            text = r.text
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            parts = []
            import json as _json

            for ln in lines:
                try:
                    obj = _json.loads(ln)
                except Exception:
                    return text
                msg = obj.get("message") or {}
                content = msg.get("content")
                if content:
                    parts.append(content)
            if parts:
                return "".join(parts)
            return text
        if isinstance(data, dict):
            if "response" in data:
                return data["response"]
            if "results" in data and data["results"]:
                res = data["results"][0]
                return res.get("content") or res.get("response")
        return str(data)

    def invoke(self, messages, **kwargs):
        human_msgs = []
        for m in messages:
            if hasattr(m, "content"):
                human_msgs.append(HumanMessage(content=m.content if hasattr(m, "content") else str(m)))
        text = self._chat(human_msgs)
        try:
            return AIMessage(content=text)
        except Exception:
            return text

    def invoke_with_config(self, *args, **kwargs):
        return self.invoke(*args, **kwargs)

    def bind_tools(self, *args, **kwargs):
        return self

    def with_structured_output(self, *args, **kwargs):
        return self

    def with_retry(self, *args, **kwargs):
        return self

    def with_fallbacks(self, *args, **kwargs):
        return self


# Load env
load_dotenv()

from langchain_tools.qtick import appointment_tool, campaign_tool, analytics_tool

# Setup tools and LLM
tools = [appointment_tool(), campaign_tool(), analytics_tool()]
ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434")
ollama_model = os.getenv("OLLAMA_MODEL", "llama3")
llm = OllamaHTTPWrapper(base_url=ollama_url, model=ollama_model, temperature=0)

agent = create_agent(model=llm, tools=tools, name="qtick_test_agent")

prompt = "Book a haircut appointment for Alex at ChillBreeze tomorrow at 5 PM."
try:
    response = agent.run(prompt)
except Exception:
    try:
        result = agent.invoke({"messages": [{"role": "user", "content": prompt}]})
        if isinstance(result, dict) and "messages" in result:
            msgs = result["messages"]
            ai = None
            for m in reversed(msgs):
                if isinstance(m, dict) and m.get("role") in ("assistant", "ai", "system"):
                    ai = m
                    break
            if ai is None and msgs:
                ai = msgs[-1]
            response = ai.get("content") if isinstance(ai, dict) else str(ai)
        else:
            response = str(result)
    except Exception as e:
        response = f"ERROR invoking agent: {e}"

print("Response:", response)

from fastapi import APIRouter, HTTPException, Query
from app.schemas.agent import AgentRunRequest, AgentRunResponse, AgentToolsResponse

import os
import logging
from typing import List
import requests
from langchain_core.messages import HumanMessage, AIMessage

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import create_agent from langchain.agents (LangGraph style)
from langchain.agents import create_agent

# Import your tools
from langchain_tools.qtick import (
    appointment_tool,
    appointment_list_tool,
    invoice_create_tool,
    lead_create_tool,
    campaign_tool,
    analytics_tool,
    datetime_tool,
)

router = APIRouter()

_AGENT = None
_TOOLS = None


class OllamaHTTPWrapper:
    """Minimal LLM wrapper that forwards chat messages to a local Ollama HTTP API.
    
    This implements the interface used by LangChain agents (invoke/invoke_with_config)
    without installing provider packages.
    """

    def __init__(self, base_url: str, model: str = "llama3.2:latest", temperature: float = 0.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature

    def _chat(self, messages: list):
        """Send messages to Ollama chat endpoint"""
        # Try /api/chat first (newer versions), fall back to /api/generate
        url = f"{self.base_url}/api/chat"
        
        logger.info(f"Attempting to call Ollama at: {url}")
        logger.info(f"Using model: {self.model}")
        
        # Format messages for Ollama
        ollama_messages = []
        for m in messages:
            content = m.content if hasattr(m, 'content') else str(m)
            ollama_messages.append({"role": "user", "content": content})
        
        payload = {
            "model": self.model,
            "messages": ollama_messages,
            "stream": False,
            "options": {
                "temperature": self.temperature,
            }
        }
        
        logger.debug(f"Payload: {payload}")
        
        try:
            r = requests.post(url, json=payload, timeout=30)
            r.raise_for_status()
            logger.info(f"/api/chat succeeded with status {r.status_code}")
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 404:
                # Try the /api/generate endpoint (older Ollama versions)
                logger.info(f"/api/chat returned 404, trying /api/generate endpoint...")
                return self._generate_fallback(messages)
            logger.error(f"Ollama request failed: {e}")
            raise Exception(f"Failed to connect to Ollama at {url}: {e}")
        except requests.exceptions.RequestException as e:
            logger.error(f"Ollama request failed: {e}")
            raise Exception(f"Failed to connect to Ollama at {url}: {e}")
        
        try:
            data = r.json()
        except Exception:
            # Parse newline-delimited JSON (streaming)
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
        
        # Extract response from Ollama /api/chat format
        if isinstance(data, dict):
            # /api/chat returns: {"message": {"role": "assistant", "content": "..."}}
            if "message" in data and isinstance(data["message"], dict):
                return data["message"].get("content", str(data))
            # /api/generate returns: {"response": "..."}
            if "response" in data:
                return data["response"]
            if "results" in data and data["results"]:
                res = data["results"][0]
                return res.get("content") or res.get("response")
        
        return str(data)

    def invoke(self, messages, **kwargs):
        """Invoke the model with messages"""
        human_msgs = []
        for m in messages:
            if hasattr(m, "content"):
                human_msgs.append(HumanMessage(content=m.content))
            elif isinstance(m, dict) and "content" in m:
                human_msgs.append(HumanMessage(content=m["content"]))
            else:
                human_msgs.append(HumanMessage(content=str(m)))
        
        text = self._chat(human_msgs)
        return AIMessage(content=text)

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
    
    def _generate_fallback(self, messages: list):
        """Fallback to /api/generate endpoint for older Ollama versions"""
        url = f"{self.base_url}/api/generate"
        
        # Combine all messages into a single prompt
        prompt_parts = []
        for m in messages:
            content = m.content if hasattr(m, 'content') else str(m)
            prompt_parts.append(content)
        prompt = "\n".join(prompt_parts)
        
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
            }
        }
        
        try:
            r = requests.post(url, json=payload, timeout=30)
            r.raise_for_status()
            data = r.json()
            
            # /api/generate returns: {"response": "..."}
            if isinstance(data, dict) and "response" in data:
                return data["response"]
            return str(data)
        except Exception as e:
            logger.error(f"Generate endpoint also failed: {e}")
            raise Exception(f"Both /api/chat and /api/generate failed. Check Ollama is running and model '{self.model}' exists. Error: {e}")


# -----------------------------
# Build tools
# -----------------------------
def _build_tools():
    """Build and return all available tools"""
    try:
        tools = [
            datetime_tool(),
            appointment_tool(),
            appointment_list_tool(),
            invoice_create_tool(),
            lead_create_tool(),
            campaign_tool(),
            analytics_tool(),
        ]
        logger.info(f"Built {len(tools)} tools: {[t.name for t in tools]}")
        return tools
    except Exception as e:
        logger.error(f"Error building tools: {e}", exc_info=True)
        raise Exception(f"Failed to build tools: {str(e)}")


# -----------------------------
# Build agent
# -----------------------------
def _build_agent():
    """Build and cache the agent"""
    global _AGENT, _TOOLS
    
    if _AGENT is not None:
        logger.info("Returning cached agent")
        return _AGENT

    try:
        logger.info("Building new agent...")
        
        # Get Ollama configuration from environment
        ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434")
        ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2:latest")
        
        logger.info(f"Ollama URL: {ollama_url}, Model: {ollama_model}")
        
        # Create LLM wrapper
        llm = OllamaHTTPWrapper(
            base_url=ollama_url,
            model=ollama_model,
            temperature=0.0
        )
        
        # Test Ollama connection
        try:
            test_msg = llm.invoke([HumanMessage(content="test")])
            logger.info("Ollama connection test successful")
        except Exception as e:
            logger.error(f"Ollama connection test failed: {e}")
            raise Exception(f"Cannot connect to Ollama at {ollama_url}: {str(e)}")
        
        # Build tools
        _TOOLS = _build_tools()
        
        # Create agent using langchain.agents.create_agent
        logger.info("Creating agent with create_agent...")
        agent = create_agent(model=llm, tools=_TOOLS, name="qtick_agent")
        
        _AGENT = agent
        logger.info("Agent built successfully")
        return _AGENT
        
    except Exception as e:
        logger.error(f"Error building agent: {e}", exc_info=True)
        raise Exception(f"Failed to build agent: {str(e)}")


# -----------------------------
# POST endpoint
# -----------------------------
@router.post("/run", response_model=AgentRunResponse)
def run_agent(req: AgentRunRequest):
    """Run the agent with the given prompt"""
    try:
        logger.info(f"Received request: {req.prompt[:100]}...")
        
        agent = _build_agent()
        
        # Invoke agent with proper message format
        inputs = {"messages": [{"role": "user", "content": req.prompt}]}
        logger.info("Invoking agent...")
        result = agent.invoke(inputs)
        
        logger.info(f"Agent returned result type: {type(result)}")
        
        # Extract output from result
        output_text = None
        
        if isinstance(result, dict) and "messages" in result:
            msgs = result["messages"]
            # Find last assistant/AI message
            for m in reversed(msgs):
                if isinstance(m, dict):
                    if m.get("role") in ("assistant", "ai", "system"):
                        output_text = m.get("content")
                        break
                elif hasattr(m, "content"):
                    output_text = m.content
                    break
            
            # Fallback to last message
            if output_text is None and msgs:
                last_msg = msgs[-1]
                if isinstance(last_msg, dict):
                    output_text = last_msg.get("content", str(last_msg))
                elif hasattr(last_msg, "content"):
                    output_text = last_msg.content
                else:
                    output_text = str(last_msg)
        else:
            output_text = str(result)
        
        logger.info(f"Extracted output: {output_text[:100] if output_text else 'None'}...")
        
        if output_text is None:
            output_text = "No response generated"
        
        return AgentRunResponse(output=output_text)
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Agent error: {e}", exc_info=True)
        import traceback
        traceback.print_exc()
        
        error_msg = str(e) if str(e) else "Unknown error occurred"
        raise HTTPException(
            status_code=500,
            detail=f"Agent error: {error_msg}"
        )


# -----------------------------
# Optional GET endpoint
# -----------------------------
@router.get("/run", response_model=AgentRunResponse)
def run_agent_get(prompt: str = Query(..., description="Your natural language instruction")):
    """Run the agent with a GET request"""
    return run_agent(AgentRunRequest(prompt=prompt))


# -----------------------------
# List agent tools
# -----------------------------
@router.get("/tools", response_model=AgentToolsResponse)
def list_agent_tools():
    """List all available agent tools"""
    try:
        agent = _build_agent()
        tools = _TOOLS or []
        return AgentToolsResponse(
            tools=[{"name": t.name, "description": t.description} for t in tools]
        )
    except Exception as e:
        logger.error(f"Error listing tools: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error listing tools: {str(e)}")


# -----------------------------
# Health check endpoint
# -----------------------------
@router.get("/health")
def health_check():
    """Check if agent and Ollama are accessible"""
    try:
        ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434")
        ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2:latest")
        
        # Test Ollama connection
        llm = OllamaHTTPWrapper(base_url=ollama_url, model=ollama_model)
        test_response = llm.invoke([HumanMessage(content="test")])
        
        # Test agent building
        agent = _build_agent()
        
        return {
            "status": "healthy",
            "ollama_url": ollama_url,
            "ollama_model": ollama_model,
            "ollama_connected": True,
            "agent_built": True,
            "tools_count": len(_TOOLS) if _TOOLS else 0,
            "tools": [t.name for t in (_TOOLS or [])]
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}", exc_info=True)
        return {
            "status": "unhealthy",
            "error": str(e),
            "ollama_url": os.getenv("OLLAMA_URL", "http://localhost:11434"),
            "ollama_connected": False,
            "agent_built": False
        }
"""
AEVS - LLM Utilities
"""
import json
import time
import requests
from typing import Dict, Any, List, Optional
from openai import OpenAI
from config import ModelConfig


class LLMClient:
    """LLM Client for API interactions"""

    def __init__(self, config: ModelConfig = None):
        self.config = config or ModelConfig()
        base_url = self.config.base_url.strip().rstrip("/")
        self.base_url = base_url if base_url.endswith("/v1") else (base_url + "/v1")
        self.client = OpenAI(api_key=self.config.api_key, base_url=self.base_url)

    def chat(self, messages: List[Dict[str, str]], json_mode: bool = True,
             max_tokens: int = None, temperature: float = None) -> str:
        kwargs = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature or self.config.temperature,
            "max_tokens": max_tokens or self.config.max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        
        try:
            r = self.client.chat.completions.create(**kwargs)
            return r.choices[0].message.content
        except Exception as e:
            raise RuntimeError(f"API call failed: {e}")

    def chat_with_retry(self, messages: List[Dict[str, str]], json_mode: bool = True,
                        max_tokens: int = None, temperature: float = None) -> str:
        for attempt in range(self.config.max_retries):
            try:
                return self.chat(messages, json_mode, max_tokens, temperature)
            except Exception as e:
                print(f"API error (attempt {attempt + 1}): {e}")
                time.sleep(1 + attempt)
        raise RuntimeError(f"All {self.config.max_retries} attempts failed")


def extract_json(text: str) -> Dict[str, Any]:
    """Extract JSON from LLM response"""
    t = (text or "").strip()
    if t.startswith("```"):
        parts = t.split("```")
        t = parts[1] if len(parts) > 1 else t
        t = t.lstrip("json").strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        s, e = t.find("{"), t.rfind("}")
        if s != -1 and e != -1:
            return json.loads(t[s:e+1])
        s, e = t.find("["), t.rfind("]")
        if s != -1 and e != -1:
            return json.loads(t[s:e+1])
        raise


_client: Optional[LLMClient] = None

def get_llm_client(config: ModelConfig = None) -> LLMClient:
    global _client
    if config:
        return LLMClient(config)
    if _client is None:
        _client = LLMClient()
    return _client

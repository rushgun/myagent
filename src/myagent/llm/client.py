"""
LLM客户端模块
提供LLM客户端抽象层和OpenAI/Ollama实现
"""
import json
import os
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

import httpx
from openai import AsyncOpenAI

from myagent.agent.exceptions import ProviderError


class LLMClient(ABC):
    """LLM客户端抽象基类"""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """模型名称"""
        pass

    @abstractmethod
    async def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        **kwargs
    ) -> AsyncIterator[dict]:
        """发送消息并获取响应"""
        pass

    @abstractmethod
    async def stream_chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        **kwargs
    ) -> AsyncIterator[str]:
        """流式发送消息"""
        pass


class OpenAIClient(LLMClient):
    """OpenAI客户端实现"""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = "gpt-4",
        timeout: int = 60
    ):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "sk-dummy")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL")
        self.model = model
        self.timeout = timeout

        self._client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout
        )

    @property
    def model_name(self) -> str:
        return self.model

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        **kwargs
    ) -> AsyncIterator[dict]:
        request_params = {
            "model": self.model,
            "messages": messages,
            **kwargs
        }

        if tools:
            request_params["tools"] = tools

        try:
            response = await self._client.chat.completions.create(**request_params)
            yield response.model_dump()
        except Exception as e:
            raise ProviderError(str(e), provider="openai")

    async def stream_chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        **kwargs
    ) -> AsyncIterator[str]:
        request_params = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            **kwargs
        }

        if tools:
            request_params["tools"] = tools

        try:
            stream = await self._client.chat.completions.create(**request_params)
            async for chunk in stream:
                if chunk.choices and len(chunk.choices) > 0:
                    delta = chunk.choices[0].delta
                    if delta and delta.content:
                        yield delta.content
        except Exception as e:
            raise ProviderError(str(e), provider="openai")


class OllamaClient(LLMClient):
    """Ollama客户端实现

    专门为Ollama本地模型优化，支持function calling
    """

    def __init__(
        self,
        model: str = "qwen2.5-coder:14b",
        base_url: str = "http://localhost:11434",
        timeout: int = 120
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    @property
    def model_name(self) -> str:
        return self.model

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        **kwargs
    ) -> AsyncIterator[dict]:
        """使用Ollama API发送消息"""
        url = f"{self.base_url}/api/chat"

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": kwargs.get("temperature", 0.7),
                "num_predict": kwargs.get("max_tokens", 4096),
            }
        }

        # 添加工具支持（Ollama格式）
        if tools:
            payload["tools"] = self._convert_tools_to_ollama(tools)

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()

                result = {
                    "id": data.get("created_at", ""),
                    "model": self.model,
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": data.get("message", {}).get("content", ""),
                        },
                        "finish_reason": "stop"
                    }],
                    "usage": {
                        "prompt_tokens": data.get("prompt_eval_count", 0),
                        "completion_tokens": data.get("eval_count", 0),
                        "total_tokens": data.get("prompt_eval_count", 0) + data.get("eval_count", 0)
                    }
                }

                # 处理工具调用
                if data.get("message", {}).get("tool_calls"):
                    result["choices"][0]["message"]["tool_calls"] = data["message"]["tool_calls"]

                yield result

        except httpx.HTTPStatusError as e:
            raise ProviderError(f"Ollama request failed: {e}", provider="ollama")
        except Exception as e:
            raise ProviderError(f"Ollama error: {e}", provider="ollama")

    async def stream_chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        **kwargs
    ) -> AsyncIterator[str]:
        """流式返回响应"""
        url = f"{self.base_url}/api/chat"

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": kwargs.get("temperature", 0.7),
                "num_predict": kwargs.get("max_tokens", 4096),
            }
        }

        if tools:
            payload["tools"] = self._convert_tools_to_ollama(tools)

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                async with client.stream("POST", url, json=payload) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if line:
                            data = json.loads(line)
                            if data.get("message", {}).get("content"):
                                yield data["message"]["content"]
        except Exception as e:
            raise ProviderError(f"Ollama stream error: {e}", provider="ollama")

    def _convert_tools_to_ollama(self, tools: list[dict]) -> list[dict]:
        """将OpenAI格式工具转换为Ollama格式"""
        ollama_tools = []
        for tool in tools:
            if tool.get("type") == "function":
                func = tool.get("function", {})
                ollama_tools.append({
                    "type": "function",
                    "function": {
                        "name": func.get("name"),
                        "description": func.get("description", ""),
                        "parameters": func.get("parameters", {})
                    }
                })
        return ollama_tools


def create_llm_client(
    model: str = "qwen2.5-coder:14b",
    provider: str = "ollama",
    api_key: str | None = None,
    base_url: str | None = None,
    timeout: int = 120
) -> LLMClient:
    """创建LLM客户端工厂函数

    Args:
        model: 模型名称
        provider: 提供商 ("ollama" 或 "openai")
        api_key: API密钥（OpenAI需要）
        base_url: 基础URL
        timeout: 超时时间

    Returns:
        LLM客户端实例
    """
    if provider == "ollama":
        return OllamaClient(
            model=model,
            base_url=base_url or "http://localhost:11434",
            timeout=timeout
        )
    else:
        return OpenAIClient(
            api_key=api_key,
            base_url=base_url,
            model=model,
            timeout=timeout
        )

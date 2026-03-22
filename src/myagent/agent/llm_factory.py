"""
LLM工厂模块
根据配置创建合适的LangChain LLM 实例
"""
import os
from typing import Literal

from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI


from myagent.agent.exceptions import ProviderError


def create_llm(
    model: str = "qwen2.5-coder:14b",
    provider: Literal["ollama", "openai"] = "ollama",
    api_key: str | None = None,
    base_url: str | None = None,
    temperature: float = 0.7,
    timeout: int = 120,
) -> ChatOllama | ChatOpenAI:
    """
    创建LLM实例

    Args:
        model: 模型名称
        provider: 提供商 ("ollama" 或 "openai")
        api_key: API密钥（OpenAI需要）
        base_url: 基础URL
        temperature: 温度参数
        timeout: 超时时间

    Returns:
        LangChain ChatModel 实例

    Raises:
        ProviderError: 创建LLM失败
    """
    if provider == "ollama":
        return ChatOllama(
            model=model,
            base_url=base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=temperature,
            num_ctx=32000,  # 更大上下文提升工具调用
            request_timeout=timeout,
        )
    elif provider == "openai":
        if not api_key:
            api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ProviderError(
                "OpenAI API key is required. Set OPENAI_API_KEY environment variable.",
                provider="openai"
            )

        return ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            request_timeout=timeout,
        )
    else:
        raise ProviderError(
            f"Unknown provider: {provider}. Supported providers: ollama, openai",
            provider=provider
        )

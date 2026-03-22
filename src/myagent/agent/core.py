"""
Agent核心模块
实现Agent的主要逻辑：初始化、工具注册、对话处理
"""
import json
import re
from typing import Any

from myagent.agent.conversation import Conversation, ConversationManager
from myagent.agent.exceptions import ToolExecutionError
from myagent.agent.executor import ToolExecutor
from myagent.agent.models import AgentResponse, ExecutionStatus, TokenUsage
from myagent.agent.tool_registry import ToolRegistry
from myagent.llm.client import LLMClient, create_llm_client
from myagent.tools.base import Tool
from myagent.tools.web_search import WebSearchTool


class AgentConfig:
    """Agent配置"""
    model: str = "qwen2.5-coder:14b"
    temperature: float = 0.7
    max_tokens: int = 4096
    timeout: int = 120
    max_tool_calls: int = 5
    provider: str = "ollama"


class Agent:
    """自定义工具Agent

    主要入口类，管理与LLM的交互和工具调用
    """

    def __init__(
        self,
        model: str = "qwen2.5-coder:14b",
        provider: str = "ollama",
        api_key: str | None = None,
        base_url: str | None = None,
        tools: list[Tool] | None = None,
        timeout: int = 120,
        config: AgentConfig | None = None
    ):
        """
        初始化Agent

        Args:
            model: 使用的模型名称（默认: qwen2.5-coder:14b）
            provider: 提供商（"ollama" 或 "openai"）
            api_key: API密钥（OpenAI需要）
            base_url: API基础URL
            tools: 初始工具列表
            timeout: 请求超时时间（秒）
            config: Agent配置
        """
        self.config = config or AgentConfig()
        self.config.model = model
        self.config.provider = provider
        self.config.timeout = timeout

        # 初始化LLM客户端
        self.llm_client: LLMClient = create_llm_client(
            model=self.config.model,
            provider=self.config.provider,
            api_key=api_key,
            base_url=base_url,
            timeout=self.config.timeout
        )

        # 初始化工具注册表
        self.registry = ToolRegistry()

        # 初始化工具执行器
        self.executor = ToolExecutor(
            registry=self.registry,
            default_timeout=timeout
        )

        # 初始化会话管理器
        self.conversation_manager = ConversationManager()

        # 注册默认工具
        self._register_default_tools()

        # 注册用户提供的工具
        if tools:
            for tool in tools:
                self.register_tool(tool)

    def _register_default_tools(self) -> None:
        """注册默认工具"""
        self.register_tool(WebSearchTool())

    def register_tool(self, tool: Tool) -> None:
        """注册自定义工具"""
        self.registry.register(tool)

    def unregister_tool(self, name: str) -> bool:
        """注销工具"""
        return self.registry.unregister(name)

    def list_tools(self) -> list[str]:
        """列出所有已注册工具"""
        return self.registry.list()

    async def chat(
        self,
        message: str,
        conversation_id: str | None = None,
        **kwargs
    ) -> AgentResponse:
        """
        发送消息并获取响应

        Args:
            message: 用户消息
            conversation_id: 会话ID（用于多轮对话）
            **kwargs: 额外配置

        Returns:
            Agent响应
        """
        # 获取或创建会话
        conversation = self._get_or_create_conversation(conversation_id)

        # 添加用户消息
        conversation.add_user_message(message)

        # 获取工具定义
        tool_schemas = self.registry.get_tool_schemas()

        # 工具调用循环
        tool_executions = []
        iteration = 0
        max_iterations = self.config.max_tool_calls + 3

        while iteration < max_iterations:
            # 调用LLM
            response = await self._call_llm(conversation, tool_schemas)

            # 检查是否需要工具调用
            if not response.tool_calls:
                conversation.add_assistant_message(response.content)
                return AgentResponse(
                    content=response.content,
                    tool_executions=tool_executions,
                    finish_reason="stop",
                    usage=response.usage,
                    conversation_id=conversation.id
                )

            # 执行工具调用
            tool_results = []
            for tool_call in response.tool_calls:
                try:
                    execution = await self.executor.execute(
                        tool_call["name"],
                        tool_call.get("arguments", {})
                    )
                    tool_executions.append(execution)

                    tool_results.append({
                        "tool_call_id": tool_call.get("id", ""),
                        "content": str(execution.output) if execution.status == ExecutionStatus.SUCCESS else execution.error
                    })

                except ToolExecutionError as e:
                    tool_results.append({
                        "tool_call_id": tool_call.get("id", ""),
                        "content": f"Error: {e.message}"
                    })

            # 添加助手消息和工具结果
            conversation.add_assistant_message(response.content, response.tool_calls)

            for result in tool_results:
                conversation.add_tool_message(
                    result["tool_call_id"],
                    result["content"]
                )

            iteration += 1

        return AgentResponse(
            content="抱歉，处理超时。请稍后重试。",
            tool_executions=tool_executions,
            finish_reason="max_iterations",
            usage=TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        )

    async def _call_llm(self, conversation: Conversation, tool_schemas: list[dict]) -> Any:
        """调用LLM"""
        messages = conversation.get_context_messages()

        # 添加系统提示
        system_message = {
            "role": "system",
            "content": """你是一个智能助手，可以使用工具来帮助用户。

当你需要调用工具时，请输出以下JSON格式：
{"name": "工具名称", "arguments": {"参数名": "参数值"}}

当你收到工具的执行结果后，请直接用自然语言回答用户的问题，不要再次输出JSON格式的工具调用。

可用工具：
- web_search: 搜索互联网获取实时信息，参数: query(搜索词), limit(结果数量，可选)
"""
        }

        # 将系统消息放在最前面
        messages = [system_message] + messages

        usage_info = TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        content_parts = []
        tool_calls = []

        async for chunk in self.llm_client.chat(
            messages=messages,
            tools=tool_schemas if tool_schemas else None,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens
        ):
            if isinstance(chunk, dict):
                if "usage" in chunk:
                    u = chunk["usage"]
                    usage_info = TokenUsage(
                        prompt_tokens=u.get("prompt_tokens", 0),
                        completion_tokens=u.get("completion_tokens", 0),
                        total_tokens=u.get("total_tokens", 0)
                    )

                if "choices" in chunk and chunk["choices"]:
                    choice = chunk["choices"][0]
                    msg = choice.get("message", {})
                    if msg.get("content"):
                        content_parts.append(msg["content"])
                    if msg.get("tool_calls"):
                        tool_calls = msg["tool_calls"]

        content = "".join(content_parts)

        # 如果 API 没有返回 tool_calls，尝试从文本中解析
        if not tool_calls and content:
            parsed_tool_calls = self._parse_tool_calls_from_text(content)
            if parsed_tool_calls:
                tool_calls = parsed_tool_calls
                # 清空内容，因为我们要执行工具
                content = ""
            else:
                # 如果解析失败，打印调试信息
                print(f"[DEBUG] 无法解析工具调用，原始内容: {content[:200]}...")

        class LLMResponse:
            def __init__(self, content, tool_calls, usage):
                self.content = content
                self.tool_calls = tool_calls
                self.usage = usage

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            usage=usage_info
        )

    def _parse_tool_calls_from_text(self, text: str) -> list[dict]:
        """从文本中解析工具调用

        某些模型可能不支持 function calling API，而是在文本中输出工具调用格式。
        这个方法尝试从文本中提取工具调用。
        """
        tool_calls = []

        # 尝试匹配多种格式的工具调用
        # 格式1: {"name": "xxx", "arguments": {...}}
        # 格式2: {"name": "xxx", "arguments": {"key": "value"}}
        patterns = [
            # 宽松匹配，允许嵌套 JSON
            r'\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*(\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})\s*\}',
            # 更宽松的匹配
            r'\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*(\{.*?\})\s*\}',
        ]

        for pattern in patterns:
            matches = re.findall(pattern, text, re.DOTALL)
            for i, (name, args_str) in enumerate(matches):
                try:
                    arguments = json.loads(args_str)
                    # 验证工具名称不为空
                    if name and name.strip():
                        tool_calls.append({
                            "id": f"call_{i}",
                            "name": name,
                            "arguments": arguments
                        })
                except json.JSONDecodeError:
                    continue
            if tool_calls:
                break

        return tool_calls

    async def stream_chat(
        self,
        message: str,
        conversation_id: str | None = None,
        **kwargs
    ) -> Any:
        """流式返回响应"""
        conversation = self._get_or_create_conversation(conversation_id)
        conversation.add_user_message(message)
        tool_schemas = self.registry.get_tool_schemas()

        async for chunk in self.llm_client.stream_chat(
            messages=conversation.get_context_messages(),
            tools=tool_schemas if tool_schemas else None,
            temperature=kwargs.get("temperature", self.config.temperature),
            max_tokens=kwargs.get("max_tokens", self.config.max_tokens)
        ):
            yield chunk

    def _get_or_create_conversation(self, conversation_id: str | None = None) -> Conversation:
        """获取或创建会话"""
        if conversation_id:
            conversation = self.conversation_manager.get_conversation(conversation_id)
            if not conversation:
                conversation = self.conversation_manager.create_conversation(
                    conversation_id=conversation_id
                )
        else:
            conversation = self.conversation_manager.create_conversation()
        return conversation

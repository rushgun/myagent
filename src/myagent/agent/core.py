"""
Agent核心模块
使用 LangGraph create_react_agent 实现主要的 Agent 逻辑
"""
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

from myagent.agent.exceptions import ToolExecutionError
from myagent.agent.llm_factory import create_llm
from myagent.agent.models import AgentResponse, ExecutionStatus, TokenUsage, ToolExecution
from myagent.tools import LANGCHAIN_TOOLS


class AgentConfig:
    """Agent配置"""

    model: str = "qwen2.5-coder:14b"
    temperature: float = 0.7
    max_tokens: int = 4096
    timeout: int = 120
    max_tool_calls: int = 5
    provider: str = "ollama"


class Agent:
    """LangGraph 工具 Agent

    主要入口类，管理与 LLM 的交互和工具调用
    使用 LangGraph 的 create_react_agent 实现
    """

    def __init__(
        self,
        model: str = "qwen2.5-coder:14b",
        provider: str = "ollama",
        api_key: str | None = None,
        base_url: str | None = None,
        tools: list[BaseTool] | None = None,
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

        # 初始化LLM
        self.llm = create_llm(
            model=self.config.model,
            provider=self.config.provider,
            api_key=api_key,
            base_url=base_url,
            temperature=self.config.temperature,
            timeout=self.config.timeout
        )

        # 初始化工具列表
        self._tools: list[BaseTool] = list(tools) if tools else list(LANGCHAIN_TOOLS)

        self._tool_names: set[str] = {tool.name for tool in self._tools}

        # 初始化 checkpointer 用于多轮对话
        self._checkpointer = MemorySaver()

        # 创建 LangGraph agent
        self._agent = create_react_agent(
            model=self.llm,
            tools=self._tools,
            checkpointer=self._checkpointer,
        )

    def register_tool(self, tool: BaseTool) -> None:
        """注册自定义工具

        Args:
            tool: LangChain BaseTool 实例
        """
        if tool.name in self._tool_names:
            return  # 工具已存在，忽略
        self._tools.append(tool)
        self._tool_names.add(tool.name)
        # 重新创建 agent
        self._agent = create_react_agent(
            model=self.llm,
            tools=self._tools,
            checkpointer=self._checkpointer,
        )

    def unregister_tool(self, name: str) -> bool:
        """注销工具

        Args:
            name: 工具名称

        Returns:
            是否成功注销
        """
        if name not in self._tool_names:
            return False
        self._tools = [t for t in self._tools if t.name != name]
        self._tool_names.discard(name)
        # 重新创建 agent
        self._agent = create_react_agent(
            model=self.llm,
            tools=self._tools,
            checkpointer=self._checkpointer,
        )
        return True

    def list_tools(self) -> list[str]:
        """列出所有已注册工具

        Returns:
            工具名称列表
        """
        return list(self._tool_names)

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
        # 使用 thread_id (LangGraph 的概念) 来管理会话
        thread_id = conversation_id or "default"

        # 准备输入
        inputs = {"messages": [HumanMessage(content=message)]}

        # 配置
        config = {"configurable": {"thread_id": thread_id}}

        # 执行 agent
        tool_executions = []
        final_content = ""
        usage_info = TokenUsage(prompt_tokens=0, completion_tokens=1, total_tokens=2)

        try:
            result = await self._agent.ainvoke(inputs, config)

            # 提取消息
            messages = result.get("messages", [])
            if messages:
                # 获取最后一条 AI 消息
                for msg in reversed(messages):
                    if isinstance(msg, AIMessage):
                        final_content = msg.content or ""
                        break

                # 提取工具执行记录
                for msg in messages:
                    if isinstance(msg, ToolMessage):
                        # 查找对应的工具调用
                        tool_executions.append(ToolExecution(
                            id=msg.tool_call_id or "",
                            tool_name=msg.name or "unknown",
                            input={},
                            status=ExecutionStatus.SUCCESS,
                            output=msg.content,
                        ))

        except Exception as e:
            # 处理错误
            return AgentResponse(
                content=f"抱歉，处理您的请求时出现错误: {str(e)}",
                tool_executions=tool_executions,
                finish_reason="error",
                usage=usage_info,
                conversation_id=thread_id
            )

        return AgentResponse(
            content=final_content,
            tool_executions=tool_executions,
            finish_reason="stop",
            usage=usage_info,
            conversation_id=thread_id
        )

    async def stream_chat(
        self,
        message: str,
        conversation_id: str | None = None,
        **kwargs
    ):
        """流式返回响应

        Args:
            message: 用户消息
            conversation_id: 会话ID（用于多轮对话）
            **kwargs: 额外配置

        Yields:
            流式响应内容
        """
        # 使用 thread_id (LangGraph 的概念) 来管理会话
        thread_id = conversation_id or "default"

        # 准备输入
        inputs = {"messages": [HumanMessage(content=message)]}

        # 配置
        config = {"configurable": {"thread_id": thread_id}}

        # 流式执行 agent
        async for step in self._agent.astream(inputs, config, stream_mode="updates"):
            if "agent" in step:
                message_content = step["agent"]["messages"][0]
                if hasattr(message_content, "content") and message_content.content:
                    yield {
                        "type": "content",
                        "content": message_content.content
                    }
                if hasattr(message_content, "tool_calls") and message_content.tool_calls:
                    for tool_call in message_content.tool_calls:
                        yield {
                            "type": "tool_call",
                            "name": tool_call["name"],
                            "arguments": tool_call["args"]
                        }
            elif "tools" in step:
                tool_message = step["tools"]["messages"][0]
                yield {
                    "type": "tool_result",
                    "content": tool_message.content
                }

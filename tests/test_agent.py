"""
测试Agent核心模块
"""
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from myagent.agent.core import Agent, AgentConfig
from myagent.agent.models import AgentResponse, ExecutionStatus, ToolExecution
from langchain_core.tools import tool


class TestAgentConfig:
    """测试Agent配置"""

    def test_default_config(self):
        """测试默认配置"""
        config = AgentConfig()
        assert config.model is not None
        assert config.provider == "ollama"

    def test_custom_config_values(self):
        """测试自定义配置值"""
        config = AgentConfig()
        config.model = "gpt-4"
        config.provider = "openai"
        assert config.model == "gpt-4"
        assert config.provider == "openai"


class TestAgent:
    """测试Agent类"""

    def test_agent_initialization(self):
        """测试Agent初始化"""
        agent = Agent(model="test-model", provider="ollama")
        assert agent.config.model == "test-model"
        assert agent.config.provider == "ollama"

    def test_list_tools(self):
        """测试列出工具"""
        agent = Agent(model="test-model", provider="ollama")
        tools = agent.list_tools()
        assert isinstance(tools, list)
        # 默认注册了 get_weather 和 web_search 工具
        assert "get_weather" in tools
        assert "web_search" in tools

    def test_agent_with_custom_tools(self):
        """测试使用自定义工具"""
        @tool
        def mock_tool(input: str) -> str:
            """A mock tool for testing"""
            return f"Processed: {input}"

        agent = Agent(model="test-model", provider="ollama")
        agent.register_tool(mock_tool)
        tools = agent.list_tools()
        assert "mock_tool" in tools

    def test_unregister_tool(self):
        """测试注销工具"""
        @tool
        def temp_tool(input: str) -> str:
            """A temporary tool for testing"""
            return f"Temp: {input}"

        agent = Agent(model="test-model", provider="ollama")
        agent.register_tool(temp_tool)
        assert "temp_tool" in agent.list_tools()

        result = agent.unregister_tool("temp_tool")
        assert result is True
        assert "temp_tool" not in agent.list_tools()

    def test_unregister_nonexistent_tool(self):
        """测试注销不存在的工具"""
        agent = Agent(model="test-model", provider="ollama")
        result = agent.unregister_tool("nonexistent_tool")
        assert result is False


class TestAgentResponse:
    """测试Agent响应模型"""

    def test_response_creation(self):
        """测试响应创建"""
        response = AgentResponse(
            content="Test response",
            tool_executions=[],
        )
        assert response.content == "Test response"
        assert response.tool_executions == []

    def test_response_with_tool_execution(self):
        """测试带工具执行的响应"""
        execution = ToolExecution(
            id=str(uuid.uuid4()),
            tool_name="mock_tool",
            input={"input": "test"},
            status=ExecutionStatus.SUCCESS,
            output="Processed: test",
        )
        response = AgentResponse(
            content="Test response",
            tool_executions=[execution],
        )
        assert len(response.tool_executions) == 1
        assert response.tool_executions[0].tool_name == "mock_tool"
        assert response.tool_executions[0].status == ExecutionStatus.SUCCESS


# 保留对原有 mock_tool fixture 的兼容性
@pytest.fixture
def mock_tool():
    """创建模拟工具用于测试 (保留用于 conftest.py 兼容性)"""
    @tool
    def mock_tool_func(input: str) -> str:
        """A mock tool for testing"""
        return f"Processed: {input}"

    return mock_tool_func


@pytest.fixture
def sample_tool_execution():
    """创建示例工具执行记录"""
    return ToolExecution(
        id=str(uuid.uuid4()),
        tool_name="mock_tool",
        input={"input": "test"},
        status=ExecutionStatus.SUCCESS,
        output="Processed: test",
    )

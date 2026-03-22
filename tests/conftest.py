"""
Pytest配置文件
提供共享fixtures和测试配置
"""
import asyncio
from collections.abc import Generator
from unittest.mock import AsyncMock, MagicMock

import pytest

# 配置pytest-asyncio
pytest_plugins = ('pytest_asyncio',)


@pytest.fixture(scope="session")
def event_loop() -> Generator:
    """创建事件循环用于异步测试"""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def mock_env(monkeypatch):
    """模拟环境变量"""
    monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
    return {"OPENAI_API_KEY": "test-api-key"}


@pytest.fixture
def mock_openai_client():
    """模拟OpenAI客户端"""
    client = MagicMock()
    client.chat = MagicMock()
    client.chat.completions = MagicMock()
    client.chat.completions.create = AsyncMock()
    return client


@pytest.fixture
def mock_tool():
    """创建模拟工具用于测试"""
    from myagent.tools.base import Tool

    class MockTool(Tool):
        @property
        def name(self) -> str:
            return "mock_tool"

        @property
        def description(self) -> str:
            return "A mock tool for testing"

        @property
        def parameters(self) -> dict:
            return {
                "type": "object",
                "properties": {
                    "input": {
                        "type": "string",
                        "description": "Test input"
                    }
                },
                "required": ["input"]
            }

        async def execute(self, input: str) -> str:
            return f"Processed: {input}"

    return MockTool()


@pytest.fixture
def sample_tool_execution():
    """创建示例工具执行记录"""
    import uuid
    from datetime import datetime

    from myagent.agent.models import ExecutionStatus, ToolExecution

    return ToolExecution(
        id=str(uuid.uuid4()),
        tool_name="mock_tool",
        input={"input": "test"},
        status=ExecutionStatus.SUCCESS,
        output="Processed: test",
        started_at=datetime.now(),
        completed_at=datetime.now(),
        duration_ms=100
    )


@pytest.fixture
def sample_messages():
    """创建示例消息列表"""
    return [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
    ]

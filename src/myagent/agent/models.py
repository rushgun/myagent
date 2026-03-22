"""
核心数据模型
定义Agent系统中使用的核心数据模型
"""
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ExecutionStatus(str, Enum):
    """执行状态枚举"""
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    TIMEOUT = "timeout"


class TokenUsage(BaseModel):
    """Token使用统计"""
    prompt_tokens: int = Field(..., ge=0, description="输入token数量")
    completion_tokens: int = Field(..., ge=0, description="输出token数量")
    total_tokens: int = Field(..., ge=0, description="总token数量")

    class Config:
        extra = "forbid"


class ToolExecution(BaseModel):
    """工具执行记录

    表示单次工具调用的完整执行记录
    """
    id: str = Field(..., description="执行ID（UUID）")
    tool_name: str = Field(..., description="调用的工具名")
    input: dict = Field(default_factory=dict, description="输入参数")
    status: ExecutionStatus = Field(default=ExecutionStatus.PENDING, description="执行状态")
    output: Any | None = Field(default=None, description="执行结果")
    error: str | None = Field(default=None, description="错误信息")
    started_at: datetime = Field(default_factory=datetime.now, description="开始时间")
    completed_at: datetime | None = Field(default=None, description="完成时间")
    duration_ms: int | None = Field(default=None, ge=0, description="执行耗时（毫秒）")

    class Config:
        use_enum_values = True

    def mark_running(self) -> None:
        """标记为运行中"""
        self.status = ExecutionStatus.RUNNING
        self.started_at = datetime.now()

    def mark_success(self, output: Any) -> None:
        """标记为成功"""
        self.status = ExecutionStatus.SUCCESS
        self.output = output
        self.completed_at = datetime.now()
        self.duration_ms = int(
            (self.completed_at - self.started_at).total_seconds * 1000
        )

    def mark_failed(self, error: str) -> None:
        """标记为失败"""
        self.status = ExecutionStatus.FAILED
        self.error = error
        self.completed_at = datetime.now()
        self.duration_ms = int(
            (self.completed_at - self.started_at).total_seconds * 1000
        )

    def mark_timeout(self) -> None:
        """标记为超时"""
        self.status = ExecutionStatus.TIMEOUT
        self.error = "Operation timed out"
        self.completed_at = datetime.now()
        self.duration_ms = int(
            (self.completed_at - self.started_at).total_seconds * 1000
        )


class Message(BaseModel):
    """消息模型

    表示对话中的单条消息
    """
    role: str = Field(..., description="角色: user/assistant/tool")
    content: str = Field(default="", description="消息内容")
    tool_calls: list[dict] | None = Field(default=None, description="工具调用列表（assistant消息）")
    tool_call_id: str | None = Field(default=None, description="对应的工具调用ID（tool消息）")
    name: str | None = Field(default=None, description="工具名称（tool消息）")

    class Config:
        extra = "forbid"

    @classmethod
    def user_message(cls, content: str) -> "Message":
        """创建用户消息"""
        return cls(role="user", content=content)

    @classmethod
    def assistant_message(cls, content: str, tool_calls: list[dict] | None = None) -> "Message":
        """创建助手消息"""
        return cls(role="assistant", content=content, tool_calls=tool_calls)

    @classmethod
    def tool_message(cls, tool_call_id: str, content: str, name: str | None = None) -> "Message":
        """创建工具响应消息"""
        return cls(role="tool", content=content, tool_call_id=tool_call_id, name=name)


class FinishReason(str, Enum):
    """结束原因枚举"""
    STOP = "stop"
    TOOL_CALLS = "tool_calls"
    MAX_TOKENS = "max_tokens"
    ERROR = "error"


class AgentResponse(BaseModel):
    """Agent响应模型

    返回给用户的完整响应
    """
    content: str = Field(default="", description="自然语言响应")
    tool_executions: list[ToolExecution] = Field(default_factory=list, description="工具执行记录")
    finish_reason: FinishReason = Field(default=FinishReason.STOP, description="结束原因")
    usage: TokenUsage | None = Field(default=None, description="Token使用统计")
    conversation_id: str | None = Field(default=None, description="会话ID")

    class Config:
        use_enum_values = True


class SessionConfig(BaseModel):
    """会话配置"""
    model: str = Field(default="gpt-4", description="使用的模型")
    temperature: float = Field(default=0.0, ge=0, le=2, description="温度参数")
    max_tokens: int = Field(default=4096, ge=1, description="最大token数")
    timeout: int = Field(default=30, ge=1, description="整体超时时间（秒）")

    class Config:
        extra = "forbid"


class Conversation(BaseModel):
    """会话模型

    维护用户交互上下文
    """
    id: str = Field(..., description="会话ID（UUID）")
    messages: list[Message] = Field(default_factory=list, description="消息历史")
    tools: list[str] = Field(default_factory=list, description="可用工具名称列表")
    config: SessionConfig = Field(default_factory=SessionConfig, description="会话配置")
    created_at: datetime = Field(default_factory=datetime.now, description="创建时间")
    updated_at: datetime = Field(default_factory=datetime.now, description="最后更新时间")

    class Config:
        extra = "forbid"

    def add_message(self, message: Message) -> None:
        """添加消息到历史"""
        self.messages.append(message)
        self.updated_at = datetime.now()

    def get_context_messages(self) -> list[dict]:
        """获取用于LLM调用的消息格式"""
        return [
            {"role": msg.role, "content": msg.content}
            for msg in self.messages
        ]

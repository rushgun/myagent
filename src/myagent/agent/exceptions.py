"""
异常定义模块
定义Agent系统中使用的所有自定义异常类型
"""
from typing import Any


class MyAgentError(Exception):
    """Agent系统基础异常类"""

    def __init__(self, message: str, details: dict | None = None):
        self.message = message
        self.details = details or {}
        super().__init__(self.message)

    def __str__(self) -> str:
        if self.details:
            return f"{self.message} - Details: {self.details}"
        return self.message


class ToolRegistrationError(MyAgentError):
    """工具注册错误

    当工具注册失败时抛出，包括：
    - 工具名称冲突
    - 工具定义无效
    - 参数模式验证失败
    """

    def __init__(self, message: str, tool_name: str | None = None, details: dict | None = None):
        self.tool_name = tool_name
        if tool_name:
            message = f"Tool '{tool_name}': {message}"
        super().__init__(message, details)


class ToolExecutionError(MyAgentError):
    """工具执行错误

    当工具执行失败时抛出，包括：
    - 执行过程中的异常
    - 参数验证失败
    - 返回值格式错误
    """

    def __init__(
        self,
        message: str,
        tool_name: str | None = None,
        execution_id: str | None = None,
        details: dict | None = None
    ):
        self.tool_name = tool_name
        self.execution_id = execution_id
        if tool_name:
            message = f"Tool '{tool_name}' execution failed: {message}"
        super().__init__(message, details)


class ToolNotFoundError(MyAgentError):
    """工具未找到错误

    当尝试调用不存在的工具时抛出
    """

    def __init__(self, tool_name: str, available_tools: list | None = None):
        self.tool_name = tool_name
        self.available_tools = available_tools or []
        message = f"Tool '{tool_name}' not found"
        if available_tools:
            message += f". Available tools: {', '.join(available_tools)}"
        super().__init__(message)


class ProviderError(MyAgentError):
    """LLM提供商错误

    当与LLM提供商通信失败时抛出，包括：
    - API请求失败
    - 认证错误
    - 速率限制
    - 模型不可用
    """

    def __init__(
        self,
        message: str,
        provider: str | None = None,
        status_code: int | None = None,
        details: dict | None = None
    ):
        self.provider = provider
        self.status_code = status_code
        if provider:
            message = f"Provider '{provider}' error: {message}"
        if status_code:
            message = f"{message} (status: {status_code})"
        super().__init__(message, details)


class TimeoutError(MyAgentError):
    """超时错误

    当操作超过指定时间限制时抛出，包括：
    - 工具执行超时
    - API请求超时
    - 整体操作超时
    """

    def __init__(
        self,
        message: str,
        operation: str | None = None,
        timeout_seconds: float | None = None,
        details: dict | None = None
    ):
        self.operation = operation
        self.timeout_seconds = timeout_seconds
        if operation:
            message = f"Operation '{operation}' timed out"
        if timeout_seconds:
            message = f"{message} after {timeout_seconds}s"
        super().__init__(message, details)


class ParameterValidationError(MyAgentError):
    """参数验证错误

    当工具参数验证失败时抛出
    """

    def __init__(
        self,
        message: str,
        parameter_name: str | None = None,
        expected_type: str | None = None,
        actual_value: Any | None = None,
        details: dict | None = None
    ):
        self.parameter_name = parameter_name
        self.expected_type = expected_type
        self.actual_value = actual_value
        if parameter_name:
            message = f"Parameter '{parameter_name}': {message}"
        if expected_type and actual_value is not None:
            message = f"{message}. Expected {expected_type}, got {type(actual_value).__name__}"
        super().__init__(message, details)


class AllProvidersFailedError(MyAgentError):
    """所有提供商失败错误

    当所有搜索引擎提供商都失败时抛出
    """

    def __init__(
        self,
        message: str = "All search providers failed",
        providers: list | None = None,
        errors: list | None = None,
        details: dict | None = None
    ):
        self.providers = providers or []
        self.errors = errors or []
        if providers:
            message = f"{message}. Tried providers: {', '.join(providers)}"
        super().__init__(message, details)

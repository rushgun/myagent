"""
工具基类模块
定义Tool抽象基类和ToolParameter模型
"""
from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class ParameterType(str, Enum):
    """参数类型枚举"""
    STRING = "string"
    INTEGER = "integer"
    NUMBER = "number"
    BOOLEAN = "boolean"
    ARRAY = "array"
    OBJECT = "object"


class ToolParameter(BaseModel):
    """工具参数定义

    定义工具接受的输入参数结构
    """
    name: str = Field(..., description="参数名称")
    type: ParameterType = Field(..., description="参数类型")
    required: bool = Field(default=True, description="是否必需")
    default: Any | None = Field(default=None, description="默认值（可选参数）")
    description: str = Field(..., description="参数说明")
    enum: list[Any] | None = Field(default=None, description="枚举值（可选）")
    items: Optional["ToolParameter"] = Field(default=None, description="数组元素类型")

    class Config:
        use_enum_values = True

    def to_json_schema_property(self) -> dict:
        """转换为JSON Schema属性格式"""
        schema = {
            "type": self.type.value,
            "description": self.description
        }
        if self.enum:
            schema["enum"] = self.enum
        if self.items:
            schema["items"] = self.items.to_json_schema_property()
        return schema


class Tool(ABC):
    """工具抽象基类

    所有工具必须继承此类并实现以下属性和方法：
    - name: 工具唯一标识符
    - description: 工具功能描述
    - parameters: 参数JSON Schema（可选）
    - execute: 异步执行方法
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """工具唯一标识符

        必须符合正则表达式: ^[a-zA-Z_][a-zA-Z0-9_]*$
        """
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """工具功能描述

        长度应在10-500字符之间，供LLM理解工具用途
        """
        pass

    @property
    def parameters(self) -> dict:
        """参数JSON Schema

        Returns:
            JSON Schema格式的参数定义
        """
        return {}

    @property
    def timeout(self) -> int:
        """执行超时时间（秒）

        默认30秒
        """
        return 30

    @property
    def is_builtin(self) -> bool:
        """是否内置工具

        内置工具不能被注销
        """
        return False

    @abstractmethod
    async def execute(self, **kwargs) -> Any:
        """执行工具

        Args:
            **kwargs: 工具参数

        Returns:
            执行结果

        Raises:
            ToolExecutionError: 执行失败
        """
        pass

    def to_openai_function(self) -> dict:
        """转换为OpenAI Function Calling格式

        Returns:
            OpenAI函数定义字典
        """
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters
            }
        }

    def validate_parameters(self, params: dict) -> bool:
        """验证参数是否符合定义

        Args:
            params: 要验证的参数字典

        Returns:
            验证是否通过
        """
        if not self.parameters:
            return True

        required = self.parameters.get("required", [])
        properties = self.parameters.get("properties", {})

        # 检查必需参数
        for req_param in required:
            if req_param not in params:
                return False

        # 检查参数类型（简单验证）
        for key, value in params.items():
            if key in properties:
                expected_type = properties[key].get("type")
                if expected_type and not self._check_type(value, expected_type):
                    return False

        return True

    @staticmethod
    def _check_type(value: Any, expected_type: str) -> bool:
        """检查值类型"""
        type_mapping = {
            "string": str,
            "integer": int,
            "number": (int, float),
            "boolean": bool,
            "array": list,
            "object": dict
        }
        expected = type_mapping.get(expected_type)
        if expected is None:
            return True
        return isinstance(value, expected)


def tool(
    name: str,
    description: str,
    parameters: dict | None = None,
    timeout: int = 30
) -> Callable:
    """工具装饰器

    用于快速创建简单工具函数

    Args:
        name: 工具名称
        description: 工具描述
        parameters: 参数JSON Schema
        timeout: 执行超时时间

    Returns:
        装饰器函数

    Example:
        @tool(
            name="calculator",
            description="执行数学计算",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "数学表达式"}
                },
                "required": ["expression"]
            }
        )
        async def calculate(expression: str) -> float:
            return eval(expression)
    """
    def decorator(func: Callable) -> Tool:
        class FunctionTool(Tool):
            @property
            def name(self) -> str:
                return name

            @property
            def description(self) -> str:
                return description

            @property
            def parameters(self) -> dict:
                return parameters or {}

            @property
            def timeout(self) -> int:
                return timeout

            async def execute(self, **kwargs) -> Any:
                return await func(**kwargs) if asyncio.iscoroutinefunction(func) else func(**kwargs)

        return FunctionTool()

    return decorator


# 导入asyncio用于装饰器
import asyncio

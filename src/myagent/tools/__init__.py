"""
工具模块
"""
from myagent.tools.weather import get_weather
from myagent.tools.web_search import web_search

# LangChain 工具列表
LANGCHAIN_TOOLS = [get_weather, web_search]

# 保留旧工具基类以兼容性
from myagent.tools.base import Tool, ToolParameter

__all__ = ["get_weather", "web_search", "LANGCHAIN_TOOLS", "Tool", "ToolParameter"]

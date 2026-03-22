"""
Web搜索工具模块
使用 LangChain @tool 装饰器实现支持多搜索引擎降级的 web_search 工具
"""

from typing import Annotated

from langchain_core.tools import tool

from myagent.agent.exceptions import (
    AllProvidersFailedError,
    ToolExecutionError,
)
from myagent.tools.search_providers import (
    get_default_providers,
)


@tool
async def web_search(
    query: Annotated[str, "搜索查询关键词"],
    limit: Annotated[int, "返回结果数量限制 (1-10)"] = 10,
) -> dict:
    """搜索互联网获取实时信息。当需要查找最新新闻、天气、事件或其他实时信息时使用此工具。支持多个搜索引擎提供商，主提供商失败时自动切换到备用提供商。"""
    providers = get_default_providers()
    fallback_on_failure = True
    actual_limit = limit or 10

    if not providers:
        raise AllProvidersFailedError("No search providers configured")

    errors = []

    for provider in providers:
        try:
            results = await provider.search(query, actual_limit)

            if results:
                return {
                    "results": [
                        {
                            "title": r.title,
                            "url": r.url,
                            "snippet": r.snippet,
                        }
                        for r in results[:actual_limit]
                    ],
                    "provider": provider.name,
                    "total": len(results)
                }
        except Exception as e:
            errors.append({
                "provider": provider.name,
                "error": str(e)
            })

            if not fallback_on_failure:
                raise ToolExecutionError(
                    f"Search failed with provider {provider.name}: {e}",
                    tool_name="web_search"
                )
            # 继续尝试下一个提供商
            continue

    # 所有提供商都失败
    raise AllProvidersFailedError(
        "All search providers failed",
        providers=[p.name for p in providers],
        errors=errors
    )

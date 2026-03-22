"""
搜索引擎提供商模块
实现多搜索引擎提供商抽象和具体实现
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx
from duckduckgo_search import DDGS

from myagent.agent.exceptions import ProviderError

import logging

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """搜索结果"""
    title: str
    url: str
    snippet: str
    position: int  # 结果位置


class SearchProvider(ABC):
    """搜索引擎提供商抽象基类"""

    @property
    @abstractmethod
    def name(self) -> str:
        """提供商名称"""
        pass

    @property
    @abstractmethod
    def is_available(self) -> bool:
        """检查提供商是否可用（如有API密钥等）"""
        pass

    @abstractmethod
    async def search(self, query: str, limit: int = 10) -> list[SearchResult]:
        """
        执行搜索

        Args:
            query: 搜索查询
            limit: 返回结果数量限制

        Returns:
            搜索结果列表

        Raises:
            ProviderError: 搜索失败
        """
        pass


class DuckDuckGoProvider(SearchProvider):
    """DuckDuckGo搜索提供商

    免费、无需API密钥的搜索引擎
    """

    @property
    def name(self) -> str:
        return "duckduckgo"

    @property
    def is_available(self) -> bool:
        """DuckDuckGo始终可用（无需API密钥）"""
        return True

    async def search(self, query: str, limit: int = 10) -> list[SearchResult]:
        """
        使用DuckDuckGo执行搜索

        Args:
            query: 搜索查询
            limit: 返回结果数量限制

        Returns:
            搜索结果列表
        """
        try:
            results = []
            # DDGS 不支持 async，使用同步方式
            with DDGS() as ddgs:
                search_results = list(ddgs.text(query, max_results=limit))

                if search_results:
                    for i, result in enumerate(search_results[:limit]):
                        results.append(SearchResult(
                            title=result.get("title", ""),
                            url=result.get("href", ""),
                            snippet=result.get("body", ""),
                            position=i + 1
                        ))

            return results

        except Exception as e:
            logger.error(f"DuckDuckGo search failed: {e}")
            raise ProviderError(
                message=f"DuckDuckGo search failed: {e}",
                provider=self.name,
                details={"query": query, "error": str(e)}
            )


class SerpAPIProvider(SearchProvider):
    """SerpAPI搜索提供商

    高质量搜索结果，需要API密钥
    """

    def __init__(self, api_key: str):
        """
        初始化SerpAPI提供商

        Args:
            api_key: SerpAPI密钥
        """
        self.api_key = api_key
        self.base_url = "https://serpapi.com/search"

    @property
    def name(self) -> str:
        return "serpapi"

    @property
    def is_available(self) -> bool:
        """检查API密钥是否配置"""
        return bool(self.api_key)

    async def search(self, query: str, limit: int = 10) -> list[SearchResult]:
        """
        使用SerpAPI执行搜索

        Args:
            query: 搜索查询
            limit: 返回结果数量限制

        Returns:
            搜索结果列表
        """
        if not self.is_available:
            raise ProviderError(
                message="SerpAPI key not configured",
                provider=self.name
            )

        try:
            params = {
                "q": query,
                "api_key": self.api_key,
                "num": limit
            }

            async with httpx.AsyncClient() as client:
                response = await client.get(self.base_url, params=params)
                response.raise_for_status()
                data = response.json()

            results = []
            if "organic_results" in data:
                for i, result in enumerate(data["organic_results"][:limit]):
                    results.append(SearchResult(
                        title=result.get("title", ""),
                        url=result.get("link", ""),
                        snippet=result.get("snippet", ""),
                        position=i + 1
                    ))

            return results

        except httpx.HTTPStatusError as e:
            raise ProviderError(
                message=f"SerpAPI request failed: {e}",
                provider=self.name,
                status_code=e.response.status_code
            )
        except Exception as e:
            raise ProviderError(
                message=f"SerpAPI search failed: {e}",
                provider=self.name,
                details={"query": query, "error": str(e)}
            )


class BingSearchProvider(SearchProvider):
    """Bing搜索提供商

    微软官方搜索API，需要API密钥
    """

    def __init__(self, api_key: str, endpoint: str = "https://api.bing.microsoft.com/v7.0/search"):
        """
        初始化Bing搜索提供商

        Args:
            api_key: Bing搜索API密钥
            endpoint: Bing API端点
        """
        self.api_key = api_key
        self.endpoint = endpoint

    @property
    def name(self) -> str:
        return "bing"

    @property
    def is_available(self) -> bool:
        """检查API密钥是否配置"""
        return bool(self.api_key)

    async def search(self, query: str, limit: int = 10) -> list[SearchResult]:
        """
        使用Bing执行搜索

        Args:
            query: 搜索查询
            limit: 返回结果数量限制

        Returns:
            搜索结果列表
        """
        if not self.is_available:
            raise ProviderError(
                message="Bing API key not configured",
                provider=self.name
            )

        try:
            headers = {"Ocp-Apim-Subscription-Key": self.api_key}
            params = {
                "q": query,
                "count": limit,
                "responseFilter": "webpages"
            }

            async with httpx.AsyncClient() as client:
                response = await client.get(self.endpoint, headers=headers, params=params)
                response.raise_for_status()
                data = response.json()

            results = []
            if "webPages" in data:
                for i, result in enumerate(data["webPages"]["value"][:limit]):
                    results.append(SearchResult(
                        title=result.get("name", ""),
                        url=result.get("url", ""),
                        snippet=result.get("snippet", ""),
                        position=i + 1
                    ))

            return results

        except httpx.HTTPStatusError as e:
            raise ProviderError(
                message=f"Bing request failed: {e}",
                provider=self.name,
                status_code=e.response.status_code
            )
        except Exception as e:
            raise ProviderError(
                message=f"Bing search failed: {e}",
                provider=self.name,
                details={"query": query, "error": str(e)}
            )


def get_default_providers() -> list[SearchProvider]:
        """获取默认搜索提供商列表

    Returns:
            配置好的搜索提供商列表（按优先级排序）
        """
        import os
        providers = []

        # DuckDuckGo始终可用（无需配置）
        providers.append(DuckDuckGoProvider())

        # SerpAPI（可选)
        serpapi_key = os.getenv("SERPAPI_KEY")
        if serpapi_key:
            providers.append(SerpAPIProvider(serpapi_key))

        # Bing(可选)
        bing_key = os.getenv("BING_SEARCH_KEY")
        bing_endpoint = os.getenv("BING_SEARCH_ENDPOINT", "https://api.bing.microsoft.com/v7.0/search")
        if bing_key:
            providers.append(BingSearchProvider(bing_key, bing_endpoint))

        return providers

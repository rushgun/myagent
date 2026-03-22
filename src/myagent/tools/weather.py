"""
天气查询工具模块
使用 Open-Meteo API 查询指定城市的天气信息
使用 LangChain @tool 装饰器
"""

from typing import Annotated

import aiohttp
from langchain_core.tools import tool

from myagent.agent.exceptions import ToolExecutionError


@tool
async def get_weather(
    city: Annotated[str, "城市名称（如：北京、上海、成都）"],
    country_code: Annotated[str, "国家代码（如：CN、US、JP），默认为 CN"] = "CN",
    unit: Annotated[str, "温度单位 (celsius 或 fahrenheit)"] = "celsius",
) -> dict:
    """查询指定城市的天气信息。当用户询问天气、温度、降雨等信息时使用此工具。返回当前天气和未来几天的预报信息。"""
    GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
    WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

    try:
        # 1. 获取城市经纬度
        location = await _get_location(city, country_code, GEOCODING_URL)
        if not location:
            raise ToolExecutionError(
                f"未找到城市: {city}",
                tool_name="get_weather"
            )

        # 2. 获取天气数据
        weather_data = await _get_weather(
            location["latitude"],
            location["longitude"],
            unit,
            WEATHER_URL
        )

        # 3. 格式化返回结果
        return {
            "city": location["name"],
            "country": location.get("country", ""),
            "latitude": location["latitude"],
            "longitude": location["longitude"],
            "timezone": weather_data.get("timezone", ""),
            "current": weather_data.get("current", {}),
            "daily": weather_data.get("daily", {}),
            "unit": unit
        }

    except ToolExecutionError:
        raise
    except Exception as e:
        raise ToolExecutionError(
            f"天气查询失败: {str(e)}",
            tool_name="get_weather"
        )


async def _get_location(city: str, country_code: str, geocoding_url: str) -> dict | None:
    """获取城市经纬度

    Args:
        city: 城市名称
        country_code: 国家代码
        geocoding_url: Geocoding API URL

    Returns:
        位置信息字典，包含 name, latitude, longitude, country 等
    """
    params = {
        "name": city,
        "count": 5,
        "language": "zh",
        "format": "json"
    }

    async with aiohttp.ClientSession() as session:
        async with session.get(geocoding_url, params=params) as response:
            if response.status != 200:
                return None

            data = await response.json()
            results = data.get("results", [])

            if not results:
                return None

            # 优先匹配国家代码
            for result in results:
                if result.get("country_code", "").upper() == country_code.upper():
                    return result

            # 如果没有匹配的国家，返回第一个结果
            return results[0]


async def _get_weather(
    latitude: float,
    longitude: float,
    unit: str,
    weather_url: str
) -> dict:
    """获取天气数据

    Args:
        latitude: 纬度
        longitude: 经度
        unit: 温度单位
        weather_url: Weather API URL

    Returns:
        天气数据字典
    """
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min",
        "timezone": "auto",
        "forecast_days": 3,
        "temperature_unit": unit
    }

    async with aiohttp.ClientSession() as session:
        async with session.get(weather_url, params=params) as response:
            if response.status != 200:
                raise ToolExecutionError(
                    f"天气API请求失败: HTTP {response.status}",
                    tool_name="get_weather"
                )

            return await response.json()

#!/usr/bin/env python3
"""测试 chat 功能"""
import asyncio
from myagent import Agent

async def test():
    agent = Agent(model='qwen2.5-coder:14b', provider='ollama', timeout=30)

    print("测试 chat - 不需要工具的问题...")
    response = await agent.chat('1+1等于几？')
    print(f"回答: {response.content}")
    print(f"工具调用: {len(response.tool_executions)} 次")
    print(f"完成原因: {response.finish_reason}")

    print("\n" + "="*50)
    print("测试搜索 - 需要工具的问题...")
    response2 = await agent.chat('帮我搜索今天的新闻')
    print(f"回答: {response2.content[:500] if response2.content else 'No content'}")
    print(f"工具调用: {len(response2.tool_executions)} 次")
    print(f"完成原因: {response2.finish_reason}")

    if response2.tool_executions:
        for exec in response2.tool_executions:
            print(f"  - 工具: {exec.tool_name}")
            print(f"    状态: {exec.status}")
            if exec.output:
                print(f"    输出: {str(exec.output)[:200]}...")

if __name__ == "__main__":
    asyncio.run(test())

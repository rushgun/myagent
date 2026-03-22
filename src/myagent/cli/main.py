"""
命令行接口
提供交互式对话和工具管理功能
"""
import asyncio
import json
import sys

import click

from myagent.agent.core import Agent
from myagent.agent.exceptions import MyAgentError


@click.group()
@click.option("--model", "-m", default="qwen2.5-coder:14b", help="Model to use")
@click.option("--provider", "-p", default="ollama", help="LLM provider")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.option("--json-output", "-j", is_flag=True, help="Output as JSON")
@click.pass_context
def cli(ctx, model, provider, verbose, json_output):
    """自定义工具Agent系统"""
    ctx.ensure_object(dict)
    ctx.obj["model"] = model
    ctx.obj["provider"] = provider
    ctx.obj["verbose"] = verbose
    ctx.obj["json_output"] = json_output


def get_agent(ctx) -> Agent:
    """获取或创建Agent实例"""
    if "agent" not in ctx.obj:
        ctx.obj["agent"] = Agent(
            model=ctx.obj["model"],
            provider=ctx.obj["provider"]
        )
    return ctx.obj["agent"]


@cli.command()
@click.pass_context
def chat(ctx):
    """启动交互式对话会话"""
    agent = get_agent(ctx)
    model = ctx.obj["model"]

    click.echo("欢迎使用自定义工具Agent系统!")
    click.echo(f"使用模型: {model}")
    click.echo("输入 'quit' 或 'exit' 退出")
    click.echo("-" * 40)

    conversation_id = None

    while True:
        try:
            user_input = click.prompt("\n你", type=str).strip()

            if user_input.lower() in ["quit", "exit"]:
                click.echo("再见!")
                break

            if not user_input:
                continue

            response = asyncio.run(agent.chat(user_input, conversation_id))
            conversation_id = response.conversation_id

            click.echo(f"\n助手: {response.content}")

            if ctx.obj["verbose"] and response.tool_executions:
                click.echo("\n工具调用:")
                for exec in response.tool_executions:
                    click.echo(f"  - {exec.tool_name}: {exec.status}")

        except KeyboardInterrupt:
            click.echo("\n再见!")
            break
        except MyAgentError as e:
            click.echo(f"\n错误: {e.message}", err=True)


@cli.command()
@click.argument("query")
@click.pass_context
def ask(ctx, query):
    """发送单次查询"""
    agent = get_agent(ctx)

    try:
        response = asyncio.run(agent.chat(query))

        if ctx.obj["json_output"]:
            output = {
                "content": response.content,
                "tool_executions": [
                    {
                        "tool_name": e.tool_name,
                        "status": e.status,
                        "output": e.output,
                        "duration_ms": e.duration_ms
                    }
                    for e in response.tool_executions
                ],
                "finish_reason": response.finish_reason
            }
            click.echo(json.dumps(output, indent=2, ensure_ascii=False))
        else:
            click.echo(response.content)

            if ctx.obj["verbose"] and response.tool_executions:
                click.echo("\n工具调用:", err=True)
                for exec in response.tool_executions:
                    click.echo(f"  - {exec.tool_name}: {exec.status} ({exec.duration_ms}ms)")

    except MyAgentError as e:
        if ctx.obj["json_output"]:
            click.echo(json.dumps({"error": e.message}, indent=2))
        else:
            click.echo(f"错误: {e.message}", err=True)
        sys.exit(1)


@cli.group()
def tool():
    """工具管理命令"""
    pass


@tool.command("list")
@click.pass_context
def tool_list(ctx):
    """列出所有已注册工具"""
    agent = get_agent(ctx)
    tools = agent.list_tools()

    if ctx.obj["json_output"]:
        click.echo(json.dumps({"tools": tools}, indent=2))
    else:
        click.echo("已注册工具:")
        for tool_info in tools:
            click.echo(f"  - {tool_info}")


@tool.command("register")
@click.argument("file", type=click.Path(exists=True))
def tool_register(file):
    """注册自定义工具"""
    # TODO: 实现动态加载工具模块
    click.echo(f"工具注册功能待实现: {file}")


@tool.command("validate")
@click.argument("file", type=click.Path(exists=True))
def tool_validate(file):
    """验证工具定义"""
    # TODO: 实现工具验证
    click.echo(f"工具验证功能待实现: {file}")


@cli.group()
def config():
    """配置管理命令"""
    pass


@config.command("set")
@click.argument("key")
@click.argument("value")
@click.pass_context
def config_set(ctx, key, value):
    """设置配置项"""
    ctx.obj[key] = value
    click.echo(f"已设置 {key} = {value}")


@config.command("get")
@click.argument("key", required=False)
@click.pass_context
def config_get(ctx, key):
    """获取配置项"""
    if key:
        value = ctx.obj.get(key, "未设置")
        click.echo(f"{key} = {value}")
    else:
        click.echo("当前配置:")
        for k, v in ctx.obj.items():
            if k not in ["agent"]:  # 跳过非配置项
                click.echo(f"  {k} = {v}")


def main():
    """主入口"""
    cli()


if __name__ == "__main__":
    main()

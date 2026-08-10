"""上证指数5分钟分时动图Agent"""
import os
import json
from datetime import datetime
from typing import Annotated

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain_openai import ChatOpenAI
from langchain_core.messages import ToolMessage
from langgraph.graph import MessagesState
from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage

from coze_coding_utils.runtime_ctx.context import default_headers
from storage.memory.memory_saver import get_memory_saver

from tools.stock_index_gif import generate_shanghai_index_gif

LLM_CONFIG = "config/agent_llm_config.json"

# 默认保留最近 20 轮对话 (40 条消息)
MAX_MESSAGES = 40


def _windowed_messages(old, new):
    """滑动窗口: 只保留最近 MAX_MESSAGES 条消息"""
    return add_messages(old, new)[-MAX_MESSAGES:]  # type: ignore


class AgentState(MessagesState):
    messages: Annotated[list[AnyMessage], _windowed_messages]


@wrap_tool_call
def handle_tool_errors(request, handler):
    """Handle tool execution errors with custom messages."""
    try:
        return handler(request)
    except Exception as e:
        return ToolMessage(
            content=f"工具执行出错: {str(e)}，请稍后重试或更换日期。",
            tool_call_id=request.tool_call["id"]
        )


def build_agent(ctx=None):
    workspace_path = os.getenv("COZE_WORKSPACE_PATH", "/workspace/projects")
    config_path = os.path.join(workspace_path, LLM_CONFIG)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    api_key = os.getenv("COZE_WORKLOAD_IDENTITY_API_KEY")
    base_url = os.getenv("COZE_INTEGRATION_MODEL_BASE_URL")

    llm = ChatOpenAI(
        model=cfg["config"].get("model"),
        api_key=api_key,
        base_url=base_url,
        temperature=cfg["config"].get("temperature", 0.7),
        streaming=True,
        timeout=cfg["config"].get("timeout", 600),
        extra_body={
            "thinking": {
                "type": cfg["config"].get("thinking", "disabled")
            }
        },
        default_headers=default_headers(ctx) if ctx else {},
    )

    agent = create_agent(
        model=llm,
        system_prompt=_build_system_prompt(cfg.get("sp")),
        tools=[generate_shanghai_index_gif],
        middleware=[handle_tool_errors],
        checkpointer=get_memory_saver(),
        state_schema=AgentState,
    )

    return agent


def _build_system_prompt(base_sp: str) -> str:
    """在系统提示词中动态注入当前日期，使LLM能正确推算相对日期。"""
    now = datetime.now()
    weekday_names = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    current_date = now.strftime("%Y-%m-%d")
    current_weekday = weekday_names[now.weekday()]
    current_time = now.strftime("%H:%M")

    date_context = (
        f"\n\n# 当前时间信息\n"
        f"当前日期: {current_date}（{current_weekday}），当前时间: {current_time}。\n"
        f"请根据以上日期信息推算用户提到的相对日期（如\"昨天\"、\"上周五\"、\"本周三\"等）为具体的 YYYY-MM-DD 格式。"
    )
    return base_sp + date_context

"""Helpers for pulling text and tool artifacts out of agent results."""

from typing import Any

from langchain_core.messages import BaseMessage, ToolMessage


def final_text(result: dict) -> str:
    """Text of the agent's last message, whether content is a str or a list of blocks."""
    content = result["messages"][-1].content
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict))


def tool_artifacts(messages: list[BaseMessage], tool_name: str) -> list[Any]:
    """Artifacts returned by every call to the named tool, in order."""
    return [
        m.artifact
        for m in messages
        if isinstance(m, ToolMessage) and m.name == tool_name and m.artifact
    ]

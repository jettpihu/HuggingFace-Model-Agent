"""Shared helpers for chat and payment (avoids circular imports).

Named hf_agent_shared (not 'shared') so Agentverse does not import a
different 'shared' package from the environment.
"""

from datetime import datetime, timezone
from uuid import uuid4

from uagents_core.contrib.protocols.chat import AgentContent, ChatMessage, TextContent


def create_text_chat(text: str, end_session: bool = False) -> ChatMessage:
    content: list[AgentContent] = [TextContent(type="text", text=text)]
    if end_session:
        from uagents_core.contrib.protocols.chat import EndSessionContent

        content.append(EndSessionContent(type="end-session"))
    return ChatMessage(
        timestamp=datetime.now(timezone.utc),
        msg_id=uuid4(),
        content=content,
    )

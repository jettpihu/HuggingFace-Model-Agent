"""
Chat protocol handler for the HuggingFace Model Agent.

- Receives ChatMessage events (from ASI:One or another agent)
- Acknowledges receipt using ChatAcknowledgement
- Extracts text content and routes it through the HF inference pipeline
- Replies with a ChatMessage using the standard Chat Protocol spec

This file makes the agent ASI:One/Agentverse compatible.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from uagents import Context, Protocol
from uagents_core.contrib.protocols.chat import (
    ChatAcknowledgement,
    ChatMessage,
    EndSessionContent,
    StartSessionContent,
    TextContent,
    chat_protocol_spec,
)

from hf_agent_shared import create_text_chat
from hf_pipeline import run_hf_pipeline


# Initialize Chat Protocol with the standard spec so ASI:One can talk to this agent
chat_proto = Protocol(spec=chat_protocol_spec)


@chat_proto.on_message(ChatMessage)
async def handle_chat_message(ctx: Context, sender: str, msg: ChatMessage):
    """Core chat entrypoint for human/agent messages via ASI:One."""
    ctx.logger.info(f"[chat] from={sender} msg_id={msg.msg_id}")

    # Always acknowledge incoming messages
    try:
        await ctx.send(
            sender,
            ChatAcknowledgement(
                timestamp=datetime.now(timezone.utc),
                acknowledged_msg_id=msg.msg_id,
            ),
        )
    except Exception as e:
        ctx.logger.warning(f"[chat] failed to send acknowledgement: {e}")

    # Process each content part
    for item in msg.content:
        if isinstance(item, StartSessionContent):
            ctx.logger.info(f"[chat] session started with {sender}")
            welcome = (
                "Hi! I'm the HuggingFace Model Agent. Describe your task (e.g., "
                "'summarize text', 'generate an image of a sunset', 'translate to French')."
            )
            await ctx.send(sender, create_text_chat(welcome))

        elif isinstance(item, TextContent):
            user_text: str = item.text or ""
            if not user_text.strip():
                await ctx.send(sender, create_text_chat("Please send a non-empty message."))
                continue

            ctx.logger.info(f"[chat] text received: {user_text[:120]}...")
            try:
                reply_text: str = await run_hf_pipeline(user_text=user_text, logger=ctx.logger)
            except Exception as e:  # ultra-defensive; pipeline already handles errors
                ctx.logger.error(f"[chat] pipeline failed: {e}")
                reply_text = "Sorry, something went wrong while processing your request. Please try again."

            await ctx.send(sender, create_text_chat(reply_text))

        elif isinstance(item, EndSessionContent):
            ctx.logger.info(f"[chat] session ended with {sender}")

        else:
            ctx.logger.info(f"[chat] unexpected content from {sender}: {type(item).__name__}")


@chat_proto.on_message(ChatAcknowledgement)
async def handle_ack(ctx: Context, sender: str, msg: ChatAcknowledgement):
    ctx.logger.info(
        f"[chat] ack from={sender} for msg_id={msg.acknowledged_msg_id} at {msg.timestamp}"
    )

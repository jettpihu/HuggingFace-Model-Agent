"""
Chat protocol handler for the HuggingFace Agent.
3 free queries per user, then 0.01 FET per query (payment protocol).
"""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from uagents import Context, Protocol
from uagents_core.contrib.protocols.chat import (
    ChatAcknowledgement,
    ChatMessage,
    TextContent,
    chat_protocol_spec,
)

from hf_pipeline import run_hf_pipeline
from payment import (
    FREE_QUERIES_PER_USER,
    PAYMENT_FET_AMOUNT,
    generate_response_after_payment,
    has_free_queries_remaining,
    increment_free_queries_used,
    request_payment_from_user,
)

chat_proto = Protocol(spec=chat_protocol_spec)

WELCOME_MSG = (
    "Hello! I'm the **HuggingFace Model Agent**\n\n"
    f"**Pricing:** Your first **{FREE_QUERIES_PER_USER} queries are free**. "
    f"After that, each query costs **{PAYMENT_FET_AMOUNT} FET** (paid via Agentverse).\n\n"
    "Send me any query — I'll find the best HuggingFace model and run it.\n\n"
    "**Examples:** Summarize text, translate, generate images, write code, TTS, and more."
)


def _create_reply(text: str) -> ChatMessage:
    return ChatMessage(
        timestamp=datetime.now(timezone.utc),
        msg_id=uuid4(),
        content=[TextContent(type="text", text=text)],
    )


@chat_proto.on_message(ChatMessage)
async def handle_chat(ctx: Context, sender: str, msg: ChatMessage):
    await ctx.send(
        sender,
        ChatAcknowledgement(
            timestamp=datetime.now(timezone.utc),
            acknowledged_msg_id=msg.msg_id,
        ),
    )

    parts = [
        item.text
        for item in msg.content
        if isinstance(item, TextContent) and item.text
    ]
    user_text = "\n".join(parts).strip()

    if not user_text:
        await ctx.send(sender, _create_reply(WELCOME_MSG))
        return

    session_id = str(ctx.session)
    awaiting_key = f"{sender}:{session_id}:awaiting_prompt"
    verified_key = f"{sender}:{session_id}:verified_payment"

    # Post-payment retry: user sends again after failed delivery (payment still valid)
    if (ctx.storage.has(awaiting_key) or ctx.storage.get(awaiting_key)) and (
        ctx.storage.has(verified_key) or ctx.storage.get(verified_key)
    ):
        ctx.logger.info("Post-payment retry: processing stored prompt")
        ctx.storage.remove(awaiting_key)
        ctx.storage.remove(verified_key)
        ctx.storage.set(f"prompt:{sender}:{session_id}", user_text)
        ctx.storage.set(f"current_prompt:{sender}:{session_id}", user_text)
        await generate_response_after_payment(ctx, sender)
        return

    ctx.logger.info(f"Query: {user_text[:120]}...")

    # Free tier: run pipeline immediately
    if has_free_queries_remaining(ctx, sender):
        response_text = await run_hf_pipeline(user_text, logger=ctx.logger)
        increment_free_queries_used(ctx, sender)
        await ctx.send(sender, _create_reply(response_text))
        return

    # Paid tier: store prompt and request payment
    ctx.logger.info(f"Requesting {PAYMENT_FET_AMOUNT} FET from {sender}")
    ctx.storage.set(f"prompt:{sender}:{session_id}", user_text)
    ctx.storage.set(f"current_prompt:{sender}:{session_id}", user_text)
    ctx.storage.remove(f"{sender}:{session_id}:request_recorded")

    desc = (
        f"HuggingFace inference — {PAYMENT_FET_AMOUNT} FET. "
        "After payment, your query runs immediately."
    )
    await request_payment_from_user(ctx, sender, description=desc)


@chat_proto.on_message(ChatAcknowledgement)
async def handle_ack(ctx: Context, sender: str, msg: ChatAcknowledgement):
    ctx.logger.info(f"ACK from {sender} for {msg.acknowledged_msg_id}")

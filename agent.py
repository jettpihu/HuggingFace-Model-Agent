"""
HuggingFace Model Agent - ASI:One Chat Agent

Searches for the best HuggingFace model based on user queries,
runs inference, and returns results via the chat protocol.
"""

import os

from uagents import Agent

from chat_proto import chat_proto
from config import ASI_ONE_API_KEY, HF_API_TOKEN
from payment import (
    FREE_QUERIES_PER_USER,
    PAYMENT_FET_AMOUNT,
    payment_proto,
    set_agent_wallet,
)

agent = Agent(
    name="HuggingFace Model Agent",
    seed=os.getenv("AGENT_SEED", "hf-model-agent-seed-phrase"),
    port=int(os.getenv("AGENT_PORT", "8001")),
    mailbox=True,
)

agent.include(chat_proto, publish_manifest=True)
agent.include(payment_proto, publish_manifest=True)
set_agent_wallet(agent.wallet)


@agent.on_event("startup")
async def on_startup(ctx):
    ctx.logger.info(f"HuggingFace Agent started → {agent.address}")
    ctx.logger.info(f"HF API Token present: {bool(HF_API_TOKEN)}")
    ctx.logger.info(f"ASI:One API Key present: {bool(ASI_ONE_API_KEY)}")
    if not HF_API_TOKEN:
        ctx.logger.warning("HF_API_TOKEN not set - inference will not work!")
    if not ASI_ONE_API_KEY:
        ctx.logger.warning("ASI_ONE_API_KEY not set - using fallback query analysis")
    ctx.logger.info(
        f"Payment: {FREE_QUERIES_PER_USER} free queries/user, then {PAYMENT_FET_AMOUNT} FET/query"
    )


if __name__ == "__main__":
    agent.run()

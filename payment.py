"""
Payment protocol — FET direct payments after free query quota.
Pattern aligned with innovation-lab-examples-1/fet-example.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from uuid import uuid4

from uagents import Context, Protocol
from uagents_core.contrib.protocols.payment import (
    CancelPayment,
    CommitPayment,
    CompletePayment,
    Funds,
    RejectPayment,
    RequestPayment,
    payment_protocol_spec,
)
from uagents_core.contrib.protocols.chat import ChatMessage as AvChatMessage, TextContent

from hf_pipeline import run_hf_pipeline
from hf_agent_shared import create_text_chat

_agent_wallet = None

FREE_QUERIES_PER_USER = int(os.getenv("FREE_QUERIES", "3"))
PAYMENT_FET_AMOUNT = os.getenv("PAYMENT_FET_AMOUNT", "0.01")


def set_agent_wallet(wallet) -> None:
    global _agent_wallet
    _agent_wallet = wallet


def _free_count_key(sender: str) -> str:
    return f"{sender}:free_queries_used"


def get_free_queries_used(ctx: Context, sender: str) -> int:
    try:
        v = ctx.storage.get(_free_count_key(sender))
        return int(v) if v is not None else 0
    except Exception:
        return 0


def increment_free_queries_used(ctx: Context, sender: str) -> None:
    n = get_free_queries_used(ctx, sender) + 1
    ctx.storage.set(_free_count_key(sender), n)


def has_free_queries_remaining(ctx: Context, sender: str) -> bool:
    return get_free_queries_used(ctx, sender) < FREE_QUERIES_PER_USER


payment_proto = Protocol(spec=payment_protocol_spec, role="seller")

FET_FUNDS = Funds(currency="FET", amount=PAYMENT_FET_AMOUNT, payment_method="fet_direct")


def verify_fet_payment_to_agent(
    transaction_id: str,
    expected_amount_fet: str,
    sender_fet_address: str,
    recipient_agent_wallet,
    logger,
    use_mainnet: bool = False,
) -> bool:
    try:
        from cosmpy.aerial.client import LedgerClient, NetworkConfig

        testnet = os.getenv("FET_USE_TESTNET", "true").lower() == "true" if not use_mainnet else False

        network_config = (
            NetworkConfig.fetchai_stable_testnet()
            if testnet
            else NetworkConfig.fetchai_mainnet()
        )
        ledger = LedgerClient(network_config)
        expected_amount_micro = int(float(expected_amount_fet) * 10**18)

        if not recipient_agent_wallet:
            logger.error("Recipient agent wallet is not set")
            return False

        expected_recipient = str(recipient_agent_wallet.address())

        logger.info(
            f"Verifying payment of {expected_amount_fet} FET from {sender_fet_address} "
            f"to {expected_recipient}"
        )

        tx_response = ledger.query_tx(transaction_id)
        if not tx_response.is_successful():
            logger.error(f"Transaction {transaction_id} was not successful")
            return False

        recipient_found = False
        amount_found = False
        sender_found = False
        denom = "atestfet" if testnet else "afet"

        for event_type, event_attrs in tx_response.events.items():
            if event_type == "transfer":
                if event_attrs.get("recipient") == expected_recipient:
                    recipient_found = True
                    if event_attrs.get("sender") == sender_fet_address:
                        sender_found = True
                    amount_str = event_attrs.get("amount", "")
                    if amount_str and amount_str.endswith(denom):
                        try:
                            amount_value = int(amount_str.replace(denom, ""))
                            if amount_value >= expected_amount_micro:
                                amount_found = True
                        except Exception:
                            pass

        if recipient_found and amount_found and sender_found:
            logger.info(f"Payment verified: {transaction_id}")
            return True

        logger.error(
            f"Payment verification failed — recipient: {recipient_found}, "
            f"amount: {amount_found}, sender: {sender_found}"
        )
        return False
    except Exception as e:
        logger.error(f"FET payment verification failed: {e}")
        return False


async def request_payment_from_user(
    ctx: Context, user_address: str, description: str | None = None
):
    session = str(ctx.session)
    fet_amount = os.getenv("PAYMENT_FET_AMOUNT", PAYMENT_FET_AMOUNT)
    accepted_funds = [Funds(currency="FET", amount=str(fet_amount), payment_method="fet_direct")]

    metadata: dict[str, str] = {
        "agent": "huggingface-model-agent",
        "service": "hf_inference",
    }

    use_testnet = os.getenv("FET_USE_TESTNET", "true").lower() == "true"
    fet_network = "stable-testnet" if use_testnet else "mainnet"
    metadata["fet_network"] = fet_network
    metadata["mainnet"] = "false" if use_testnet else "true"

    if _agent_wallet:
        metadata["provider_agent_wallet"] = str(_agent_wallet.address())

    if description:
        metadata["content"] = description
    else:
        metadata["content"] = (
            f"Pay {fet_amount} FET to run your query on HuggingFace models."
        )

    recipient_addr = str(_agent_wallet.address()) if _agent_wallet else str(ctx.agent.address)

    payment_request = RequestPayment(
        accepted_funds=accepted_funds,
        recipient=recipient_addr,
        deadline_seconds=300,
        reference=session,
        description=description or f"HuggingFace Model Agent — {fet_amount} FET per query",
        metadata=metadata,
    )

    await ctx.send(user_address, payment_request)
    ctx.logger.info(f"[payment] RequestPayment sent to {user_address}")


def _allow_retry(ctx: Context, sender: str, session_id: str) -> bool:
    retry_key = f"{sender}:{session_id}:retry_count"
    try:
        current = int(ctx.storage.get(retry_key) or 0)
    except Exception:
        current = 0
    if current >= 1:
        return False
    ctx.storage.set(retry_key, current + 1)
    ctx.storage.set(f"{sender}:{session_id}:awaiting_prompt", True)
    ctx.storage.set(f"{sender}:{session_id}:verified_payment", True)
    return True


@payment_proto.on_message(CommitPayment)
async def handle_commit_payment(ctx: Context, sender: str, msg: CommitPayment):
    ctx.logger.info(f"Received payment commitment from {sender}")
    payment_verified = False
    if msg.funds.payment_method == "fet_direct" and msg.funds.currency == "FET":
        try:
            buyer_fet_wallet = None
            if isinstance(msg.metadata, dict):
                buyer_fet_wallet = msg.metadata.get("buyer_fet_wallet") or msg.metadata.get(
                    "buyer_fet_address"
                )
            if not buyer_fet_wallet:
                ctx.logger.error("Missing buyer_fet_wallet in CommitPayment.metadata")
            else:
                use_testnet = os.getenv("FET_USE_TESTNET", "true").lower() == "true"
                payment_verified = verify_fet_payment_to_agent(
                    transaction_id=msg.transaction_id,
                    expected_amount_fet=str(msg.funds.amount),
                    sender_fet_address=buyer_fet_wallet,
                    recipient_agent_wallet=_agent_wallet,
                    logger=ctx.logger,
                    use_mainnet=not use_testnet,
                )
        except Exception as e:
            ctx.logger.error(f"FET verify error: {e}")
    else:
        ctx.logger.error(f"Unsupported payment method: {msg.funds.payment_method}")

    if payment_verified:
        ctx.logger.info(f"Payment verified from {sender}")
        await ctx.send(sender, CompletePayment(transaction_id=msg.transaction_id))
        await generate_response_after_payment(ctx, sender)
    else:
        await ctx.send(
            sender,
            CancelPayment(
                transaction_id=msg.transaction_id,
                reason="Payment verification failed",
            ),
        )


@payment_proto.on_message(RejectPayment)
async def handle_reject_payment(ctx: Context, sender: str, msg: RejectPayment):
    ctx.logger.info(f"Payment rejected by {sender}: {msg.reason}")
    await ctx.send(
        sender,
        create_text_chat(
            "Payment was cancelled. You still have your free queries if unused. "
            "Send a new message to try again."
        ),
    )


async def generate_response_after_payment(ctx: Context, user_address: str):
    session_id = str(ctx.session)
    prompt = ctx.storage.get(f"prompt:{user_address}:{session_id}") or ctx.storage.get(
        f"current_prompt:{user_address}:{session_id}"
    )
    if not prompt:
        ctx.logger.error("No prompt in storage after payment")
        await ctx.send(user_address, create_text_chat("Error: no request found. Please send your query again."))
        return

    ctx.logger.info(f"Processing paid request: {prompt[:80]}...")
    try:
        response_text = await run_hf_pipeline(prompt, logger=ctx.logger)
        await ctx.send(
            user_address,
            AvChatMessage(
                timestamp=datetime.now(timezone.utc),
                msg_id=uuid4(),
                content=[TextContent(type="text", text=response_text)],
            ),
        )
        ctx.storage.remove(f"{user_address}:{session_id}:retry_count")
    except Exception as e:
        ctx.logger.error(f"Pipeline error after payment: {e}")
        await ctx.send(user_address, create_text_chat(f"Error: {e}"))
        if _allow_retry(ctx, user_address, session_id):
            await ctx.send(
                user_address,
                create_text_chat(
                    "Request failed but payment was valid. Send your message again — no extra charge."
                ),
            )

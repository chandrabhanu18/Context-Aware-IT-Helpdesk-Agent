"""Unit tests for the context engine, token counting, and topic tracking."""

import os
import shutil
import tempfile
import pytest
from src.context_engine import (
    AgentContext,
    ContextManager,
    Message,
    apply_token_budget,
    count_tokens,
    extract_entities_and_topic,
)


def test_count_tokens():
    """Verify BPE token counting with cl100k_base."""
    assert count_tokens("") == 0
    assert count_tokens("Hello world") == 2
    # Longer prompt
    text = "The quick brown fox jumps over the lazy dog."
    assert count_tokens(text) == 10


def test_entity_extraction_ticket_id():
    """Verify extraction of IT-XXXX ticket IDs."""
    pinned = {"ticket_id": None}
    
    # Message with ticket ID
    updated_pinned, topic = extract_entities_and_topic("My ticket is IT-4921.", pinned, "general")
    assert updated_pinned["ticket_id"] == "IT-4921"
    assert topic == "ticket_triage"

    # Lowercase match normalization
    updated_pinned, topic = extract_entities_and_topic("checking on it-8812 please", pinned, "general")
    assert updated_pinned["ticket_id"] == "IT-8812"

    # Message without ticket ID preserves existing pinned ticket
    updated_pinned, topic = extract_entities_and_topic("Also my wifi dropped.", {"ticket_id": "IT-4921"}, "ticket_triage")
    assert updated_pinned["ticket_id"] == "IT-4921"
    assert topic == "wifi_troubleshooting"


def test_topic_tracking_transitions():
    """Verify dynamic topic shifting."""
    pinned = {"ticket_id": None}
    
    # 1. Greeting
    _, topic = extract_entities_and_topic("Hi, I need help.", pinned, "")
    assert topic == "general"

    # 2. Ticket triage
    _, topic = extract_entities_and_topic("My ticket is IT-9921.", pinned, topic)
    assert topic == "ticket_triage"

    # 3. WiFi issue
    _, topic = extract_entities_and_topic(
        "Actually, before we do that, my WiFi in the library just dropped. I am using a Mac. It says 'connected without internet'.",
        pinned, topic
    )
    assert "wifi" in topic

    # 4. WiFi troubleshooting follow up
    _, topic = extract_entities_and_topic("Can you give me the Mac troubleshooting steps?", pinned, topic)
    assert "wifi" in topic

    # 5. Return to original ticket
    _, topic = extract_entities_and_topic(
        "Okay, I fixed the WiFi. Let's go back to my original ticket. Can you confirm the status of the ticket I mentioned earlier?",
        {"ticket_id": "IT-9921"}, topic
    )
    assert topic == "ticket_triage"


def test_token_budget_eviction():
    """Verify FIFO eviction of oldest messages when budget exceeded."""
    # Create 3 messages each around 10 tokens
    msg1 = Message(role="user", content="First message that has a few tokens in it.")
    msg2 = Message(role="assistant", content="Second message responding to the first one.")
    msg3 = Message(role="user", content="Third message continuing the conversation.")

    t1 = count_tokens(msg1.content)
    t2 = count_tokens(msg2.content)
    t3 = count_tokens(msg3.content)
    total = t1 + t2 + t3

    # Budget that allows only msg2 + msg3
    budget = t2 + t3 + 1
    pruned = apply_token_budget([msg1, msg2, msg3], budget)
    assert len(pruned) == 2
    assert pruned[0].content == msg2.content
    assert pruned[1].content == msg3.content

    # Budget that allows only msg3
    budget_tight = t3 + 1
    pruned_tight = apply_token_budget([msg1, msg2, msg3], budget_tight)
    assert len(pruned_tight) == 1
    assert pruned_tight[0].content == msg3.content


def test_context_manager_persistence_and_rollback():
    """Verify context persistence to disk and snapshot rollback."""
    temp_dir = tempfile.mkdtemp()
    try:
        cm = ContextManager(logs_dir=temp_dir, token_budget_limit=100)
        session_id = "test_sess_rollback"

        # 1. Initialize session and save
        ctx = cm.load_session(session_id)
        ctx.pinned["ticket_id"] = "IT-1111"
        ctx.recent.append(Message(role="user", content="Initial message"))
        cm.save_session(ctx)

        # File should exist on disk
        log_file = cm.get_log_filepath(session_id)
        assert os.path.exists(log_file)

        # 2. Take snapshot
        snapshot = cm.snapshot(session_id)

        # 3. Mutate session
        ctx.recent.append(Message(role="user", content="Corrupted message on failure"))
        ctx.pinned["ticket_id"] = "IT-CORRUPTED"
        cm.save_session(ctx)

        # 4. Trigger rollback
        cm.rollback(session_id, snapshot)
        restored = cm.load_session(session_id)
        assert restored.pinned["ticket_id"] == "IT-1111"
        assert len(restored.recent) == 1
        assert restored.recent[0].content == "Initial message"

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

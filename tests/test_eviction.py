"""Test strict token budget eviction according to Core Requirement 4."""

import os
import json
import pytest
from fastapi.testclient import TestClient
from src.api import app, context_manager
from src.context_engine import count_tokens

client = TestClient(app)


def test_strict_token_budget_eviction_req4():
    """
    Core Requirement 4 Verification:
    - Set TOKEN_BUDGET_LIMIT=50 in the application environment (or via config).
    - Send a ~40-token message (Message A).
    - Send a second ~40-token message (Message B).
    - Read ./logs/context_{session_id}.json.
    - Assert that total_recent_tokens is <= 50.
    - Assert that Message A is no longer present in the recent array, but Message B is.
    """
    session_id = "test_eviction_req4"
    budget_limit = 50

    # Configure session token budget to 50
    client.post("/v1/config", json={"session_id": session_id, "token_budget_limit": budget_limit})

    # Construct Message A with ~35-40 tokens
    message_a_text = (
        "Message A: I am having a severe technical difficulty trying to authenticate "
        "to the campus WiFi network from the central library basement computer lab."
    )
    tokens_a = count_tokens(message_a_text)
    assert 20 <= tokens_a <= 45, f"Message A tokens: {tokens_a}"

    # Send Message A
    resp_a = client.post("/v1/chat", json={"session_id": session_id, "message": message_a_text})
    assert resp_a.status_code == 200

    # Construct Message B with ~35-40 tokens
    message_b_text = (
        "Message B: Now I am testing the secondary issue where my network adapter "
        "reports an invalid IP configuration on my university laptop inside the building."
    )
    tokens_b = count_tokens(message_b_text)
    assert 20 <= tokens_b <= 45, f"Message B tokens: {tokens_b}"

    # Send Message B
    resp_b = client.post("/v1/chat", json={"session_id": session_id, "message": message_b_text})
    assert resp_b.status_code == 200

    # Read context log file from disk
    log_file = context_manager.get_log_filepath(session_id)
    assert os.path.exists(log_file), f"Log file {log_file} does not exist"

    with open(log_file, "r", encoding="utf-8") as f:
        saved_context = json.load(f)

    # Assert total_recent_tokens is <= 50
    total_tokens = saved_context["total_recent_tokens"]
    assert total_tokens <= budget_limit, f"total_recent_tokens {total_tokens} exceeded budget {budget_limit}"

    recent_contents = [m["content"] for m in saved_context["recent"]]
    
    # Assert Message A is NO LONGER present in the recent array
    assert message_a_text not in recent_contents, "Message A should have been evicted!"

    # Assert Message B IS present in the recent array
    assert message_b_text in recent_contents, "Message B must be present in recent array!"

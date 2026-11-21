"""Test graceful error handling and context rollback according to Core Requirement 10."""

import os
import json
import pytest
from fastapi.testclient import TestClient
from src.api import app, context_manager
from src.llm_client import LLMClient


def test_upstream_llm_failure_rolls_back_context(monkeypatch):
    """
    Core Requirement 10 Verification:
    - Provide an invalid API key / simulate upstream failure.
    - Send a POST /v1/chat request for a new session error_test_1.
    - Verify the API returns a 500 Internal Server Error.
    - Request GET /v1/context/error_test_1 or check the logs.
    - Assert that the recent array is empty or the user's failed message was rolled back.
    """
    client = TestClient(app)
    session_id = "error_test_1"

    # Simulate an upstream LLM failure (e.g. invalid API key or network exception)
    def failing_generate(*args, **kwargs):
        raise RuntimeError("OpenAI API authentication failed: invalid API key")

    # Monkeypatch the global llm_client's generate method
    from src import api
    monkeypatch.setattr(api.llm_client, "generate", failing_generate)

    # Send POST /v1/chat
    response = client.post(
        "/v1/chat",
        json={"session_id": session_id, "message": "This message must be rolled back on failure."},
    )

    # 1. Verify status is 500 Internal Server Error
    assert response.status_code == 500, f"Expected status 500, got {response.status_code}"

    # 2. Check GET /v1/context/{session_id} or disk logs
    # Either returns 404 (session discarded because it was new) or recent array is empty
    ctx_resp = client.get(f"/v1/context/{session_id}")
    if ctx_resp.status_code == 200:
        data = ctx_resp.json()
        assert len(data.get("recent", [])) == 0, "Failed message must not be in recent array!"
    else:
        assert ctx_resp.status_code == 404, "Session should not exist after rollback"

    log_path = context_manager.get_log_filepath(session_id)
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as f:
            dumped = json.load(f)
            assert len(dumped.get("recent", [])) == 0


def test_existing_session_rollback_preserves_prior_state(monkeypatch):
    """Verify that when an existing session encounters an LLM error on turn 2, turn 1 is preserved."""
    client = TestClient(app)
    session_id = "error_test_existing_turn"

    # Turn 1 succeeds
    r1 = client.post(
        "/v1/chat",
        json={"session_id": session_id, "message": "Turn 1: My ticket is IT-7721."},
    )
    assert r1.status_code == 200

    # Verify Turn 1 is saved
    ctx1 = client.get(f"/v1/context/{session_id}").json()
    assert ctx1["pinned"]["ticket_id"] == "IT-7721"
    initial_recent_len = len(ctx1["recent"])

    # Now make Turn 2 fail
    from src import api
    monkeypatch.setattr(api.llm_client, "generate", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("API timeout")))

    r2 = client.post(
        "/v1/chat",
        json={"session_id": session_id, "message": "Turn 2: This should be rolled back."},
    )
    assert r2.status_code == 500

    # Verify state rolled back to exact snapshot from after Turn 1
    ctx2 = client.get(f"/v1/context/{session_id}").json()
    assert ctx2["pinned"]["ticket_id"] == "IT-7721"
    assert len(ctx2["recent"]) == initial_recent_len
    recent_texts = [m["content"] for m in ctx2["recent"]]
    assert "Turn 2: This should be rolled back." not in recent_texts

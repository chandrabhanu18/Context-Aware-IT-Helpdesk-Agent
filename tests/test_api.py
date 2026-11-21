"""API integration tests for all endpoints: health, chat, context retrieval, and validation."""

import os
import pytest
from fastapi.testclient import TestClient
from src.api import app, context_manager

client = TestClient(app)


def test_health_endpoint():
    """Verify GET /health returns 200 OK with {'status': 'ok'}."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_endpoint_valid_request():
    """Verify POST /v1/chat processes request, returns reply, and updates active_topic."""
    session_id = "test_chat_valid_001"
    response = client.post(
        "/v1/chat",
        json={"session_id": session_id, "message": "Hi, I need help with my campus account."},
    )
    assert response.status_code == 200
    data = response.json()
    assert "response" in data
    assert "active_topic" in data
    assert data["active_topic"] == "general"


def test_chat_validation_errors():
    """Verify 422 returned for missing or blank session_id or message."""
    # Empty session_id
    r1 = client.post("/v1/chat", json={"session_id": "", "message": "hello"})
    assert r1.status_code == 422

    # Missing message
    r2 = client.post("/v1/chat", json={"session_id": "sess_1"})
    assert r2.status_code == 422


def test_context_retrieval_and_404():
    """Verify GET /v1/context/{session_id} returns 200 for existing and 404 for non-existent."""
    # Non-existent session
    r404 = client.get("/v1/context/non_existent_123")
    assert r404.status_code == 404
    assert r404.json()["detail"] == "Session not found"

    # Create session via chat
    session_id = "session_test_456"
    chat_resp = client.post(
        "/v1/chat",
        json={"session_id": session_id, "message": "Hello, I am calling about my ticket IT-4921."},
    )
    assert chat_resp.status_code == 200

    # Retrieve context
    r200 = client.get(f"/v1/context/{session_id}")
    assert r200.status_code == 200
    ctx = r200.json()
    assert ctx["session_id"] == session_id
    assert ctx["pinned"]["ticket_id"] == "IT-4921"
    assert "recent" in ctx
    assert isinstance(ctx["recent"], list)
    assert "total_recent_tokens" in ctx
    assert isinstance(ctx["total_recent_tokens"], int)

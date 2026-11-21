"""Validate JSON Schema of context persistence file according to Core Requirement 2."""

import json
import os
import jsonschema
import pytest
from fastapi.testclient import TestClient
from src.api import app, context_manager

client = TestClient(app)

# JSON Schema strictly defining Requirement 2
CONTEXT_JSON_SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "properties": {
        "session_id": {"type": "string"},
        "active_topic": {"type": "string"},
        "pinned": {
            "type": "object",
            "properties": {
                "ticket_id": {"type": ["string", "null"]}
            },
            "required": ["ticket_id"]
        },
        "recent": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "role": {"type": "string", "enum": ["user", "assistant"]},
                    "content": {"type": "string"},
                    "tokens": {"type": "integer"}
                },
                "required": ["role", "content"]
            }
        },
        "total_recent_tokens": {"type": "integer"}
    },
    "required": [
        "session_id",
        "active_topic",
        "pinned",
        "recent",
        "total_recent_tokens"
    ]
}


def test_context_file_strict_json_schema():
    """
    Core Requirement 2 Verification:
    - Send a POST request to /v1/chat with session_id = "test_session_123".
    - Wait for the 200 OK response.
    - Check the local file system for ./logs/context_test_session_123.json.
    - Parse the file and verify it strictly conforms to the required JSON schema.
    """
    session_id = "test_session_123"
    response = client.post(
        "/v1/chat",
        json={"session_id": session_id, "message": "Hi, I need help resetting my password."},
    )
    assert response.status_code == 200

    log_path = context_manager.get_log_filepath(session_id)
    assert os.path.exists(log_path), f"File {log_path} must exist"

    with open(log_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Validate strictly against JSON schema
    jsonschema.validate(instance=data, schema=CONTEXT_JSON_SCHEMA)

    # Verify field types and contents
    assert data["session_id"] == session_id
    assert isinstance(data["active_topic"], str)
    assert "ticket_id" in data["pinned"]
    assert isinstance(data["recent"], list)
    assert isinstance(data["total_recent_tokens"], int)

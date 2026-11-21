"""FastAPI Web Server for Context-Aware IT Helpdesk Agent.

Exposes:
- POST /v1/chat: Conversational endpoint with context management and token budgeting.
- GET /v1/context/{session_id}: Retrieves current context state conforming to req-2 schema.
- GET /health: Health check endpoint.
- POST /v1/config: Dynamic configuration endpoint for token budget limits.
"""

import os
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.context_engine import (
    ContextManager,
    Message,
    apply_token_budget,
    apply_token_budget_post_generation,
    extract_entities_and_topic,
)
from src.llm_client import LLMClient

# Initialize FastAPI application
app = FastAPI(
    title="Context-Aware IT Helpdesk Agent API",
    description="IT Helpdesk conversational agent with token-aware rolling windows and pinned memory.",
    version="1.0.0",
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global context manager and LLM client instances
context_manager = ContextManager()
llm_client = LLMClient()


# Request / Response Schemas
class ChatRequest(BaseModel):
    session_id: str = Field(..., description="Unique conversation session identifier")
    message: str = Field(..., description="User message text")


class ChatResponse(BaseModel):
    response: str = Field(..., description="Agent response message")
    active_topic: str = Field(..., description="Current inferred active topic")


class PinnedSchema(BaseModel):
    ticket_id: Optional[str] = None


class RecentMessageSchema(BaseModel):
    role: str
    content: str
    tokens: Optional[int] = None


class ContextResponse(BaseModel):
    session_id: str
    active_topic: str
    pinned: Dict[str, Optional[str]]
    recent: List[RecentMessageSchema]
    total_recent_tokens: int


class ConfigRequest(BaseModel):
    token_budget_limit: Optional[int] = None
    session_id: Optional[str] = None


@app.get("/health", status_code=status.HTTP_200_OK)
async def health_check() -> Dict[str, str]:
    """Healthcheck endpoint required by Docker orchestration."""
    return {"status": "ok"}


@app.post("/v1/chat", response_model=ChatResponse, status_code=status.HTTP_200_OK)
async def process_chat(req: ChatRequest) -> ChatResponse:
    """
    Main conversational endpoint:
    1. Loads session state.
    2. Takes a state snapshot for rollback protection.
    3. Extracts entities (ticket ID) into pinned memory and tracks active topic.
    4. Enforces token budget on recent messages.
    5. Builds prompt and calls upstream LLM.
    6. Appends reply and dumps context to disk.
    7. On error, rolls back state and returns 500.
    """
    if not req.session_id or not req.session_id.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="session_id cannot be empty"
        )
    if req.message is None or not req.message.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="message cannot be empty"
        )

    # 1. Take a snapshot of current session state for rollback protection
    snapshot = context_manager.snapshot(req.session_id)

    try:
        # 2. Retrieve or create session context
        ctx = context_manager.load_session(req.session_id)

        # 3. Extract entities (ticket ID) and infer active topic
        updated_pinned, new_topic = extract_entities_and_topic(
            req.message, ctx.pinned, ctx.active_topic
        )
        ctx.pinned = updated_pinned
        ctx.active_topic = new_topic

        # 4. Add user message to recent array
        user_msg = Message(role="user", content=req.message)
        ctx.recent.append(user_msg)

        # 5. Apply token budget limit before generation
        budget = context_manager.get_token_budget(req.session_id)
        ctx.recent = apply_token_budget(ctx.recent, budget)
        ctx.update_recent_tokens()

        # 6. Build prompt and prepare messages for LLM
        llm_messages = context_manager.prepare_llm_messages(ctx)

        # 7. Generate response from LLM (propagates error if it fails)
        agent_reply = llm_client.generate(llm_messages, pinned=ctx.pinned)

        # 8. Append assistant message to recent
        assistant_msg = Message(role="assistant", content=agent_reply)
        ctx.recent.append(assistant_msg)

        # 9. Apply token budget post generation to maintain strict <= budget
        ctx.recent = apply_token_budget_post_generation(ctx.recent, budget)
        ctx.update_recent_tokens()

        # 10. Persist context to disk (./logs/context_{session_id}.json)
        context_manager.save_session(ctx)

        return ChatResponse(
            response=agent_reply,
            active_topic=ctx.active_topic
        )

    except HTTPException:
        # Re-raise HTTP exceptions directly
        raise
    except Exception as exc:
        # Requirement 10: Rollback context state upon upstream LLM failure
        context_manager.rollback(req.session_id, snapshot)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal Server Error: {str(exc)}"
        )


@app.get("/v1/context/{session_id}", response_model=ContextResponse, status_code=status.HTTP_200_OK)
async def get_session_context(session_id: str) -> Dict[str, Any]:
    """
    Dedicated endpoint to retrieve current state of a session's context.
    Returns 404 if the session ID does not exist.
    """
    log_path = context_manager.get_log_filepath(session_id)
    if session_id not in context_manager._store and not os.path.exists(log_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found"
        )

    ctx = context_manager.load_session(session_id)
    return ctx.to_dict()


@app.post("/v1/config", status_code=status.HTTP_200_OK)
async def configure_agent(req: ConfigRequest) -> Dict[str, Any]:
    """Dynamically set token budget limit globally or per session."""
    if req.token_budget_limit is not None:
        context_manager.set_token_budget(req.session_id, req.token_budget_limit)
    return {
        "status": "ok",
        "session_id": req.session_id,
        "token_budget_limit": context_manager.get_token_budget(req.session_id or ""),
    }

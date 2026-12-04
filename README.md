# Context-Aware IT Helpdesk Agent with Token Budgets and Pinned Memory

A production-grade IT Helpdesk conversational AI agent implementing explicit context engineering: token-aware rolling windows using byte-pair encoding (`tiktoken`), pinned memory for critical facts (e.g., Ticket IDs), and dynamic topic tracking.

---

## Table of Contents
1. [Overview & Objective](#overview--objective)
2. [System Architecture](#system-architecture)
3. [Core Capabilities & Engineering Principles](#core-capabilities--engineering-principles)
4. [API Specification](#api-specification)
5. [Context Schema & Persistence](#context-schema--persistence)
6. [Token Budget & Eviction Policy](#token-budget--eviction-policy)
7. [5-Turn Evaluation Script](#5-turn-evaluation-script)
8. [Getting Started & Quickstart](#getting-started--quickstart)
9. [Running with Docker & Docker Compose](#running-with-docker--docker-compose)
10. [Running Automated Tests](#running-automated-tests)
11. [Configuration Reference](#configuration-reference)

---

## Overview & Objective

In customer support agents, naive context management (e.g., blindly appending conversational history until hitting context limits) leads to **context amnesia**. When a user states their ticket number (e.g., `IT-8812`), transitions into an extended WiFi troubleshooting session, and subsequently asks for their ticket status, traditional rolling buffers evict the ticket ID, resulting in broken customer interactions.

This system solves this challenge by engineering the context window explicitly:
- **Pinned Memory**: Isolates and permanently preserves critical key-value facts (such as Ticket IDs and client OS) outside the volatile message history.
- **Token-Aware Rolling Window**: Computes token counts via byte-pair encoding (`tiktoken` with `cl100k_base`), enforcing strict FIFO eviction on the dynamic `recent` message array when exceeding `TOKEN_BUDGET_LIMIT`.
- **Dynamic Topic Tracking**: Infers and tracks the user's active focus (`general`, `ticket_triage`, `wifi_troubleshooting`), adapting prompt directives accordingly.
- **Observability & Auditability**: Automatically serializes the exact session state to `./logs/context_{session_id}.json` after every turn.
- **Atomic Rollback**: Restores session state if an upstream LLM call encounters network or authentication failures.

---

## System Architecture

The following diagram illustrates the turn-by-turn processing pipeline:

```
                            +--------------------------+
                            |       Client Layer       |
                            | (Evaluation Script/User) |
                            +--------------------------+
                               | 1. POST /v1/chat   ^ 11. JSON Response
                               v                    |
+---------------------------------------------------------------------------------+
| Agent Service (FastAPI)                                                         |
|                                                                                 |
|                               +------------------+                              |
|                               |    API Router    |                              |
|                               +------------------+                              |
|                                 |              ^                                |
|             2. Load State /     |              | 10. Return Response            |
|             Rollback Snapshot   v              |                                |
|                        +------------------------------+                         |
|                        |   State & Context Manager    |                         |
|                        +------------------------------+                         |
|                          |            |             |                           |
|       3. Infer Topic &   |            |             | 9. Dump context_{id}.json |
|       Extract Entities   |            | 5. Prune    v                           |
|                          v            | 'recent' by +-------------------------+ |
|   +--------------------------+        | Token Limit | Local Storage           | |
|   | Topic & Entity Extractor |        v             | (./logs/context_*.json) | |
|   +--------------------------+   +----------------+ +-------------------------+ |
|        |                         | Token Budget   |                             |
|        +-- 4. Update 'pinned'    | Eviction (BPE) |                             |
|            & 'active_topic' ---> +----------------+                             |
|                                       |                                         |
|                                       v 6. Construct Final Prompt               |
|                                  +-----------------------+                      |
|                                  | System Prompt Builder |                      |
|                                  +-----------------------+                      |
|                                       |                                         |
|                                       v 7. Generate Reply                       |
|                                  +-----------------------+                      |
|                                  |  Generation LLM       |                      |
|                                  | (OpenAI / Anthropic / |                      |
|                                  |  Local Engine)        |                      |
|                                  +-----------------------+                      |
|                                       | 8. Return Message                       |
|                                       +-----------------------------------------+
+---------------------------------------------------------------------------------+
```

---

## Core Capabilities & Engineering Principles

1. **Deterministic BPE Token Counting**:
   - Exact BPE tokenization using `tiktoken` with `cl100k_base` encoding (matching OpenAI `gpt-4` and `gpt-3.5`).
   - Token calculations are evaluated per message and aggregated over `recent`.

2. **Strict FIFO Eviction with User Turn Protection**:
   - The eviction algorithm iteratively drops the oldest messages (FIFO: index 0) whenever the sum of tokens in `recent` exceeds `TOKEN_BUDGET_LIMIT`.
   - Post-generation checks ensure that the current turn's user message is preserved while enforcing `total_recent_tokens <= TOKEN_BUDGET_LIMIT`.

3. **Pinned Memory & Prompt Synthesis**:
   - Entities matching `IT-[0-9]{4}` are extracted and stored in `pinned.ticket_id`.
   - User OS types (`Mac`, `Windows`, etc.) are recognized.
   - Pinned facts are injected into the dynamic system prompt and do not count toward the `TOKEN_BUDGET_LIMIT` of the `recent` array.

4. **Resilience & Atomic Rollback**:
   - If upstream LLM generation fails (e.g., timeout, invalid API credentials), the session state rolls back to its pre-request snapshot, preventing corrupted, one-sided conversational logs.

---

## API Specification

### 1. `POST /v1/chat`
Process a conversational message.

- **Request Body**:
  ```json
  {
    "session_id": "string (required)",
    "message": "string (required)"
  }
  ```
- **Response (200 OK)**:
  ```json
  {
    "response": "string",
    "active_topic": "string"
  }
  ```
- **Error Codes**:
  - `422 Unprocessable Entity`: Missing or empty `session_id` or `message`.
  - `500 Internal Server Error`: Upstream LLM failure (triggers automatic context rollback).

### 2. `GET /v1/context/{session_id}`
Retrieve the exact serialized state of the session context.

- **Response (200 OK)**:
  ```json
  {
    "session_id": "string",
    "active_topic": "string",
    "pinned": {
      "ticket_id": "string or null"
    },
    "recent": [
      {
        "role": "user|assistant",
        "content": "string"
      }
    ],
    "total_recent_tokens": 73
  }
  ```
- **Response (404 Not Found)**:
  ```json
  {
    "detail": "Session not found"
  }
  ```

### 3. `GET /health`
Container orchestration health check.
- **Response (200 OK)**:
  ```json
  {"status": "ok"}
  ```

### 4. `POST /v1/config`
Dynamically set token limits (useful for evaluation scripts and tests).
- **Request Body**:
  ```json
  {
    "session_id": "optional string",
    "token_budget_limit": 120
  }
  ```

---

## Context Schema & Persistence

Every turn persists the active session context to `./logs/context_{session_id}.json`.

The file strictly conforms to the JSON Schema:
```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "type": "object",
  "properties": {
    "session_id": { "type": "string" },
    "active_topic": { "type": "string" },
    "pinned": {
      "type": "object",
      "properties": {
        "ticket_id": { "type": ["string", "null"] }
      },
      "required": ["ticket_id"]
    },
    "recent": {
      "type": "array",
      "items": {
        "type": "object",
        "properties": {
          "role": { "type": "string", "enum": ["user", "assistant"] },
          "content": { "type": "string" }
        },
        "required": ["role", "content"]
      }
    },
    "total_recent_tokens": { "type": "integer" }
  },
  "required": ["session_id", "active_topic", "pinned", "recent", "total_recent_tokens"]
}
```

---

## 5-Turn Evaluation Script

The repository includes a standalone evaluation script, `eval_5_turns.py`, located at the repository root.

### Evaluation Workflow:
1. **Configures a low token budget** (`120` tokens) to trigger eviction.
2. **Turn 1 (Greet)**: User sends `"Hi, I need help."` $\rightarrow$ Asserts `active_topic == "general"`.
3. **Turn 2 (Ticket Input)**: User sends `"My ticket is IT-8812."` $\rightarrow$ Asserts `pinned.ticket_id == "IT-8812"` and `active_topic == "ticket_triage"`.
4. **Turn 3 (Topic Shift)**: User sends `"Actually, before we do that, my WiFi in the library just dropped. I am using a Mac. It says 'connected without internet'."` $\rightarrow$ Asserts `active_topic` shifts to `"wifi_troubleshooting"`.
5. **Turn 4 (Troubleshooting)**: User asks `"Can you give me the Mac troubleshooting steps?"` $\rightarrow$ Bot provides detailed Mac resolution steps.
6. **Turn 5 (Return to Ticket)**: User asks `"Okay, I fixed the WiFi. Let's go back to my original ticket. Can you confirm the status of the ticket I mentioned earlier?"` $\rightarrow$ Asserts:
   - Final LLM response contains `"IT-8812"`.
   - `./logs/context_{session_id}.json` has `pinned.ticket_id == "IT-8812"`.
   - `total_recent_tokens <= 120`.
   - Turn 1 & Turn 2 messages were evicted from `recent`.

### Running the Evaluation:
```bash
python eval_5_turns.py
```
*Exits with code 0 on success, code 1 on failure.*

---

## Getting Started & Quickstart

### Prerequisites
- Python 3.10+ (tested on Python 3.11, 3.12, 3.13)
- Docker & Docker Compose (optional for containerized deployment)

### 1. Installation
```bash
# Clone repository
git clone <repo_url>
cd Nov21submission

# Install dependencies
pip install -r requirements.txt
```

### 2. Environment Configuration
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Default configuration uses the local generator (`LLM_PROVIDER=local`). To use OpenAI or Anthropic, set your API key in `.env`:
```ini
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
```

### 3. Run Application Server
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```
Visit `http://localhost:8000/health` to confirm server status.

---

## Running with Docker & Docker Compose

Start the containerized service:
```bash
docker-compose up -d --build
```

Verify service health:
```bash
curl http://localhost:8000/health
# Response: {"status": "ok"}
```

Context logs are persisted locally in `./logs/`.

Stop container:
```bash
docker-compose down
```

---

## Running Automated Tests

### Run Everything with One Command:
```bash
python test_all.py
```
This runs the full Pytest suite (unit, eviction, rollback, and schema tests) followed immediately by the standalone 5-turn evaluation script (`eval_5_turns.py`). It automatically spawns the API server if it is not already running and returns exit code 0 when all tests pass.

### Individual Test Commands:
Run the full pytest suite:
```bash
pytest tests/ -v
```

Run the standalone 5-turn evaluation:
```bash
python eval_5_turns.py
```

The test suite covers:
- `tests/test_context_engine.py`: Unit tests for token counting, topic transitions, and entity extraction.
- `tests/test_api.py`: Endpoint contract tests (`/health`, `/v1/chat`, `/v1/context/{session_id}`).
- `tests/test_eviction.py`: Core Requirement 4 test (verifying that after 2 messages exceeding 50 tokens, Message A is dropped while Message B is retained).
- `tests/test_rollback.py`: Core Requirement 10 test (simulates upstream failure and asserts context rollback).
- `tests/test_schema.py`: Validates `./logs/context_{session_id}.json` strictly against the draft-07 JSON Schema.

---

## Configuration Reference

| Environment Variable | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `TOKEN_BUDGET_LIMIT` | `int` | `4000` | Maximum token budget allowed for the `recent` message array. |
| `LLM_PROVIDER` | `str` | `local` | LLM backend: `openai`, `anthropic`, or `local`. |
| `OPENAI_API_KEY` | `str` | `""` | API key for OpenAI completion calls. |
| `OPENAI_MODEL` | `str` | `gpt-4o-mini` | Target OpenAI model name. |
| `ANTHROPIC_API_KEY` | `str` | `""` | API key for Anthropic Claude calls. |
| `ANTHROPIC_MODEL` | `str` | `claude-3-haiku-20240307` | Target Anthropic model name. |
| `LOGS_DIR` | `str` | `./logs` | Directory for session context persistence files. |
| `HOST` | `str` | `0.0.0.0` | Host binding for FastAPI server. |
| `PORT` | `int` | `8000` | Port binding for FastAPI server. |

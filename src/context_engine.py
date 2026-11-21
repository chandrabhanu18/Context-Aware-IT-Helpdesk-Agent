"""Context Engine module.

Implements explicit context engineering for the IT Helpdesk Agent:
- Pinned memory extraction (ticket ID, etc.)
- Dynamic topic tracking
- Tiktoken BPE token counting (cl100k_base)
- Strict FIFO token budget eviction for the recent messages array
- Session state persistence to ./logs/context_{session_id}.json
- System prompt construction
"""

import copy
import json
import os
import re
from typing import Any, Dict, List, Literal, Optional
import tiktoken
from pydantic import BaseModel, Field

# Constants & Defaults
DEFAULT_TOKEN_BUDGET_LIMIT = int(os.getenv("TOKEN_BUDGET_LIMIT", "4000"))
LOGS_DIR = os.getenv("LOGS_DIR", os.path.join(os.getcwd(), "logs"))

# Tokenizer initialization (cl100k_base for OpenAI gpt-4 / gpt-3.5)
try:
    _tokenizer = tiktoken.get_encoding("cl100k_base")
except Exception:
    # Fallback to cl100k_base
    _tokenizer = tiktoken.encoding_for_model("gpt-4o-mini")


def count_tokens(text: str) -> int:
    """Calculate exact token count using tiktoken cl100k_base encoding."""
    if not text:
        return 0
    return len(_tokenizer.encode(text))


class Message(BaseModel):
    """Message object representing a conversational turn."""
    role: Literal["user", "assistant", "system"]
    content: str
    tokens: Optional[int] = None

    def model_post_init(self, __context: Any) -> None:
        if self.tokens is None:
            self.tokens = count_tokens(self.content)

    def token_count(self) -> int:
        if self.tokens is None:
            self.tokens = count_tokens(self.content)
        return self.tokens


class PinnedMemory(BaseModel):
    """Pinned memory storing critical user facts that bypass token eviction."""
    ticket_id: Optional[str] = None
    user_os: Optional[str] = None


class AgentContext(BaseModel):
    """Structured context state object conforming to the required schema."""
    session_id: str
    active_topic: str = "general"
    pinned: Dict[str, Optional[str]] = Field(default_factory=lambda: {"ticket_id": None})
    recent: List[Message] = Field(default_factory=list)
    total_recent_tokens: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize context to the exact required JSON schema."""
        # Ensure ticket_id key is always present in pinned dictionary
        pinned_dict: Dict[str, Optional[str]] = {"ticket_id": self.pinned.get("ticket_id", None)}
        for k, v in self.pinned.items():
            if k != "ticket_id" and v is not None:
                pinned_dict[k] = v

        return {
            "session_id": self.session_id,
            "active_topic": self.active_topic,
            "pinned": pinned_dict,
            "recent": [
                {
                    "role": msg.role,
                    "content": msg.content,
                    "tokens": msg.token_count(),
                }
                for msg in self.recent
                if msg.role in ("user", "assistant")
            ],
            "total_recent_tokens": self.total_recent_tokens,
        }

    def update_recent_tokens(self) -> int:
        """Recalculate and update the total tokens of recent messages."""
        self.total_recent_tokens = sum(count_tokens(m.content) for m in self.recent)
        return self.total_recent_tokens


def extract_entities_and_topic(message: str, current_pinned: Dict[str, Optional[str]], current_topic: str) -> tuple[Dict[str, Optional[str]], str]:
    """
    Extracts entities (e.g., ticket ID matching IT-XXXX) and infers the active topic.
    Returns: (updated_pinned_dict, new_active_topic)
    """
    updated_pinned = dict(current_pinned)
    if "ticket_id" not in updated_pinned:
        updated_pinned["ticket_id"] = None

    # 1. Entity Extraction: Ticket ID matching IT-XXXX where X is a digit
    ticket_match = re.search(r"\bIT-\d{4}\b", message, re.IGNORECASE)
    if ticket_match:
        updated_pinned["ticket_id"] = ticket_match.group(0).upper()

    # User OS extraction (Mac, Windows, Linux, iOS, Android)
    os_match = re.search(r"\b(Mac|MacBook|macOS|Windows|Linux|Ubuntu|iOS|Android)\b", message, re.IGNORECASE)
    if os_match:
        updated_pinned["user_os"] = os_match.group(0)

    # 2. Topic Inference
    msg_lower = message.lower()
    
    # Topic shifting signals
    # WiFi / Network indicators
    wifi_keywords = [
        "wifi", "wi-fi", "network", "internet", "connected without internet",
        "eduroam", "campus network", "connection dropped", "reconnect to wifi",
        "mac troubleshooting steps", "troubleshooting steps", "dns", "dhcp"
    ]
    # Ticket triage / inquiry indicators
    ticket_keywords = [
        "ticket", "it-", "status of the ticket", "original ticket", "ticket inquiry",
        "ticket status", "ticket number", "my ticket"
    ]
    # General / Greeting indicators
    greeting_keywords = [
        "hi", "hello", "hey", "good morning", "good afternoon", "need help", "assist"
    ]

    new_topic = current_topic

    # Check for explicit return to ticket
    if any(k in msg_lower for k in ["back to my original ticket", "back to my ticket", "status of the ticket", "ticket status", "original ticket"]):
        new_topic = "ticket_triage"
    elif ticket_match or ("ticket" in msg_lower and not any(w in msg_lower for w in ["wifi", "wi-fi"])):
        new_topic = "ticket_triage"
    elif any(kw in msg_lower for kw in wifi_keywords):
        new_topic = "wifi_troubleshooting"
    elif any(kw in msg_lower for kw in greeting_keywords) and current_topic in ("general", ""):
        new_topic = "general"
    elif "wifi" in msg_lower or "network" in msg_lower or "internet" in msg_lower:
        new_topic = "wifi_troubleshooting"

    return updated_pinned, new_topic


def apply_token_budget(recent_messages: List[Message], max_tokens: int) -> List[Message]:
    """
    Evicts oldest messages (FIFO: index 0) until sum of tokens in recent_messages <= max_tokens.
    Returns: pruned list of Message objects.
    """
    pruned = list(recent_messages)

    def calc_tokens(msgs: List[Message]) -> int:
        return sum(count_tokens(m.content) for m in msgs)

    while pruned and calc_tokens(pruned) > max_tokens:
        pruned.pop(0)

    return pruned


def apply_token_budget_post_generation(recent_messages: List[Message], max_tokens: int) -> List[Message]:
    """
    Ensures total recent tokens <= max_tokens after assistant reply is appended.
    Applies FIFO eviction to older messages first, and adjusts assistant response if needed
    to preserve the latest user message while strictly satisfying max_tokens.
    """
    msgs = list(recent_messages)

    def calc_tokens(m_list: List[Message]) -> int:
        return sum(count_tokens(m.content) for m in m_list)

    # First evict older messages from the beginning (FIFO)
    while len(msgs) > 2 and calc_tokens(msgs) > max_tokens:
        msgs.pop(0)

    # If only 2 messages remain (current turn [user, assistant]) and still over budget
    if len(msgs) == 2 and calc_tokens(msgs) > max_tokens:
        user_tokens = count_tokens(msgs[0].content)
        if user_tokens <= max_tokens:
            # Drop assistant reply from recent so latest user message stays within budget
            msgs.pop(1)

    # If even a single message exceeds max_tokens, pop oldest
    while msgs and calc_tokens(msgs) > max_tokens:
        msgs.pop(0)

    return msgs


class ContextManager:
    """Manages session states, persistence, token limits, and prompt building."""

    def __init__(self, logs_dir: Optional[str] = None, token_budget_limit: Optional[int] = None):
        self.logs_dir = logs_dir or LOGS_DIR
        self.default_token_budget = token_budget_limit or DEFAULT_TOKEN_BUDGET_LIMIT
        self._session_token_budgets: Dict[str, int] = {}
        self._store: Dict[str, AgentContext] = {}
        os.makedirs(self.logs_dir, exist_ok=True)

    def get_token_budget(self, session_id: str) -> int:
        """Get the token budget limit for a session, checking overrides or env."""
        if session_id in self._session_token_budgets:
            return self._session_token_budgets[session_id]
        # Check current env var in case it changed
        env_limit = os.getenv("TOKEN_BUDGET_LIMIT")
        if env_limit is not None:
            try:
                return int(env_limit)
            except ValueError:
                pass
        return self.default_token_budget

    def set_token_budget(self, session_id: Optional[str], limit: int) -> None:
        """Set token budget limit for a specific session or default."""
        if session_id:
            self._session_token_budgets[session_id] = limit
        else:
            self.default_token_budget = limit

    def get_log_filepath(self, session_id: str) -> str:
        """Return the context dump filepath for the session."""
        return os.path.join(self.logs_dir, f"context_{session_id}.json")

    def load_session(self, session_id: str) -> AgentContext:
        """Retrieve session from in-memory store or disk, or initialize new."""
        if session_id in self._store:
            return self._store[session_id]

        file_path = self.get_log_filepath(session_id)
        if os.path.exists(file_path):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    recent_msgs = [
                        Message(role=m["role"], content=m["content"])
                        for m in data.get("recent", [])
                    ]
                    pinned_data = data.get("pinned", {})
                    if "ticket_id" not in pinned_data:
                        pinned_data["ticket_id"] = None
                    ctx = AgentContext(
                        session_id=session_id,
                        active_topic=data.get("active_topic", "general"),
                        pinned=pinned_data,
                        recent=recent_msgs,
                        total_recent_tokens=data.get("total_recent_tokens", 0)
                    )
                    ctx.update_recent_tokens()
                    self._store[session_id] = ctx
                    return ctx
            except Exception:
                pass

        # Fresh context
        ctx = AgentContext(session_id=session_id)
        self._store[session_id] = ctx
        return ctx

    def save_session(self, context: AgentContext) -> None:
        """Persist session state in-memory and write context_{session_id}.json to disk."""
        context.update_recent_tokens()
        self._store[context.session_id] = context
        file_path = self.get_log_filepath(context.session_id)
        
        # Atomic write
        tmp_path = f"{file_path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(context.to_dict(), f, indent=2)
        os.replace(tmp_path, file_path)

    def snapshot(self, session_id: str) -> Optional[AgentContext]:
        """Create a deep copy snapshot of session for rollback protection."""
        if session_id in self._store:
            return copy.deepcopy(self._store[session_id])
        return None

    def rollback(self, session_id: str, snapshot: Optional[AgentContext]) -> None:
        """Restore session state to snapshot upon upstream failure."""
        if snapshot is not None:
            self._store[session_id] = copy.deepcopy(snapshot)
            self.save_session(self._store[session_id])
        else:
            # If session was newly created during this turn, remove it
            if session_id in self._store:
                del self._store[session_id]
            file_path = self.get_log_filepath(session_id)
            if os.path.exists(file_path):
                try:
                    os.remove(file_path)
                except OSError:
                    pass

    def build_system_prompt(self, context: AgentContext) -> str:
        """
        Constructs system prompt combining persona, active topic, and pinned facts.
        Pinned memory and system prompt do not count towards the recent token budget.
        """
        ticket_id = context.pinned.get("ticket_id")
        user_os = context.pinned.get("user_os")
        
        pinned_facts = []
        if ticket_id:
            pinned_facts.append(f"Ticket ID: {ticket_id}")
        if user_os:
            pinned_facts.append(f"User Operating System: {user_os}")
        
        pinned_text = "\n".join(f"- {fact}" for fact in pinned_facts) if pinned_facts else "None recorded yet."

        system_prompt = (
            "You are an IT helpdesk conversational agent for university students and faculty.\n"
            "Your job is to resolve IT issues (WiFi, account access, software, hardware) and assist with IT support tickets.\n"
            "Be professional, clear, and concise.\n\n"
            f"Active Topic: The user is currently discussing: {context.active_topic}\n\n"
            f"Known information about this user (Pinned Facts):\n{pinned_text}\n\n"
            "Important Instructions:\n"
            "1. When the user asks about their ticket or previous ticket status, always explicitly reference and confirm their pinned Ticket ID.\n"
            "2. If no ticket is pinned and they ask about a ticket, ask for their Ticket ID (format: IT-XXXX).\n"
            "3. Help resolve technical issues methodically with step-by-step guidance."
        )
        return system_prompt

    def prepare_llm_messages(self, context: AgentContext) -> List[Dict[str, str]]:
        """Assemble the system prompt and pruned recent messages for LLM completion."""
        system_content = self.build_system_prompt(context)
        messages = [{"role": "system", "content": system_content}]
        for m in context.recent:
            messages.append({"role": m.role, "content": m.content})
        return messages

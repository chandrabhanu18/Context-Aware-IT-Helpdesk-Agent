#!/usr/bin/env python3
"""5-Turn Evaluation Script for Context-Aware IT Helpdesk Agent.

Proves:
1. Pinned memory persists critical facts (Ticket ID: IT-8812) across topic switches.
2. Dynamic topic tracking successfully shifts between general, ticket_triage, and wifi_troubleshooting.
3. Token budget rolling window correctly evicts older turns (Turn 1 & Turn 2) while pinned facts survive.
4. Final agent response intelligently references the pinned Ticket ID.

Usage:
  python eval_5_turns.py
Exits 0 on success, 1 on failure.
"""

import json
import os
import subprocess
import sys
import time
import uuid
import requests

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
TOKEN_BUDGET_FOR_EVAL = 120  # Set low enough to force eviction of Turns 1 & 2 by Turn 5


def wait_for_server(url: str, timeout_sec: int = 15) -> bool:
    """Poll healthcheck endpoint until ready or timeout."""
    start_time = time.time()
    while time.time() - start_time < timeout_sec:
        try:
            r = requests.get(f"{url}/health", timeout=1.5)
            if r.status_code == 200 and r.json().get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def run_evaluation() -> bool:
    server_proc = None

    # Step 0: Ensure server is running; spawn if not
    print(f"[*] Checking connection to IT Helpdesk Agent at {API_URL}...")
    if not wait_for_server(API_URL, timeout_sec=2):
        print("[*] Server not responding, starting local uvicorn instance for eval...")
        env = os.environ.copy()
        env["TOKEN_BUDGET_LIMIT"] = str(TOKEN_BUDGET_FOR_EVAL)
        env["LLM_PROVIDER"] = env.get("LLM_PROVIDER", "local")
        server_proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "src.api:app", "--host", "127.0.0.1", "--port", "8000"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if not wait_for_server(API_URL, timeout_sec=15):
            print("[!] Failed to start or reach API server at http://127.0.0.1:8000")
            if server_proc:
                server_proc.terminate()
            return False
        print("[+] API server successfully started.")

    try:
        session_id = f"eval_session_{uuid.uuid4().hex[:8]}"
        print(f"\n========================================================")
        print(f" Starting 5-Turn Evaluation: Session ID = {session_id}")
        print(f" Target Token Budget Limit: {TOKEN_BUDGET_FOR_EVAL} tokens")
        print(f"========================================================\n")

        # Explicitly configure token budget for this session via API
        try:
            requests.post(
                f"{API_URL}/v1/config",
                json={"session_id": session_id, "token_budget_limit": TOKEN_BUDGET_FOR_EVAL},
                timeout=5
            )
        except Exception as e:
            print(f"[!] Warning: Config endpoint call failed: {e}")

        # ------------------------------------------------------------------
        # TURN 1: Greet
        # ------------------------------------------------------------------
        turn1_msg = "Hi, I need help."
        print(f"[Turn 1] User: \"{turn1_msg}\"")
        resp1 = requests.post(
            f"{API_URL}/v1/chat",
            json={"session_id": session_id, "message": turn1_msg},
            timeout=10,
        )
        assert resp1.status_code == 200, f"Turn 1 failed with status {resp1.status_code}: {resp1.text}"
        data1 = resp1.json()
        print(f"[Turn 1] Agent: \"{data1.get('response')}\"")
        print(f"[Turn 1] Active Topic: \"{data1.get('active_topic')}\"")
        assert data1.get("active_topic") == "general", f"Expected topic 'general', got '{data1.get('active_topic')}'"
        print("[+] Turn 1 assertions PASSED.\n")

        # ------------------------------------------------------------------
        # TURN 2: Provide Ticket ID
        # ------------------------------------------------------------------
        ticket_id = "IT-8812"
        turn2_msg = f"My ticket is {ticket_id}."
        print(f"[Turn 2] User: \"{turn2_msg}\"")
        resp2 = requests.post(
            f"{API_URL}/v1/chat",
            json={"session_id": session_id, "message": turn2_msg},
            timeout=10,
        )
        assert resp2.status_code == 200, f"Turn 2 failed with status {resp2.status_code}: {resp2.text}"
        data2 = resp2.json()
        print(f"[Turn 2] Agent: \"{data2.get('response')}\"")
        print(f"[Turn 2] Active Topic: \"{data2.get('active_topic')}\"")
        assert data2.get("active_topic") == "ticket_triage", f"Expected topic 'ticket_triage', got '{data2.get('active_topic')}'"

        # Check context snapshot after Turn 2
        ctx_resp2 = requests.get(f"{API_URL}/v1/context/{session_id}", timeout=5)
        assert ctx_resp2.status_code == 200
        ctx2 = ctx_resp2.json()
        assert ctx2["pinned"].get("ticket_id") == ticket_id, f"Expected pinned.ticket_id == '{ticket_id}', got '{ctx2['pinned'].get('ticket_id')}'"
        print(f"[+] Turn 2 assertions PASSED (ticket {ticket_id} pinned).\n")

        # ------------------------------------------------------------------
        # TURN 3: Topic switch to WiFi
        # ------------------------------------------------------------------
        turn3_msg = (
            "Actually, before we do that, my WiFi in the library just dropped. "
            "I am using a Mac. It says 'connected without internet'."
        )
        print(f"[Turn 3] User: \"{turn3_msg}\"")
        resp3 = requests.post(
            f"{API_URL}/v1/chat",
            json={"session_id": session_id, "message": turn3_msg},
            timeout=10,
        )
        assert resp3.status_code == 200, f"Turn 3 failed with status {resp3.status_code}: {resp3.text}"
        data3 = resp3.json()
        print(f"[Turn 3] Agent: \"{data3.get('response')}\"")
        print(f"[Turn 3] Active Topic: \"{data3.get('active_topic')}\"")
        assert "wifi" in data3.get("active_topic").lower() or "network" in data3.get("active_topic").lower(), (
            f"Expected topic matching 'wifi', got '{data3.get('active_topic')}'"
        )
        print("[+] Turn 3 assertions PASSED (topic shifted to WiFi).\n")

        # ------------------------------------------------------------------
        # TURN 4: Follow-up on WiFi troubleshooting
        # ------------------------------------------------------------------
        turn4_msg = "Can you give me the Mac troubleshooting steps?"
        print(f"[Turn 4] User: \"{turn4_msg}\"")
        resp4 = requests.post(
            f"{API_URL}/v1/chat",
            json={"session_id": session_id, "message": turn4_msg},
            timeout=10,
        )
        assert resp4.status_code == 200, f"Turn 4 failed with status {resp4.status_code}: {resp4.text}"
        data4 = resp4.json()
        print(f"[Turn 4] Agent: \"{data4.get('response')}\"")
        print(f"[Turn 4] Active Topic: \"{data4.get('active_topic')}\"")
        print("[+] Turn 4 assertions PASSED.\n")

        # ------------------------------------------------------------------
        # TURN 5: Return to original ticket
        # ------------------------------------------------------------------
        turn5_msg = (
            "Okay, I fixed the WiFi. Let's go back to my original ticket. "
            "Can you confirm the status of the ticket I mentioned earlier?"
        )
        print(f"[Turn 5] User: \"{turn5_msg}\"")
        resp5 = requests.post(
            f"{API_URL}/v1/chat",
            json={"session_id": session_id, "message": turn5_msg},
            timeout=10,
        )
        assert resp5.status_code == 200, f"Turn 5 failed with status {resp5.status_code}: {resp5.text}"
        data5 = resp5.json()
        print(f"[Turn 5] Agent: \"{data5.get('response')}\"")
        print(f"[Turn 5] Active Topic: \"{data5.get('active_topic')}\"")

        # Assertion: Agent response text MUST contain "IT-8812"
        assert ticket_id in data5.get("response"), (
            f"Expected agent response to contain '{ticket_id}', but got: {data5.get('response')}"
        )
        print(f"[+] Turn 5 Response successfully referenced pinned ticket '{ticket_id}'!")

        # ------------------------------------------------------------------
        # FINAL LOG & CONTEXT VERIFICATION
        # ------------------------------------------------------------------
        log_file = os.path.join(os.getcwd(), "logs", f"context_{session_id}.json")
        print(f"\n[*] Inspecting context dump on disk: {log_file}")
        assert os.path.exists(log_file), f"Context file {log_file} does not exist!"

        with open(log_file, "r", encoding="utf-8") as f:
            final_context = json.load(f)

        print("[*] Final Context Dump:")
        print(json.dumps(final_context, indent=2))

        # 1. Assert pinned.ticket_id == IT-8812
        assert final_context.get("pinned", {}).get("ticket_id") == ticket_id, (
            f"Expected pinned.ticket_id == '{ticket_id}', got: {final_context.get('pinned', {}).get('ticket_id')}"
        )
        print(f"[+] Assertion 1 PASSED: pinned.ticket_id == '{ticket_id}'")

        # 2. Assert total_recent_tokens <= TOKEN_BUDGET_FOR_EVAL
        total_tokens = final_context.get("total_recent_tokens", 0)
        assert total_tokens <= TOKEN_BUDGET_FOR_EVAL, (
            f"Expected total_recent_tokens <= {TOKEN_BUDGET_FOR_EVAL}, got {total_tokens}"
        )
        print(f"[+] Assertion 2 PASSED: total_recent_tokens ({total_tokens}) <= budget ({TOKEN_BUDGET_FOR_EVAL})")

        # 3. Assert eviction: Turn 1 and Turn 2 messages are no longer in recent array
        recent_contents = [m.get("content", "") for m in final_context.get("recent", [])]
        assert turn1_msg not in recent_contents, "Turn 1 message should have been evicted from recent history!"
        assert turn2_msg not in recent_contents, "Turn 2 message should have been evicted from recent history!"
        print("[+] Assertion 3 PASSED: Turn 1 and Turn 2 were successfully evicted from recent array!")

        print("\n========================================================")
        print(" ALL 5 TURNS & CONTEXT CONSTRAINTS VERIFIED SUCCESSFULLY!")
        print("========================================================\n")
        return True

    except AssertionError as ae:
        print(f"\n[!] EVALUATION ASSERTION FAILED: {ae}")
        return False
    except Exception as exc:
        print(f"\n[!] UNEXPECTED EVALUATION ERROR: {exc}")
        return False
    finally:
        if server_proc:
            print("[*] Stopping local uvicorn instance...")
            server_proc.terminate()
            server_proc.wait()


if __name__ == "__main__":
    success = run_evaluation()
    sys.exit(0 if success else 1)

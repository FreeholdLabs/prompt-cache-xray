"""Unit and live proxy smoke tests for prompt-cache-xray (xray.py)."""

from __future__ import annotations

import http.server
import json
import os
import sys
import threading
import unittest
import urllib.request

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import xray


class _UpstreamMockHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_args) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or "0")
        body = json.loads(self.rfile.read(length).decode("utf-8"))

        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunks = [
                'data: {"choices":[{"delta":{"content":"OK"}}]}\n\n',
                'data: {"choices":[],"usage":{"prompt_tokens":1024,"completion_tokens":4,"prompt_tokens_details":{"cached_tokens":960}}}\n\n',
                "data: [DONE]\n\n",
            ]
            for c in chunks:
                self.wfile.write(c.encode("utf-8"))
                self.wfile.flush()
            return

        if self.path.startswith("/v1/messages"):
            resp = {
                "id": "msg_1",
                "type": "message",
                "content": [{"type": "text", "text": "Anthropic OK"}],
                "usage": {
                    "input_tokens": 200,
                    "cache_read_input_tokens": 800,
                    "cache_creation_input_tokens": 24,
                    "output_tokens": 6,
                },
            }
        else:
            resp = {
                "id": "chatcmpl_1",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "OpenAI/Gemini OK"}}],
                "usage": {
                    "prompt_tokens": 1200,
                    "completion_tokens": 8,
                    "prompt_tokens_details": {"cached_tokens": 64},
                },
            }

        raw = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class TestPromptCacheXRay(unittest.TestCase):
    def test_block_ruler_simulation_and_redacted_svg(self) -> None:
        secret_text = "ULTRA_SENSITIVE_PATIENT_NOTE_DO_NOT_LEAK_99481"
        turn1 = {
            "model": "DeepSeek-V4.1-Flash-1214",
            "messages": [
                {"role": "system", "content": "Sovereign assistant.\n<memory_context>v1</memory_context>"},
                {"role": "user", "content": secret_text + (" padding " * 200)},
            ],
        }
        turn2 = {
            "model": "DeepSeek-V4.1-Flash-1214",
            "messages": [
                {"role": "system", "content": "Sovereign assistant.\n<memory_context>v2_mutated</memory_context>"},
                {"role": "user", "content": secret_text + (" padding " * 200)},
                {"role": "user", "content": "Follow-up question"},
            ],
        }

        diff16 = xray.compute_prefix_diff(turn1, turn2, block_size=16, prev_prompt_tokens=2048, curr_prompt_tokens=2100)
        diff64 = xray.compute_prefix_diff(turn1, turn2, block_size=64, prev_prompt_tokens=2048, curr_prompt_tokens=2100)

        self.assertFalse(diff16["is_append_only"])
        self.assertEqual(diff16["cause"], "system_memory_injection")
        self.assertTrue(diff16["divergent_json_path"].startswith("messages[0].content@byte:"))
        self.assertGreater(diff16["invalidated_kv_tokens"], 1900)
        self.assertGreaterEqual(diff64["invalidated_kv_tokens"], diff16["invalidated_kv_tokens"])

        # Simulate Prefix Fix recovers full append-only prefix match
        n1 = xray.normalize_payload_for_simulation(turn1)
        n2 = xray.normalize_payload_for_simulation(turn2)
        sim_diff = xray.compute_prefix_diff(n1, n2, block_size=16, prev_prompt_tokens=2048, curr_prompt_tokens=2100)
        self.assertTrue(sim_diff["is_append_only"])
        self.assertEqual(sim_diff["invalidated_kv_tokens"], 0)

        # Redacted SVG must contain geometry & path, and NEVER contain raw prompt text
        svg = xray.render_redacted_diff_svg(diff16)
        self.assertIn("<svg", svg)
        self.assertIn("messages[0].content@byte:", svg)
        self.assertNotIn(secret_text, svg)
        self.assertNotIn("ULTRA_SENSITIVE", svg)

    def test_live_proxy_openai_anthropic_gemini_sse_and_ui(self) -> None:
        upstream = xray.ThreadedHTTPServer(("127.0.0.1", 0), _UpstreamMockHandler)
        up_port = upstream.server_address[1]
        threading.Thread(target=upstream.serve_forever, daemon=True).start()

        store = xray.XRayStore(prefill_tps=2800.0)
        proxy = xray.ThreadedHTTPServer(("127.0.0.1", 0), xray.make_proxy_handler(f"http://127.0.0.1:{up_port}", store))
        px_port = proxy.server_address[1]
        threading.Thread(target=proxy.serve_forever, daemon=True).start()

        ui = xray.ThreadedHTTPServer(("127.0.0.1", 0), xray.make_ui_handler(store))
        ui_port = ui.server_address[1]
        threading.Thread(target=ui.serve_forever, daemon=True).start()

        try:
            # Turn 1: Gemini /v1beta/openai/chat/completions
            req1 = urllib.request.Request(
                f"http://127.0.0.1:{px_port}/v1beta/openai/chat/completions",
                data=json.dumps({
                    "model": "gemini-openai-compat",
                    "messages": [{"role": "system", "content": "Time: 2026-12-22T10:00:01Z"}, {"role": "user", "content": "Hello " * 120}],
                }).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": "Bearer sk-top-secret-token-999"},
            )
            with urllib.request.urlopen(req1, timeout=10) as r1:
                self.assertEqual(r1.status, 200)

            # Turn 2: SSE streaming OpenAI /v1/chat/completions with timestamp mutation
            req2 = urllib.request.Request(
                f"http://127.0.0.1:{px_port}/v1/chat/completions",
                data=json.dumps({
                    "model": "gemini-openai-compat",
                    "stream": True,
                    "messages": [
                        {"role": "system", "content": "Time: 2026-12-22T10:00:09Z"},
                        {"role": "user", "content": "Hello " * 120},
                        {"role": "user", "content": "Turn 2"},
                    ],
                }).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": "Bearer sk-top-secret-token-999"},
            )
            with urllib.request.urlopen(req2, timeout=10) as r2:
                sse_text = r2.read().decode("utf-8")
                self.assertIn("[DONE]", sse_text)

            # Turn 3: Anthropic /v1/messages with cache_read_input_tokens
            req3 = urllib.request.Request(
                f"http://127.0.0.1:{px_port}/v1/messages",
                data=json.dumps({
                    "model": "claude-compat",
                    "system": "Static system prompt",
                    "messages": [{"role": "user", "content": "Check cache_read_input_tokens"}],
                }).encode("utf-8"),
                headers={"Content-Type": "application/json", "x-api-key": "sk-ant-secret-key-888"},
            )
            with urllib.request.urlopen(req3, timeout=10) as r3:
                self.assertEqual(r3.status, 200)

            # Verify UI endpoints & zero key leakage
            with urllib.request.urlopen(f"http://127.0.0.1:{ui_port}/", timeout=10) as r_ui:
                ui_html = r_ui.read().decode("utf-8")
                self.assertIn("Paged-Attention Block Ruler", ui_html)

            with urllib.request.urlopen(f"http://127.0.0.1:{ui_port}/api/turns", timeout=10) as r_turns:
                turns_raw = r_turns.read().decode("utf-8")
                self.assertNotIn("sk-top-secret-token-999", turns_raw)
                self.assertNotIn("sk-ant-secret-key-888", turns_raw)
                turns_data = json.loads(turns_raw)["turns"]
                self.assertEqual(len(turns_data), 3)
                self.assertEqual(turns_data[1]["cached_tokens"], 960)
                self.assertEqual(turns_data[1]["diff_16"]["cause"], "volatile_timestamp")
                self.assertTrue(turns_data[1]["sim_16"]["is_append_only"])
                self.assertEqual(turns_data[2]["cached_tokens"], 800)

            with urllib.request.urlopen(f"http://127.0.0.1:{ui_port}/api/export.svg?block_size=64", timeout=10) as r_svg:
                svg_out = r_svg.read().decode("utf-8")
                self.assertIn("64-Token Page Granularity", svg_out)
                self.assertNotIn("Hello Hello", svg_out)
        finally:
            upstream.shutdown()
            proxy.shutdown()
            ui.shutdown()
            upstream.server_close()
            proxy.server_close()
            ui.server_close()


if __name__ == "__main__":
    unittest.main()

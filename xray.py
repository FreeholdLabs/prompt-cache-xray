#!/usr/bin/env python3
"""
prompt-cache-xray — Pure Python 3 stdlib KV prefix-cache diff proxy & live dark-lab inspector.
By FreeholdLabs (https://github.com/FreeholdLabs) | MIT Licence

Transparently proxies OpenAI (/v1/chat/completions), Anthropic (/v1/messages), Gemini (/v1beta/openai/),
and local inference engines (vLLM, SGLang, llama.cpp, TensorFold, Ollama) while hosting a live dark-lab
inspector on :8799 featuring:
  - 16-token / 64-token Paged-Attention Block Ruler (#22c55e match -> #ef4444 bust boundary)
  - Auto-scrolled Turn N-1 vs Turn N UTF-8 Byte Waterfall + exact JSON AST path
  - Read-only [Simulate Prefix Fix] normaliser preview
  - [Export Redacted Prefix-Diff SVG] stripping 100% of raw prompt text
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import html
import http.client
import http.server
import json
import re
import socketserver
import threading
import time
import urllib.parse
from typing import Any

VERSION = "1.0.0"

SENSITIVE_HEADERS = {"authorization", "x-api-key", "x-goog-api-key", "cookie", "proxy-authorization"}

VOLATILE_PATTERNS = [
    (re.compile(r"<memory_context>.*?</memory_context>", re.DOTALL | re.IGNORECASE), ""),
    (re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"), "<TIMESTAMP>"),
    (re.compile(r"\{\{\s*CURRENT_(?:TIME|DATE|DATETIME)\s*\}\}", re.IGNORECASE), "<TIMESTAMP>"),
]


def estimate_tokens_from_bytes(n_bytes: int) -> int:
    """Deterministic ~4 UTF-8 bytes/token heuristic when exact tokeniser is absent."""
    if n_bytes <= 0:
        return 0
    return max(1, (n_bytes + 3) // 4)


def linearise_request_ast(payload: dict[str, Any]) -> tuple[bytes, list[tuple[int, int, str]]]:
    """
    Linearise an OpenAI, Anthropic, or Gemini-OpenAI request payload in exact KV prefix evaluation
    order: tools -> system -> messages[0..k], recording (start_byte, end_byte, json_path) spans.
    """
    buf = bytearray()
    spans: list[tuple[int, int, str]] = []

    def append_segment(path: str, text: str) -> None:
        raw = text.encode("utf-8", errors="replace")
        start = len(buf)
        buf.extend(raw)
        end = len(buf)
        spans.append((start, end, path))
        buf.extend(b"\n")

    # 1. Tools / function declarations sit at the very top of most engine chat templates
    tools = payload.get("tools")
    if isinstance(tools, list):
        for idx, tool in enumerate(tools):
            if isinstance(tool, dict):
                fn = tool.get("function")
                if isinstance(fn, dict):
                    append_segment(f"tools[{idx}].function.name", str(fn.get("name") or ""))
                    append_segment(f"tools[{idx}].function.description", str(fn.get("description") or ""))
                    append_segment(
                        f"tools[{idx}].function.parameters",
                        json.dumps(fn.get("parameters") or {}, ensure_ascii=False),
                    )
                else:
                    append_segment(f"tools[{idx}].name", str(tool.get("name") or ""))
                    append_segment(f"tools[{idx}].description", str(tool.get("description") or ""))
                    append_segment(
                        f"tools[{idx}].input_schema",
                        json.dumps(tool.get("input_schema") or {}, ensure_ascii=False),
                    )

    # 2. Anthropic top-level system field (string or content-block array)
    if "system" in payload and payload["system"] is not None:
        sys_val = payload["system"]
        if isinstance(sys_val, str):
            append_segment("system", sys_val)
        elif isinstance(sys_val, list):
            for s_idx, block in enumerate(sys_val):
                if isinstance(block, dict):
                    append_segment(f"system[{s_idx}].text", str(block.get("text") or ""))
                else:
                    append_segment(f"system[{s_idx}]", str(block))

    # 3. Messages array (OpenAI / Anthropic / Gemini-OpenAI)
    msgs = payload.get("messages")
    if isinstance(msgs, list):
        for m_idx, msg in enumerate(msgs):
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "")
            append_segment(f"messages[{m_idx}].role", role)
            content = msg.get("content")
            if isinstance(content, str):
                append_segment(f"messages[{m_idx}].content", content)
            elif isinstance(content, list):
                for c_idx, part in enumerate(content):
                    if isinstance(part, dict):
                        p_type = part.get("type") or "text"
                        if "text" in part:
                            append_segment(f"messages[{m_idx}].content[{c_idx}].text", str(part.get("text") or ""))
                        elif p_type == "tool_use":
                            append_segment(
                                f"messages[{m_idx}].content[{c_idx}].input",
                                json.dumps(part.get("input") or {}, ensure_ascii=False),
                            )
                        elif p_type == "tool_result":
                            append_segment(
                                f"messages[{m_idx}].content[{c_idx}].content",
                                json.dumps(part.get("content") or "", ensure_ascii=False),
                            )
                        else:
                            append_segment(
                                f"messages[{m_idx}].content[{c_idx}].{p_type}",
                                f"<{p_type}:sha256={hashlib.sha256(json.dumps(part, sort_keys=True).encode()).hexdigest()[:12]}>",
                            )
            if msg.get("tool_calls"):
                append_segment(
                    f"messages[{m_idx}].tool_calls",
                    json.dumps(msg["tool_calls"], ensure_ascii=False),
                )

    return bytes(buf), spans


def normalize_payload_for_simulation(payload: dict[str, Any]) -> dict[str, Any]:
    """Read-only simulation normaliser stripping volatile timestamps, <memory_context>, & tool key drift."""
    cloned = copy.deepcopy(payload)

    def scrub_str(s: str) -> str:
        out = s
        for rx, repl in VOLATILE_PATTERNS:
            out = rx.sub(repl, out)
        return out.strip()

    if isinstance(cloned.get("tools"), list):
        sorted_tools = []
        for t in cloned["tools"]:
            if isinstance(t, dict):
                sorted_tools.append(json.loads(json.dumps(t, sort_keys=True)))
            else:
                sorted_tools.append(t)
        sorted_tools.sort(
            key=lambda item: str(
                ((item.get("function") or {}).get("name") if isinstance(item, dict) else "")
                or (item.get("name") if isinstance(item, dict) else "")
            )
        )
        cloned["tools"] = sorted_tools

    if isinstance(cloned.get("system"), str):
        cloned["system"] = scrub_str(cloned["system"])
    elif isinstance(cloned.get("system"), list):
        for blk in cloned["system"]:
            if isinstance(blk, dict) and isinstance(blk.get("text"), str):
                blk["text"] = scrub_str(blk["text"])

    if isinstance(cloned.get("messages"), list):
        for idx, m in enumerate(cloned["messages"]):
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            if idx == 0 or role == "system":
                if isinstance(m.get("content"), str):
                    m["content"] = scrub_str(m["content"])
                elif isinstance(m.get("content"), list):
                    for part in m["content"]:
                        if isinstance(part, dict) and isinstance(part.get("text"), str):
                            part["text"] = scrub_str(part["text"])
    return cloned


def resolve_json_path(spans: list[tuple[int, int, str]], byte_offset: int) -> tuple[str, int]:
    for start, end, path in spans:
        if start <= byte_offset <= end:
            return path, byte_offset - start
    if spans:
        last_start, _, last_path = spans[-1]
        return last_path, max(0, byte_offset - last_start)
    return "root", byte_offset


def classify_bust_cause(path: str, prev_window: bytes, curr_window: bytes, is_append_only: bool) -> str:
    if is_append_only:
        return "clean_append_only"
    sample = (prev_window + b" " + curr_window).decode("utf-8", errors="ignore")
    if "<memory_context>" in sample.lower():
        return "system_memory_injection"
    if re.search(r"\b202\d-\d{2}-\d{2}", sample):
        return "volatile_timestamp"
    if path.startswith("tools["):
        return "tool_schema_drift"
    if path.startswith("system") or path.startswith("messages[0]"):
        return "system_prompt_mutation"
    return "history_mutation"


def compute_prefix_diff(
    prev_payload: dict[str, Any],
    curr_payload: dict[str, Any],
    block_size: int = 16,
    prefill_tps: float = 2800.0,
    prev_prompt_tokens: int | None = None,
    curr_prompt_tokens: int | None = None,
    reported_cached_tokens: int | None = None,
) -> dict[str, Any]:
    """Compute byte-exact prefix divergence, block-aligned KV loss, and waterfall window."""
    b_prev, spans_prev = linearise_request_ast(prev_payload)
    b_curr, spans_curr = linearise_request_ast(curr_payload)

    min_len = min(len(b_prev), len(b_curr))
    div_byte = min_len
    for i in range(min_len):
        if b_prev[i] != b_curr[i]:
            div_byte = i
            break

    is_append_only = (div_byte == len(b_prev)) and (len(b_curr) >= len(b_prev))
    json_path, field_byte_offset = resolve_json_path(spans_curr if len(spans_curr) >= len(spans_prev) else spans_prev, div_byte)

    est_prev_tokens = prev_prompt_tokens if (prev_prompt_tokens and prev_prompt_tokens > 0) else estimate_tokens_from_bytes(len(b_prev))
    est_curr_tokens = curr_prompt_tokens if (curr_prompt_tokens and curr_prompt_tokens > 0) else estimate_tokens_from_bytes(len(b_curr))

    if len(b_prev) > 0:
        ratio = min(1.0, div_byte / len(b_prev))
        div_token = int(round(est_prev_tokens * ratio))
    else:
        div_token = 0

    blk = max(1, int(block_size))
    matched_blocks = div_token // blk
    surviving_tokens = matched_blocks * blk
    total_prev_blocks = max(1, (est_prev_tokens + blk - 1) // blk)
    total_curr_blocks = max(1, (est_curr_tokens + blk - 1) // blk)

    invalidated_tokens = 0 if is_append_only else max(0, est_prev_tokens - surviving_tokens)
    wasted_prefill_s = round(invalidated_tokens / max(prefill_tps, 1.0), 3)

    win_start = max(0, div_byte - 48)
    win_end_prev = min(len(b_prev), div_byte + 80)
    win_end_curr = min(len(b_curr), div_byte + 80)
    prev_slice = b_prev[win_start:win_end_prev]
    curr_slice = b_curr[win_start:win_end_curr]

    cause = classify_bust_cause(json_path, prev_slice, curr_slice, is_append_only)

    # Build waterfall rows (16 bytes per row around divergence)
    waterfall_rows = []
    row_base = (win_start // 16) * 16
    row_limit = max(win_end_prev, win_end_curr)
    for off in range(row_base, row_limit, 16):
        p_chunk = b_prev[off : off + 16]
        c_chunk = b_curr[off : off + 16]
        cells = []
        for j in range(max(len(p_chunk), len(c_chunk))):
            abs_pos = off + j
            pb = p_chunk[j] if j < len(p_chunk) else None
            cb = c_chunk[j] if j < len(c_chunk) else None
            cells.append({
                "offset": abs_pos,
                "prev_hex": f"{pb:02x}" if pb is not None else "--",
                "curr_hex": f"{cb:02x}" if cb is not None else "--",
                "prev_chr": chr(pb) if (pb is not None and 32 <= pb <= 126) else ("·" if pb is not None else " "),
                "curr_chr": chr(cb) if (cb is not None and 32 <= cb <= 126) else ("·" if cb is not None else " "),
                "is_first_bust": (not is_append_only) and (abs_pos == div_byte),
                "matches": (pb == cb) and (abs_pos < div_byte),
            })
        waterfall_rows.append({"row_offset": off, "contains_bust": (off <= div_byte < off + 16) and not is_append_only, "cells": cells})

    structure_sig = hashlib.sha256(
        json.dumps(
            {
                "block_size": blk,
                "div_byte": div_byte,
                "json_path": json_path,
                "matched_blocks": matched_blocks,
                "invalidated_tokens": invalidated_tokens,
                "cause": cause,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    return {
        "schema": "freeholdlabs.prompt_cache_xray.v1",
        "version": VERSION,
        "is_append_only": is_append_only,
        "cause": cause,
        "block_size": blk,
        "first_divergent_byte": None if is_append_only else div_byte,
        "divergent_json_path": "append_tail" if is_append_only else f"{json_path}@byte:{field_byte_offset}",
        "prev_bytes": len(b_prev),
        "curr_bytes": len(b_curr),
        "prev_tokens_est": est_prev_tokens,
        "curr_tokens_est": est_curr_tokens,
        "divergent_token_est": div_token,
        "matched_blocks": total_prev_blocks if is_append_only else matched_blocks,
        "total_prev_blocks": total_prev_blocks,
        "total_curr_blocks": total_curr_blocks,
        "surviving_kv_tokens": est_prev_tokens if is_append_only else surviving_tokens,
        "invalidated_kv_tokens": invalidated_tokens,
        "wasted_prefill_seconds": wasted_prefill_s,
        "prefill_tps_assumed": prefill_tps,
        "reported_cached_tokens": reported_cached_tokens,
        "structure_sha256": structure_sig,
        "waterfall_rows": waterfall_rows,
    }


def render_redacted_diff_svg(diff: dict[str, Any]) -> str:
    """
    Render a dark-lab Prefix-Diff SVG card containing ONLY structural block-ruler geometry,
    AST JSON path, byte offset, and KV loss telemetry — stripping 100% of raw prompt text.
    """
    blk = int(diff["block_size"])
    total_blocks = max(1, int(diff["total_prev_blocks"]))
    matched_blocks = int(diff["matched_blocks"])
    is_clean = bool(diff["is_append_only"])
    status_color = "#22c55e" if is_clean else "#ef4444"
    status_text = "PREFIX INTACT" if is_clean else "PREFIX BUST"

    # Draw 48 visual ruler segments representing the paged-attention block horizon
    slots = 48
    slot_w = 14
    gap = 3
    ruler_rects = []
    match_ratio = 1.0 if is_clean else min(1.0, matched_blocks / max(total_blocks, 1))
    green_slots = slots if is_clean else int(round(match_ratio * slots))
    for i in range(slots):
        x = 32 + i * (slot_w + gap)
        if i < green_slots:
            fill = "#22c55e"
            opacity = "0.92"
        elif i == green_slots and not is_clean:
            fill = "#ef4444"
            opacity = "1.0"
        else:
            fill = "#ef4444"
            opacity = "0.34"
        ruler_rects.append(f'<rect x="{x}" y="150" width="{slot_w}" height="28" rx="3" fill="{fill}" fill-opacity="{opacity}"/>')

    bust_byte_str = "NONE (APPEND-ONLY)" if is_clean else f"UTF-8 byte #{diff['first_divergent_byte']}"
    ast_path = html.escape(str(diff["divergent_json_path"]))
    cause = html.escape(str(diff["cause"]))
    inv_tok = int(diff["invalidated_kv_tokens"])
    surv_tok = int(diff["surviving_kv_tokens"])
    wasted_s = float(diff["wasted_prefill_seconds"])
    sha_short = html.escape(str(diff["structure_sha256"])[:16])
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="880" height="340" viewBox="0 0 880 340" font-family="Geist, Inter, -apple-system, sans-serif">
  <rect width="880" height="340" rx="14" fill="#070a10" stroke="#1e293b" stroke-width="2"/>
  <text x="32" y="40" fill="#38bdf8" font-size="11" font-weight="700" letter-spacing="1.4">FREEHOLDLABS · PROMPT-CACHE-XRAY v{VERSION} · REDACTED PREFIX RECEIPT</text>
  <text x="32" y="70" fill="#f8fafc" font-size="20" font-weight="700">Paged-Attention Block Ruler ({blk}-Token Page Granularity)</text>
  <text x="32" y="94" fill="#94a3b8" font-size="12.5" font-family="JetBrains Mono, monospace">AST Path: {ast_path} · Cause: {cause}</text>
  <rect x="692" y="26" width="156" height="68" rx="10" fill="#0d131f" stroke="{status_color}" stroke-width="1.5"/>
  <text x="770" y="55" text-anchor="middle" fill="{status_color}" font-size="15" font-weight="800">{status_text}</text>
  <text x="770" y="78" text-anchor="middle" fill="#cbd5e1" font-size="12" font-family="JetBrains Mono, monospace">-{inv_tok:,} KV tok</text>
  <line x1="32" y1="116" x2="848" y2="116" stroke="#1e293b"/>
  <text x="32" y="138" fill="#94a3b8" font-size="11.5" font-family="JetBrains Mono, monospace">Matched Blocks: {matched_blocks:,} / {total_blocks:,} ({surv_tok:,} tok preserved) · First Divergence: {html.escape(bust_byte_str)}</text>
  {"".join(ruler_rects)}
  <rect x="32" y="202" width="260" height="74" rx="10" fill="#0d131f" stroke="#1e293b"/>
  <text x="48" y="226" fill="#64748b" font-size="11" font-weight="700">FIRST DIVERGENT BYTE</text>
  <text x="48" y="254" fill="#f8fafc" font-size="16" font-weight="700" font-family="JetBrains Mono, monospace">{html.escape(bust_byte_str)}</text>
  <rect x="310" y="202" width="260" height="74" rx="10" fill="#0d131f" stroke="#1e293b"/>
  <text x="326" y="226" fill="#64748b" font-size="11" font-weight="700">INVALIDATED KV TOKENS</text>
  <text x="326" y="254" fill="{status_color}" font-size="18" font-weight="700" font-family="JetBrains Mono, monospace">{inv_tok:,} tokens</text>
  <rect x="588" y="202" width="260" height="74" rx="10" fill="#0d131f" stroke="#1e293b"/>
  <text x="604" y="226" fill="#64748b" font-size="11" font-weight="700">WASTED PREFILL TIME</text>
  <text x="604" y="254" fill="{status_color}" font-size="18" font-weight="700" font-family="JetBrains Mono, monospace">{wasted_s:.2f} s (@ {int(diff['prefill_tps_assumed'])} tok/s)</text>
  <line x1="32" y1="296" x2="848" y2="296" stroke="#1e293b"/>
  <text x="32" y="319" fill="#64748b" font-size="11" font-family="JetBrains Mono, monospace">prompt_text_redacted=true · structure_sha256={sha_short} · {ts} · freeholdlabs.org/advisory</text>
</svg>
'''


def extract_usage_telemetry(resp_obj: dict[str, Any]) -> dict[str, int | None]:
    """Extract prompt_tokens and cached_tokens across OpenAI, Anthropic, Gemini, llama.cpp & vLLM."""
    usage = resp_obj.get("usage") or {}
    prompt_tokens: int | None = None
    cached_tokens: int | None = None

    if "prompt_tokens" in usage and usage["prompt_tokens"] is not None:
        prompt_tokens = int(usage["prompt_tokens"])
    elif "input_tokens" in usage and usage["input_tokens"] is not None:
        base_in = int(usage["input_tokens"] or 0)
        c_read = int(usage.get("cache_read_input_tokens") or 0)
        c_create = int(usage.get("cache_creation_input_tokens") or 0)
        prompt_tokens = base_in + c_read + c_create

    pt_details = usage.get("prompt_tokens_details")
    if isinstance(pt_details, dict) and pt_details.get("cached_tokens") is not None:
        cached_tokens = int(pt_details["cached_tokens"])
    elif usage.get("cache_read_input_tokens") is not None:
        cached_tokens = int(usage["cache_read_input_tokens"])
    elif isinstance(resp_obj.get("timings"), dict):
        timings = resp_obj["timings"]
        if timings.get("cache_n") is not None:
            cached_tokens = int(timings["cache_n"])
        if prompt_tokens is None and timings.get("prompt_n") is not None:
            prompt_tokens = int(timings["prompt_n"]) + int(timings.get("cache_n") or 0)

    return {"prompt_tokens": prompt_tokens, "cached_tokens": cached_tokens}


class XRayStore:
    """Thread-safe ring buffer of captured inference turns (headers/keys redacted)."""

    def __init__(self, prefill_tps: float = 2800.0, max_turns: int = 64) -> None:
        self.prefill_tps = prefill_tps
        self.max_turns = max_turns
        self._lock = threading.Lock()
        self._turns: list[dict[str, Any]] = []
        self._seq = 0

    def record_turn(
        self,
        path: str,
        payload: dict[str, Any],
        elapsed_s: float,
        ttft_s: float,
        usage_info: dict[str, int | None],
    ) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            prev = self._turns[-1] if self._turns else None
            entry: dict[str, Any] = {
                "turn_id": self._seq,
                "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "path": path,
                "model": str(payload.get("model") or "unknown"),
                "elapsed_s": round(elapsed_s, 3),
                "ttft_s": round(ttft_s, 3),
                "prompt_tokens": usage_info.get("prompt_tokens"),
                "cached_tokens": usage_info.get("cached_tokens"),
                "api_key_redacted": True,
                "payload": payload,
                "diff_16": None,
                "diff_64": None,
                "sim_16": None,
                "sim_64": None,
            }
            if prev is not None:
                entry["diff_16"] = compute_prefix_diff(
                    prev["payload"],
                    payload,
                    block_size=16,
                    prefill_tps=self.prefill_tps,
                    prev_prompt_tokens=prev.get("prompt_tokens"),
                    curr_prompt_tokens=entry.get("prompt_tokens"),
                    reported_cached_tokens=entry.get("cached_tokens"),
                )
                entry["diff_64"] = compute_prefix_diff(
                    prev["payload"],
                    payload,
                    block_size=64,
                    prefill_tps=self.prefill_tps,
                    prev_prompt_tokens=prev.get("prompt_tokens"),
                    curr_prompt_tokens=entry.get("prompt_tokens"),
                    reported_cached_tokens=entry.get("cached_tokens"),
                )
                norm_prev = normalize_payload_for_simulation(prev["payload"])
                norm_curr = normalize_payload_for_simulation(payload)
                entry["sim_16"] = compute_prefix_diff(
                    norm_prev,
                    norm_curr,
                    block_size=16,
                    prefill_tps=self.prefill_tps,
                    prev_prompt_tokens=prev.get("prompt_tokens"),
                    curr_prompt_tokens=entry.get("prompt_tokens"),
                )
                entry["sim_64"] = compute_prefix_diff(
                    norm_prev,
                    norm_curr,
                    block_size=64,
                    prefill_tps=self.prefill_tps,
                    prev_prompt_tokens=prev.get("prompt_tokens"),
                    curr_prompt_tokens=entry.get("prompt_tokens"),
                )
            self._turns.append(entry)
            if len(self._turns) > self.max_turns:
                self._turns = self._turns[-self.max_turns :]
            return entry

    def list_turns_summary(self) -> list[dict[str, Any]]:
        with self._lock:
            out = []
            for t in self._turns:
                cp = dict(t)
                cp.pop("payload", None)
                out.append(cp)
            return out

    def latest_svg(self, block_size: int = 16, simulated: bool = False) -> str:
        with self._lock:
            for t in reversed(self._turns):
                key = ("sim_" if simulated else "diff_") + ("64" if block_size == 64 else "16")
                if t.get(key):
                    return render_redacted_diff_svg(t[key])
            # Default empty-state receipt
            empty_diff = compute_prefix_diff({"messages": []}, {"messages": []}, block_size=block_size, prefill_tps=self.prefill_tps)
            return render_redacted_diff_svg(empty_diff)


UI_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Prompt-Cache X-Ray · Dark-Lab Inspector | FreeholdLabs</title>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin/>
<link href="https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap" rel="stylesheet"/>
<style>
  :root {
    --bg: #070a10;
    --panel: #0d131f;
    --panel-hi: #11192a;
    --border: #1e293b;
    --cyan: #38bdf8;
    --green: #22c55e;
    --red: #ef4444;
    --amber: #f59e0b;
    --text: #f8fafc;
    --muted: #94a3b8;
    --dim: #64748b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font-family: 'Geist', -apple-system, BlinkMacSystemFont, sans-serif;
    line-height: 1.5;
  }
  .mono { font-family: 'JetBrains Mono', monospace; }
  .wrap { max-width: 1260px; margin: 0 auto; padding: 28px 20px 60px; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 14px; padding-bottom: 18px; border-bottom: 1px solid var(--border);
  }
  .eyebrow { color: var(--cyan); font-size: 11px; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; }
  h1 { margin: 4px 0 0; font-size: 23px; font-weight: 800; letter-spacing: -0.02em; }
  .toolbar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  button, select {
    background: var(--panel); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 12px; font-size: 12.5px; font-weight: 600;
    font-family: inherit; cursor: pointer;
  }
  button:hover, select:hover { border-color: var(--cyan); }
  button.active { background: rgba(56, 189, 248, 0.15); border-color: var(--cyan); color: var(--cyan); }
  button.sim-on { background: rgba(34, 197, 94, 0.16); border-color: var(--green); color: var(--green); }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; padding: 18px 20px; margin-top: 16px;
  }
  .stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 16px; }
  @media (max-width: 860px) { .stats { grid-template-columns: repeat(2, 1fr); } }
  .stat { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 13px 15px; }
  .stat .k { font-size: 11px; color: var(--dim); font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; }
  .stat .v { font-size: 19px; font-weight: 800; margin-top: 4px; }
  .ruler {
    display: grid; grid-template-columns: repeat(48, 1fr); gap: 3px;
    margin: 14px 0 8px;
  }
  .blk { height: 28px; border-radius: 3px; transition: all 0.18s ease; }
  .blk.match { background: var(--green); opacity: 0.92; }
  .blk.bust-edge { background: var(--red); box-shadow: 0 0 10px rgba(239,68,68,0.65); }
  .blk.bust-tail { background: rgba(239, 68, 68, 0.30); }
  .waterfall {
    max-height: 310px; overflow-y: auto; background: #05080d;
    border: 1px solid var(--border); border-radius: 9px; padding: 10px 12px; font-size: 12px;
  }
  .wf-row {
    display: grid; grid-template-columns: 78px 1fr 170px; gap: 12px;
    padding: 4px 6px; border-radius: 5px; align-items: center;
  }
  .wf-row.bust-row { background: rgba(239, 68, 68, 0.12); border: 1px solid rgba(239, 68, 68, 0.38); }
  .hex-pair { display: inline-block; width: 42px; text-align: center; padding: 1px 2px; border-radius: 3px; }
  .hex-ok { color: var(--green); }
  .hex-first-bust { background: var(--red); color: #fff; font-weight: 700; }
  .hex-after { color: #fca5a5; }
  footer {
    margin-top: 32px; padding-top: 14px; border-top: 1px solid var(--border);
    font-size: 12px; color: var(--dim); display: flex; justify-content: space-between; flex-wrap: wrap; gap: 10px;
  }
  footer a { color: var(--cyan); text-decoration: none; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <div class="eyebrow">FreeholdLabs · Prompt-Cache X-Ray Live Proxy HUD</div>
      <h1>Paged-Attention Block Ruler &amp; UTF-8 Byte Waterfall</h1>
    </div>
    <div class="toolbar">
      <select id="turnSelect"><option value="">Waiting for Turn N-1 -> Turn N…</option></select>
      <button id="btn16" class="mono active">16-tok Blocks</button>
      <button id="btn64" class="mono">64-tok Blocks</button>
      <button id="btnSim">[Simulate Prefix Fix]</button>
      <button id="btnSvg" class="mono">[Export Redacted Prefix-Diff SVG]</button>
    </div>
  </header>

  <section class="stats">
    <div class="stat">
      <div class="k">First Divergent Byte</div>
      <div class="v mono" id="stByte">—</div>
    </div>
    <div class="stat">
      <div class="k">JSON AST Bust Path</div>
      <div class="v mono" id="stPath" style="font-size:14px;word-break:break-all;">—</div>
    </div>
    <div class="stat">
      <div class="k">Invalidated KV Tokens</div>
      <div class="v mono" id="stInv">—</div>
    </div>
    <div class="stat">
      <div class="k">Wasted Prefill Seconds</div>
      <div class="v mono" id="stWaste">—</div>
    </div>
  </section>

  <section class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
      <strong id="rulerTitle">Paged-Attention Block Ruler (16-Token Pages)</strong>
      <span class="mono" id="rulerMeta" style="font-size:12px;color:var(--muted);">Send >= 2 requests through proxy to inspect prefix survival.</span>
    </div>
    <div class="ruler" id="rulerGrid"></div>
  </section>

  <section class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;flex-wrap:wrap;gap:8px;">
      <strong>Turn N-1 vs Turn N UTF-8 Byte Waterfall (Auto-Scrolled to Bust Boundary)</strong>
      <span class="mono" style="font-size:11.5px;color:var(--dim);">Format: prev_byte/curr_byte · API keys redacted</span>
    </div>
    <div class="waterfall mono" id="waterfallBox">No multi-turn diff captured yet.</div>
  </section>

  <footer>
    <div>FreeholdLabs Open-Source Verification Suite · Zero external trackers · MIT Licence</div>
    <div>Private air-gap attestation &amp; sovereign enclave deployment: <a href="https://freeholdlabs.org/advisory" target="_blank" rel="noopener">freeholdlabs.org/advisory</a> · <code>advisory@freeholdlabs.org</code></div>
  </footer>
</div>
<script>
  let turns = [];
  let blockSize = 16;
  let simFix = false;

  async function refresh() {
    try {
      const r = await fetch("/api/turns");
      const data = await r.json();
      turns = (data.turns || []).filter(t => t.diff_16);
      const sel = document.getElementById("turnSelect");
      const cur = sel.value;
      if (turns.length) {
        sel.innerHTML = turns.map((t, idx) =>
          `<option value="${idx}">Turn #${t.turn_id} (${t.model} · ${t.diff_16.cause})</option>`
        ).join("");
        sel.value = (cur !== "" && turns[cur]) ? cur : String(turns.length - 1);
      }
      render();
    } catch (_e) {}
  }

  function render() {
    const idx = Number(document.getElementById("turnSelect").value || (turns.length - 1));
    const t = turns[idx];
    document.getElementById("rulerTitle").textContent =
      `Paged-Attention Block Ruler (${blockSize}-Token Pages)${simFix ? " · [SIMULATED PREFIX FIX]" : ""}`;
    if (!t) return;
    const key = (simFix ? "sim_" : "diff_") + String(blockSize);
    const d = t[key];
    const clean = d.is_append_only;

    document.getElementById("stByte").textContent = clean ? "APPEND-ONLY" : `byte #${d.first_divergent_byte}`;
    document.getElementById("stByte").style.color = clean ? "var(--green)" : "var(--red)";
    document.getElementById("stPath").textContent = d.divergent_json_path;
    document.getElementById("stInv").textContent = `${d.invalidated_kv_tokens.toLocaleString()} tok`;
    document.getElementById("stInv").style.color = clean ? "var(--green)" : "var(--red)";
    document.getElementById("stWaste").textContent = `${d.wasted_prefill_seconds.toFixed(2)} s`;
    document.getElementById("stWaste").style.color = clean ? "var(--green)" : "var(--red)";

    document.getElementById("rulerMeta").textContent =
      `Matched ${d.matched_blocks}/${d.total_prev_blocks} blocks (${d.surviving_kv_tokens.toLocaleString()} KV tokens preserved) · Cause: ${d.cause}`;

    const slots = 48;
    const greenSlots = clean ? slots : Math.round((d.matched_blocks / Math.max(1, d.total_prev_blocks)) * slots);
    const grid = document.getElementById("rulerGrid");
    grid.innerHTML = Array.from({length: slots}, (_, i) => {
      const cls = i < greenSlots ? "blk match" : (i === greenSlots && !clean ? "blk bust-edge" : "blk bust-tail");
      return `<div class="${cls}" title="Segment ${i + 1}/${slots}"></div>`;
    }).join("");

    const wf = document.getElementById("waterfallBox");
    wf.innerHTML = (d.waterfall_rows || []).map(row => {
      const hexHtml = row.cells.map(c => {
        const cls = c.is_first_bust ? "hex-pair hex-first-bust" : (c.matches ? "hex-pair hex-ok" : "hex-pair hex-after");
        return `<span class="${cls}" title="byte ${c.offset}">${c.prev_hex}/${c.curr_hex}</span>`;
      }).join(" ");
      const ascii = row.cells.map(c => c.curr_chr).join("");
      return `<div class="wf-row ${row.contains_bust ? 'bust-row' : ''}">
        <span style="color:var(--dim)">0x${row.row_offset.toString(16).padStart(6, '0')}</span>
        <div>${hexHtml}</div>
        <span style="color:var(--muted)">${ascii.replace(/</g, "&lt;")}</span>
      </div>`;
    }).join("");

    const bustEl = wf.querySelector(".bust-row");
    if (bustEl) bustEl.scrollIntoView({block: "center"});
  }

  document.getElementById("btn16").onclick = () => {
    blockSize = 16;
    document.getElementById("btn16").classList.add("active");
    document.getElementById("btn64").classList.remove("active");
    render();
  };
  document.getElementById("btn64").onclick = () => {
    blockSize = 64;
    document.getElementById("btn64").classList.add("active");
    document.getElementById("btn16").classList.remove("active");
    render();
  };
  document.getElementById("btnSim").onclick = () => {
    simFix = !simFix;
    document.getElementById("btnSim").classList.toggle("sim-on", simFix);
    render();
  };
  document.getElementById("turnSelect").onchange = render;
  document.getElementById("btnSvg").onclick = () => {
    window.open(`/api/export.svg?block_size=${blockSize}&sim=${simFix ? 1 : 0}`, "_blank");
  };

  refresh();
  setInterval(refresh, 2000);
</script>
</body>
</html>
"""


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_proxy_handler(target_base: str, store: XRayStore):
    parsed_target = urllib.parse.urlsplit(target_base.rstrip("/"))
    upstream_scheme = parsed_target.scheme or "http"
    upstream_host = parsed_target.hostname or "127.0.0.1"
    upstream_port = parsed_target.port or (443 if upstream_scheme == "https" else 80)
    base_prefix = parsed_target.path.rstrip("/")

    class ProxyHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args) -> None:
            return

        def _forward(self, method: str) -> None:
            content_len = int(self.headers.get("Content-Length", "0") or "0")
            req_body = self.rfile.read(content_len) if content_len > 0 else b""

            payload_obj: dict[str, Any] | None = None
            if method == "POST" and req_body:
                try:
                    decoded = json.loads(req_body.decode("utf-8"))
                    if isinstance(decoded, dict) and ("messages" in decoded or "system" in decoded):
                        payload_obj = decoded
                except Exception:
                    payload_obj = None

            out_path = self.path
            if base_prefix and not out_path.startswith(base_prefix):
                out_path = base_prefix + ("" if out_path.startswith("/") else "/") + out_path

            fwd_headers = {}
            for k, v in self.headers.items():
                kl = k.lower()
                if kl in ("host", "connection", "transfer-encoding", "accept-encoding"):
                    continue
                fwd_headers[k] = v
            fwd_headers["Host"] = f"{upstream_host}:{upstream_port}"
            fwd_headers["Accept-Encoding"] = "identity"

            conn_cls = http.client.HTTPSConnection if upstream_scheme == "https" else http.client.HTTPConnection
            conn = conn_cls(upstream_host, upstream_port, timeout=600)
            t0 = time.perf_counter()
            ttft_s: float | None = None
            collected = bytearray()

            try:
                conn.request(method, out_path, body=req_body if req_body else None, headers=fwd_headers)
                resp = conn.getresponse()
                content_type = resp.getheader("Content-Type") or "application/json"
                is_sse = "text/event-stream" in content_type.lower()

                self.send_response(resp.status)
                for hk, hv in resp.getheaders():
                    if hk.lower() in ("transfer-encoding", "connection", "content-length"):
                        continue
                    self.send_header(hk, hv)

                if is_sse:
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        line = resp.fp.readline()
                        if not line:
                            break
                        if ttft_s is None:
                            ttft_s = time.perf_counter() - t0
                        collected.extend(line)
                        self.wfile.write(line)
                        self.wfile.flush()
                else:
                    body_bytes = resp.read()
                    ttft_s = time.perf_counter() - t0
                    collected.extend(body_bytes)
                    self.send_header("Content-Length", str(len(body_bytes)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(body_bytes)
                    self.wfile.flush()
            finally:
                conn.close()

            elapsed_s = time.perf_counter() - t0
            if payload_obj is not None:
                usage_info: dict[str, int | None] = {"prompt_tokens": None, "cached_tokens": None}
                raw_txt = collected.decode("utf-8", errors="replace")
                if "text/event-stream" in (content_type or "").lower():
                    for line in raw_txt.splitlines():
                        if line.startswith("data:"):
                            chunk_str = line[5:].strip()
                            if chunk_str and chunk_str != "[DONE]":
                                try:
                                    c_obj = json.loads(chunk_str)
                                    u = extract_usage_telemetry(c_obj)
                                    if u["prompt_tokens"] is not None:
                                        usage_info["prompt_tokens"] = u["prompt_tokens"]
                                    if u["cached_tokens"] is not None:
                                        usage_info["cached_tokens"] = u["cached_tokens"]
                                    if isinstance(c_obj.get("message"), dict):
                                        u2 = extract_usage_telemetry(c_obj["message"])
                                        if u2["prompt_tokens"] is not None:
                                            usage_info["prompt_tokens"] = u2["prompt_tokens"]
                                        if u2["cached_tokens"] is not None:
                                            usage_info["cached_tokens"] = u2["cached_tokens"]
                                except Exception:
                                    pass
                else:
                    try:
                        usage_info = extract_usage_telemetry(json.loads(raw_txt))
                    except Exception:
                        pass

                store.record_turn(
                    path=self.path,
                    payload=payload_obj,
                    elapsed_s=elapsed_s,
                    ttft_s=ttft_s or elapsed_s,
                    usage_info=usage_info,
                )

        def do_GET(self) -> None:
            self._forward("GET")

        def do_POST(self) -> None:
            self._forward("POST")

    return ProxyHandler


def make_ui_handler(store: XRayStore):
    class UIHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args) -> None:
            return

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path in ("/", "/index.html"):
                raw = UI_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path == "/api/turns":
                raw = json.dumps({"turns": store.list_turns_summary()}, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path == "/api/export.svg":
                qs = urllib.parse.parse_qs(parsed.query)
                blk = 64 if qs.get("block_size", ["16"])[0] == "64" else 16
                sim = qs.get("sim", ["0"])[0] == "1"
                svg = store.latest_svg(block_size=blk, simulated=sim).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "image/svg+xml; charset=utf-8")
                self.send_header("Content-Disposition", f'inline; filename="prefix-diff-{blk}tok.svg"')
                self.send_header("Content-Length", str(len(svg)))
                self.end_headers()
                self.wfile.write(svg)
                return

            self.send_error(404, "Not found")

    return UIHandler


def main() -> int:
    ap = argparse.ArgumentParser(description="Transparent KV prefix-cache diff proxy & dark-lab inspector.")
    ap.add_argument("--target", default="http://127.0.0.1:8888", help="Upstream OpenAI/Anthropic/local server base URL")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host for proxy and UI (default loopback 127.0.0.1)")
    ap.add_argument("--listen", type=int, default=8899, help="Proxy listen port (point clients here)")
    ap.add_argument("--ui", type=int, default=8799, help="Dark-lab live UI port")
    ap.add_argument("--prefill-tps", type=float, default=2800.0, help="Assumed prefill tok/s for wasted-seconds estimate")
    args = ap.parse_args()

    store = XRayStore(prefill_tps=args.prefill_tps)
    proxy_srv = ThreadedHTTPServer((args.host, args.listen), make_proxy_handler(args.target, store))
    ui_srv = ThreadedHTTPServer((args.host, args.ui), make_ui_handler(store))

    t_ui = threading.Thread(target=ui_srv.serve_forever, daemon=True)
    t_ui.start()

    print(f"prompt-cache-xray v{VERSION}")
    print(f"  Proxy Endpoint : http://{args.host}:{args.listen}  ->  {args.target}")
    print(f"  Dark-Lab UI    : http://{args.host}:{args.ui}")
    try:
        proxy_srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        proxy_srv.server_close()
        ui_srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
